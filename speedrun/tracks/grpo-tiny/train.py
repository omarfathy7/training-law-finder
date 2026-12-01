"""GRPO on SmolLM2-135M base (134.5M weights) for arithmetic, within a fixed RL FLOP budget: the grpo-tiny baseline.

    python3 train.py                                  # the baseline: runs until the budget in track.json is used
    python3 train.py --dry                            # setup check, a few seconds
    python3 train.py --lr 3e-4 --group 16 --tag mine  # a sweep point

Each step: draw --prompts training problems (all 5 levels mixed unless --level), sample --group completions per
problem at temperature --temp, reward 1 for a right answer, advantage = (reward - group mean) / group std, one
on-policy update of LoRA adapters (rank --lora_r on every linear layer of every block) with Adam, plus --beta times
the k3 KL estimate against the base model (the same weights with the adapters off). Groups where every sample has
the same reward have advantage 0, so they are left out of the update. The base weights stay frozen, so the run stays under 2 GB.
The learning rate is constant, so the curve at step s is the same as a run of s steps.

At the start (cached in data/ after the first run), every --eval_every steps and at the end it measures held-out
accuracy and the FineWeb-Edu loss (eval.py) and prints one JSON line; the last line is `result {...}`.
--out appends the result to a JSON-lines file, --per_item writes the final per-problem 0/1 scores.

FLOPs (rl_flops) are counted per processed token with N = all weights of the base model: sampling 2N, the update
4N (forward and backward through the frozen weights; the adapters' own work is under 1%), the KL reference 2N
when beta > 0. Prompt tokens count once per sample, padding does not count. Groups left out of the update (all
samples right or all wrong) cost only their sampling. Evaluation is not counted.
"""
import argparse
import contextlib
import json
import math
import os
import resource
import sys
import time

import torch
import torch.nn as nn

TRACK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if not os.path.exists(os.path.join(TRACK, "tasks.py")):  # run as train.py from the track folder
    TRACK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TRACK)
import eval as ev  # noqa: E402
import tasks  # noqa: E402


class LoRA(nn.Module):
    """y = W x + (alpha / r) B A x. B starts at zero, so step 0 is exactly the base model."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale, self.on = base, alpha / r, True
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        y = self.base(x)
        if not self.on:
            return y
        return y + (x @ self.A.t()) @ (self.B.t() * self.scale)


def add_lora(model, r, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    layers = []
    for block in model.model.layers:
        for parent in (block.self_attn, block.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    lo = LoRA(child, r, alpha)
                    setattr(parent, name, lo)
                    layers.append(lo)
    return layers


@contextlib.contextmanager
def adapters_off(layers):
    for lo in layers:
        lo.on = False
    try:
        yield
    finally:
        for lo in layers:
            lo.on = True


def token_logps(model, ids, attn, lp):
    """Log-probabilities of the completion tokens ids[:, lp:], with the head run only on those positions."""
    pos = (attn.long().cumsum(1) - 1).clamp(min=0)
    h = model.model(input_ids=ids, attention_mask=attn, position_ids=pos).last_hidden_state[:, lp - 1:-1]
    return torch.log_softmax(model.lm_head(h).float(), -1).gather(-1, ids[:, lp:, None]).squeeze(-1)


def peak_mem_gb(device):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
    if device == "mps":
        return max(rss, torch.mps.driver_allocated_memory() / 1e9)
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    return rss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0, help="0 = run until the budget in track.json is used")
    ap.add_argument("--prompts", type=int, default=16, help="problems per step")
    ap.add_argument("--group", type=int, default=8, help="completions per problem")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=0.0, help="KL weight")
    ap.add_argument("--level", type=int, default=0, help="training level 1-5, 0 = all levels mixed")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=float, default=32.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--micro", type=int, default=8, help="sequences per backward pass (memory only)")
    ap.add_argument("--gen_chunk", type=int, default=16, help="sequences per generate call (memory only)")
    ap.add_argument("--eval_every", type=int, default=0, help="0 = only at the start and end")
    ap.add_argument("--device", default="cpu", help="cpu (default), mps or cuda")
    ap.add_argument("--mem_gb", type=float, default=2.0, help="memory cap for this process on mps (process + GPU memory)")
    ap.add_argument("--threads", type=int, default=4, help="cpu threads (0 = torch default)")
    ap.add_argument("--budget", type=float, default=0, help="0 = the budget in track.json; smaller = a sweep point")
    ap.add_argument("--dry", action="store_true", help="one tiny update with no evaluation, then exit (setup check)")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="", help="append the result line to this JSON-lines file")
    ap.add_argument("--per_item", default="", help="write the final per-problem 0/1 scores here (a record's per_item.json)")
    a = ap.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    dev = a.device
    if dev == "mps":
        # top counts process memory plus mps memory; leave 0.85 GB for Python, torch and the tokenizer
        torch.mps.set_per_process_memory_fraction(min(1.0, (a.mem_gb - 0.85) * 1e9 / torch.mps.recommended_max_memory()))
    with open(os.path.join(TRACK, "track.json")) as f:
        rules = json.load(f)
    budget = a.budget or rules["budget"]
    t0 = time.time()
    model, tok = ev.load(dev)
    n_params = sum(p.numel() for p in model.parameters())
    layers = add_lora(model, a.lora_r, a.lora_alpha)
    params = [p for lo in layers for p in (lo.A, lo.B)]
    opt = torch.optim.Adam(params, lr=a.lr)
    settings = {k: getattr(a, k) for k in ("prompts", "group", "lr", "beta", "level", "lora_r", "lora_alpha", "temp",
                                           "seed")}
    settings.update(params=n_params, lora_params=sum(p.numel() for p in params), device=dev, threads=a.threads,
                    tag=a.tag)

    if a.dry:  # 2 problems x 2 samples, one backward pass: checks shapes, LoRA and memory in seconds
        probs = tasks.make_set(1, 2, 1)
        prompts = [p["prompt"] for p in probs for _ in range(2)]
        model.eval()
        with torch.no_grad():
            texts, ids, pattn, lp, cmask = ev.generate(model, tok, prompts, dev, sample=True)
        model.train()
        logp = token_logps(model, ids, torch.cat([pattn, cmask.long()], 1), lp)
        (logp * cmask).sum().backward()
        g = sum(float(p.grad.abs().sum()) for p in params if p.grad is not None)
        print(f"dry run ok: {len(prompts)} samples {texts}, adapter grad sum {g:.3g}, budget {budget:.3g} rl_flops, "
              f"peak memory {peak_mem_gb(dev):.2f} GB")
        return
    flops = 0.0
    curve = []
    last_hits = []
    t_eval = 0.0

    def measure(step, extra):
        nonlocal t_eval
        te = time.time()
        model.eval()
        acc, cells, hits = ev.accuracy(model, tok, dev)
        loss = ev.text_loss(model, tok, dev)
        t_eval += time.time() - te
        row = {"step": step, "rl_flops": flops, "acc": acc, "loss": loss, "seconds": round(time.time() - t0, 1),
               "cells": cells, **extra}
        last_hits[:] = hits
        curve.append(row)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        model.train()
        return row

    # the step-0 numbers are the base model's, the same for every run on a device: reuse them
    cache = os.path.join(TRACK, "data", f"base_{dev}.json")
    key = {"eval_sha": tasks.eval_sha(), "forget": [ev.FORGET_SEQS, ev.FORGET_LEN], "max_new": ev.MAX_NEW,
           "dtype": str(model.dtype)}
    try:
        with open(cache) as f:
            c = json.load(f)
        assert c["key"] == key
        start, base_hits = {**c["row"], "seconds": 0.0}, c["hits"]
        curve.append(start)
        print(json.dumps(start) + "  (base model, cached)", flush=True)
    except (OSError, ValueError, KeyError, AssertionError):
        start = measure(0, {})
        base_hits = list(last_hits)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w") as f:
            json.dump({"key": key, "row": start, "hits": base_hits}, f)
    t_train0 = time.time()
    rewards, mixed, kls = [], [], []
    step, max_step = 0, 0.0
    # budget mode stops unless one more step of 1.1x the largest step so far still fits, so the run ends within the budget
    while (step < a.steps) if a.steps else (flops + 1.1 * max_step <= budget):
        step += 1
        ts = time.time()
        probs = tasks.make_set(a.level, a.prompts, step)
        prompts = [p["prompt"] for p in probs for _ in range(a.group)]
        model.eval()
        with torch.no_grad():
            texts, ids, pattn, lp, cmask = ev.generate(model, tok, prompts, dev, sample=True, temperature=a.temp,
                                                       chunk=a.gen_chunk)
        tg = time.time() - ts
        r = torch.tensor([tasks.reward(probs[i // a.group], t) for i, t in enumerate(texts)], device=dev)
        rg = r.view(a.prompts, a.group)
        adv = ((rg - rg.mean(1, keepdim=True)) / (rg.std(1, keepdim=True) + 1e-4)).view(-1)
        attn = torch.cat([pattn, cmask.long()], 1)
        rewards.append(r.mean().item())
        mixed.append(((rg.std(1) > 0).float().mean()).item())
        # a group where every sample has the same reward has advantage 0: leave it out of the update (with beta > 0
        # the KL term still needs every sample). Only the sequences in the update are counted at 4N (+2N for KL).
        keep = torch.arange(len(prompts), device=dev) if a.beta > 0 else \
            (rg.std(1) > 0).repeat_interleave(a.group).nonzero().squeeze(1)
        step_flops = 2 * n_params * float(attn.sum()) + (4 + (2 if a.beta > 0 else 0)) * n_params * float(attn[keep].sum())
        flops += step_flops
        max_step = max(max_step, step_flops)
        n_tok = cmask[keep].sum().clamp(min=1)
        model.train()
        opt.zero_grad(set_to_none=True)
        kl_sum = 0.0
        for i in range(0, len(keep), a.micro):
            sl = keep[i:i + a.micro]
            m = cmask[sl].float()
            logp = token_logps(model, ids[sl], attn[sl], lp)
            loss = -(torch.exp(logp - logp.detach()) * adv[sl, None] * m).sum()
            if a.beta > 0:
                with torch.no_grad(), adapters_off(layers):
                    ref = token_logps(model, ids[sl], attn[sl], lp)
                d = ref - logp
                k3 = torch.exp(d) - d - 1
                loss = loss + a.beta * (k3 * m).sum()
                kl_sum += (k3.detach() * m).sum().item()
            (loss / n_tok).backward()
        kls.append(kl_sum / n_tok.item())
        if len(keep):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        if step <= 2 or step % 10 == 0:
            print(f"step {step}: reward {rewards[-1]:.3f}, mixed groups {mixed[-1]:.2f}, sample {tg:.1f} s, "
                  f"update {time.time() - ts - tg:.1f} s, rl_flops {flops:.3g}", flush=True)
        if a.eval_every and step % a.eval_every == 0 and (step < a.steps or not a.steps):
            measure(step, {"reward": sum(rewards[-a.eval_every:]) / a.eval_every})
    t_train = time.time() - t_train0 - t_eval
    tail = {"reward": sum(rewards[-5:]) / len(rewards[-5:]) if rewards else 0.0}
    if step > 0 and curve[-1]["step"] == step:  # the last periodic eval was at the final step: reuse it
        end = {**curve[-1], **tail}
        curve[-1] = end
    else:
        end = measure(step, tail)
    # paired standard error of the gain over the base model, item by item on the same held-out problems
    d = [x - y for x, y in zip(last_hits, base_hits)]
    md = sum(d) / len(d)
    se = math.sqrt(sum((x - md) ** 2 for x in d) / (len(d) - 1) / len(d))
    result = {**settings, "version": rules["version"], "steps": step, "budget": budget,
              "within_budget": flops <= budget, "within_forget_cap": end["loss"] - start["loss"] <= rules["forget_cap"],
              "acc0": start["acc"], "acc": end["acc"], "dacc": end["acc"] - start["acc"], "dacc_se": se,
              "loss0": start["loss"], "loss": end["loss"], "dloss": end["loss"] - start["loss"],
              "rl_flops": flops, "kl_last": sum(kls[-5:]) / max(1, len(kls[-5:])),
              "reward_first": rewards[0] if rewards else None, "reward_last": end["reward"],
              "mixed_mean": sum(mixed) / max(1, len(mixed)), "cells0": start["cells"], "cells": end["cells"],
              "curve": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in c.items() if k != "cells"}
                        for c in curve],
              "rl_seconds": round(t_train, 1), "eval_seconds": round(t_eval, 1),
              "train_seconds": round(time.time() - t0, 1), "peak_mem_gb": round(peak_mem_gb(dev), 3)}
    print("result " + json.dumps(result), flush=True)
    if a.per_item:
        with open(a.per_item, "w") as f:
            json.dump(last_hits, f)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
