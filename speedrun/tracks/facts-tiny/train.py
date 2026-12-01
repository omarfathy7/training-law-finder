"""facts-tiny baseline: train a small GPT on FineWeb-Edu with 128 made-up people, each biography shown 64 times
between 35% and 60% of the FLOP budget and never again, then score the share of their 512 facts still answered
right at the end, under a validation-loss limit.

    python3 train.py                          # official score: one run on each data order 0, 1, 2 (about 7.5 min
                                              # on an M-series Mac CPU), prints the result line
    python3 train.py --record | tee train.log # record: the same, and counts every step of the first run
    python3 train.py --data-order 1           # one run on one data order (about 2.5 min), for development
    python3 train.py --schedule const         # reference schedules: cos (baseline), const, drop (lr 0 after facts)

FLOPs: one step is counted on the meta device before training (common/flops.py, every op charged, cached).
Model: RMSNorm, RoPE, QK-norm, SwiGLU, no biases, untied head. Muon on block matrices, Adam on the rest,
linear warmup then cosine to 0.
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

TRACK = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(TRACK, "eval.py")):  # a copy in records/<run>/ finds the track folder
    TRACK = os.path.dirname(TRACK)
sys.path[:0] = [TRACK, os.path.join(os.path.dirname(os.path.dirname(TRACK)), "common")]
import eval as ev  # noqa: E402
import facts as fx  # noqa: E402
import flops  # noqa: E402

BUDGET = 3e13  # the track budget, in FLOPs (README.md)
VOCAB = 1024
D_MODEL, N_LAYERS, N_HEADS, D_MLP = 128, 4, 4, 384
SEQ_LEN, BATCH = 256, 32
LR_MUON, LR_EMBED, LR_HEAD, LR_SCALAR = 0.04, 0.6, 0.008, 0.04  # one sweep: x0.5, x1, x2 (README)
WARMUP = 0.02  # share of steps with a linear warmup


class Rotary(nn.Module):
    def __init__(self, dim, max_len=1024):
        super().__init__()
        f = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        a = torch.outer(torch.arange(max_len).float(), f)
        self.register_buffer("cos", a.cos(), persistent=False)
        self.register_buffer("sin", a.sin(), persistent=False)

    def forward(self, x):  # x: B, H, T, hd
        T = x.size(2)
        c, s = self.cos[:T].to(x.dtype), self.sin[:T].to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        hd = D_MODEL // N_HEADS
        self.n1, self.n2 = nn.RMSNorm(D_MODEL), nn.RMSNorm(D_MODEL)
        self.q, self.k, self.v, self.o = (nn.Linear(D_MODEL, D_MODEL, bias=False) for _ in range(4))
        self.qn, self.kn = nn.RMSNorm(hd), nn.RMSNorm(hd)
        self.rope = Rotary(hd)
        self.w1, self.w3 = nn.Linear(D_MODEL, D_MLP, bias=False), nn.Linear(D_MODEL, D_MLP, bias=False)
        self.w2 = nn.Linear(D_MLP, D_MODEL, bias=False)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.w2.weight)

    def forward(self, x):
        B, T, _ = x.shape
        h = self.n1(x)
        q, k, v = (f(h).view(B, T, N_HEADS, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        q, k = self.rope(self.qn(q)), self.rope(self.kn(k))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).reshape(B, T, D_MODEL))
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_MODEL)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYERS))
        self.norm = nn.RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, idx):
        x = self.embed(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def newton_schulz(G, steps=5):
    """Approximate the nearest orthogonal matrix to G (Muon, Keller Jordan 2024)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.lerp_(p.grad, 1 - g["momentum"])
                u = newton_schulz(p.grad.lerp(buf, g["momentum"]))
                p.add_(u, alpha=-g["lr"] * max(1, p.size(0) / p.size(1)) ** 0.5)


def build():
    model = GPT()
    blocks = [p for n, p in model.named_parameters() if p.ndim == 2 and n.startswith("blocks.")]
    scalars = [p for n, p in model.named_parameters() if p.ndim < 2]
    muon = Muon(blocks, lr=LR_MUON)
    adam = torch.optim.Adam([dict(params=[model.embed.weight], lr=LR_EMBED),
                             dict(params=[model.head.weight], lr=LR_HEAD),
                             dict(params=scalars, lr=LR_SCALAR)], betas=(0.8, 0.95), eps=1e-10)
    return model, [muon, adam]


def train_step(model, opts, x, y, dtype):
    loss = F.cross_entropy(model(x).float().flatten(0, 1), y.flatten())  # every token weighted the same
    loss.backward()
    for o in opts:
        o.step()
    model.zero_grad(set_to_none=True)
    return loss.detach()


def lr_scale(i, n, schedule):
    w = max(1, int(WARMUP * n))
    if i < w:
        return (i + 1) / w
    if schedule == "const":
        return 1.0
    if schedule == "drop" and i >= fx.WINDOW[1] * n:  # reference only: stops learning after the facts
        return 0.0
    return 0.5 * (1 + math.cos(math.pi * (i - w) / max(1, n - w)))


def run(args, n_steps, step_flops, data_order, full):
    """One training run on one data order. Returns the run's result fields."""
    device = args.device
    torch.manual_seed(0)
    model, opts = build()  # built on cpu so the starting weights are the same on every machine
    model.to(device)
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    stream = fx.Stream(BATCH, SEQ_LEN, n_steps, data_order=data_order)
    probe_at = int(fx.WINDOW[1] * n_steps)
    meter = flops.Meter() if full else None
    t0 = time.time()
    for i in range(n_steps):
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * lr_scale(i, n_steps, args.schedule)
        x, y = stream.next(i)
        x, y = x.to(device), y.to(device)
        with meter.step() if meter else contextlib.nullcontext():
            loss = train_step(model, opts, x, y, torch.float32)
        if args.probe and i == probe_at:
            ok, _ = ev.recall(model, device)
            model.train()
            print(f"probe step {i}: facts right after the window {sum(ok) / len(ok):.3f}", flush=True)
        if i % 200 == 0 or i == n_steps - 1:
            print(f"order {data_order} step {i}/{n_steps} loss {loss.item():.4f} "
                  f"lr {lr_scale(i, n_steps, args.schedule):.3f} planted {stream.planted} "
                  f"time {time.time() - t0:.0f}s", flush=True)
    train_time = time.time() - t0
    stream.check_done()
    used = n_steps * step_flops
    counted = dict(flops=float(f"{used:.6g}"))
    if meter:
        diff = meter.total / used - 1
        print(f"full count {meter.total:.4g} ({diff:+.2%} vs fast) " + json.dumps(meter.report()))
        if abs(diff) > 0.01:  # past 1% the full count is the score
            used = meter.total
        counted.update(flops=float(f"{used:.6g}"), full_count=float(f"{meter.total:.6g}"))
    assert used <= args.budget, f"{used:.4g} FLOPs, over the budget {args.budget:.3g}"
    t1 = time.time()
    s = ev.score(model, SEQ_LEN, device)
    s.update(counted, data_order=data_order, planted=stream.planted, train_seconds=round(train_time, 1),
             eval_seconds=round(time.time() - t1, 1))
    print(f"order {data_order} " + json.dumps({k: v for k, v in s.items() if k != "per_item"}), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--record", action="store_true", help="record run: also count every step of the first run")
    ap.add_argument("--full-count", action="store_true", help="count every step (needed for non-standard ops)")
    ap.add_argument("--data-order", type=int, default=None, help="one run on this data order (not a score)")
    ap.add_argument("--schedule", choices=["cos", "const", "drop"], default="cos")
    ap.add_argument("--device", default="cpu", help="cpu (the measured baseline), mps or cuda")
    ap.add_argument("--probe", action="store_true", help="also print recall right after the planting window")
    args = ap.parse_args()
    assert not (args.record and (args.data_order is not None or args.budget != BUDGET)), \
        "a record runs every data order of the score at the track budget"
    orders = ev.ORDERS if args.data_order is None else (args.data_order,)
    n_params = sum(p.numel() for p in build()[0].parameters())
    print(f"device {args.device}, params {n_params:,}, budget {args.budget:.3g} FLOPs, data orders {orders}")
    t = time.time()
    step_flops, rep = flops.fast_count(build, train_step, (BATCH, SEQ_LEN), key=flops.code_key(sys.modules[__name__]),
                                       cache=os.path.join(TRACK, "out", "flops_cache.json"))
    n_steps = int(args.budget // step_flops)
    print(f"FLOPs per step {step_flops:.4g} (fast count, {time.time() - t:.2f}s), steps {n_steps}, "
          f"tokens {n_steps * BATCH * SEQ_LEN:,}")
    if rep["nonstandard"] and not (args.full_count or args.record):
        print(f"WARNING: non-standard ops {sorted(rep['nonstandard'])}: run with --full-count")
    elif not rep["nonstandard"]:
        print("standard ops, fast count is exact")

    runs = [run(args, n_steps, step_flops, k, args.full_count or (args.record and j == 0))
            for j, k in enumerate(orders)]
    if args.data_order is not None:
        return
    res = ev.combine(runs)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "per_item.json"), "w") as f:
        json.dump(res.pop("per_item"), f, separators=(",", ":"))
    flops_used = max(r["flops"] for r in runs)
    extra = {k: runs[0][k] for k in ("full_count",) if k in runs[0]}
    result = dict(**res, version=ev.TRACK["version"], flops=flops_used, counter=flops.COUNTER, **extra,
                  budget=args.budget, steps=n_steps, tokens=n_steps * BATCH * SEQ_LEN, planted=runs[0]["planted"],
                  params=n_params, device=args.device, schedule=args.schedule,
                  train_seconds=round(sum(r["train_seconds"] for r in runs), 1),
                  eval_seconds=round(sum(r["eval_seconds"] for r in runs), 1))
    print("result " + json.dumps(result))


if __name__ == "__main__":
    main()
