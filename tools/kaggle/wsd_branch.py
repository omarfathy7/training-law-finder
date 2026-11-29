"""One WSD decay-share sweep as one trunk plus branches, using testbed/model.py and testbed/muon.py.

    python wsd_branch.py --d 512 --layers 8 --heads 8 --seq 256 --batch 32 --steps 8000 \
        --lr 0.003 --emb_lr 0.02 --head_lr 0.02 --shares 0.1,0.2,0.4,0.6,0.8 --out rows.jsonl

An independent WSD run with share f trains at the flat peak lr until step d0 = T - round(f*T), then decays
linearly to 0. Every run in a sweep is identical up to its own d0 (same init, same batches, same lr), so we
train the flat trunk once and, at each d0, save model + optimizer + data-RNG state, run that share's decay to
step T, evaluate, then restore the trunk and continue. Cost is T*(1 - f_min) + T*sum(f) steps instead of
T*len(shares). The schedule (warmup share, decay formula) is exactly testbed/train.py's lr_mult.

Mixed precision: --amp fp16 (T4/P100) uses autocast + GradScaler; Muon's Newton-Schulz runs in fp16 on GPUs
without bf16 tensor cores (--ns_dtype), which only changes the internal precision of the orthogonalization.
One JSON row per share, same fields as testbed/train.py plus sweep info.
"""
import argparse, copy, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TESTBED", os.path.join(HERE, "testbed")))
import model as tb_model  # noqa: E402
import muon as tb_muon  # noqa: E402


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="sweep")
    ap.add_argument("--out", default="rows.jsonl")
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff_mult", type=float, default=8 / 3)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--emb_lr", type=float, default=0.02)
    ap.add_argument("--head_lr", type=float, default=0.02)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--shares", default="0.1,0.2,0.4,0.6,0.8")
    ap.add_argument("--eval_tokens", type=int, default=0, help="0 = whole val.bin")
    ap.add_argument("--amp", choices=["none", "fp16", "bf16"], default="fp16")
    ap.add_argument("--ns_dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_steps", type=int, default=0, help="benchmark: stop the trunk after this many steps")
    ap.add_argument("--sched", choices=["wsd", "cos"], default="wsd", help="cos = one plain cosine run (no branches)")
    ap.add_argument("--qk_norm", type=int, default=1)
    ap.add_argument("--min_lr_frac", type=float, default=0.0)
    ap.add_argument("--unique_tokens", type=int, default=0,
                    help="cos only: keep the first N train tokens as non-overlapping seq+1 windows, shuffled epochs (cpu-8's flag)")
    return ap.parse_args(argv)


def patch_ns_dtype(kind):
    """testbed/muon.py casts to bf16 on CUDA; T4/P100 have no bf16 tensor cores, so allow fp16."""
    if kind in ("auto", "bf16"):
        if kind == "auto" and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
            kind = "fp16"
        else:
            return "bf16" if torch.cuda.is_available() else "fp32"
    dt = dict(fp16=torch.float16, fp32=torch.float32)[kind]
    a, b, c = tb_muon.NS_COEF

    @torch.no_grad()
    def ns5(G, steps=5, eps=1e-7):
        X = G.to(dt)
        tall = X.size(-2) > X.size(-1)
        if tall:
            X = X.mT
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
        for _ in range(steps):
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if tall:
            X = X.mT
        return X.to(G.dtype)
    tb_muon.ns5 = ns5
    return kind


def lr_mult(step, T, warmup, d0):
    """testbed/train.py lr_mult for sched=wsd with decay start d0 (d0 = T means no decay yet)."""
    w = int(round(warmup * T))
    if step < w:
        return (step + 1) / w
    if step < d0:
        return 1.0
    return 1.0 - (step - d0 + 1) / max(1, T - d0)


def plain_run(a, model, train_step, evaluate, dev):
    """One cosine run; 32-chunk train-loss trace. A single non-finite fp16 step is skipped by GradScaler and only
    counted (nonfinite_steps); the run counts as diverged when a whole chunk is non-finite or the val loss is."""
    T, n_chunk = a.steps, max(1, a.steps // 32)
    tr, acc, t0, div = [], 0.0, time.time(), False
    bad, bad_tot = 0, 0
    for step in range(T):
        l = train_step(step, T).detach()
        fin = torch.isfinite(l)
        acc = acc + torch.where(fin, l, torch.zeros_like(l)); bad = bad + (~fin).int()
        if (step + 1) % n_chunk == 0:
            nb = int(bad); bad_tot += nb
            v = (acc / (n_chunk - nb)).item() if nb < n_chunk else float("nan")
            acc, bad = 0.0, 0
            tr.append(round(v, 4) if math.isfinite(v) else None)
            if not math.isfinite(v):
                div = True; break
    vl = None if div else evaluate()
    if vl is not None and not math.isfinite(vl):
        vl, div = None, True
    toks = T * a.batch * a.seq
    row = dict(tag=a.tag, config=dict(d=a.d, layers=a.layers, heads=a.heads, seq=a.seq, batch=a.batch, steps=T, lr=a.lr,
               emb_lr=a.emb_lr, head_lr=a.head_lr, warmup=a.warmup, sched="cos", min_lr_frac=a.min_lr_frac,
               qk_norm=a.qk_norm, amp=a.amp, compile=a.compile, seed=a.seed, unique_tokens=a.unique_tokens),
               epochs=round(toks / a.unique_tokens, 3) if a.unique_tokens else 1.0, val_loss=round(vl, 5) if vl is not None else None, diverged=div, nonfinite_steps=bad_tot, train_trace=tr, steps_done=step + 1,
               params=model.n_params(False), nonemb_params=model.n_params(True), tokens=toks,
               tokens_per_nonemb_param=round(toks / model.n_params(True), 2),
               device=torch.cuda.get_device_name() if dev == "cuda" else dev, seconds=round(time.time() - t0, 1),
               max_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def main(argv=None):
    a = get_args(argv)
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available()
                                                 else "mps" if torch.backends.mps.is_available() else "cpu")
    ns_kind = patch_ns_dtype(a.ns_dtype) if dev == "cuda" else "fp32"
    torch.manual_seed(a.seed)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    train = np.fromfile(os.path.join(a.data, "train.bin"), dtype=np.uint16)
    val = np.fromfile(os.path.join(a.data, "val.bin"), dtype=np.uint16)
    meta = json.load(open(os.path.join(a.data, "meta.json")))
    vocab = int(meta.get("vocab", meta.get("vocab_size", 1024)))
    nwin = (len(val) - 1) // a.seq if not a.eval_tokens else max(1, a.eval_tokens // a.seq)
    val_w = torch.from_numpy(np.stack([val[i * a.seq:i * a.seq + a.seq + 1] for i in range(nwin)]).astype(np.int64))
    val_bytes = meta.get("val", {}).get("bytes_per_token")
    rng = np.random.default_rng(a.seed)
    ar = np.arange(a.seq + 1)

    if a.unique_tokens:
        assert a.sched == "cos", "unique_tokens only for plain cosine runs"
        n_w = max(1, a.unique_tokens // (a.seq + 1))
        assert n_w * (a.seq + 1) <= len(train)
        uniq = train[:n_w * (a.seq + 1)].reshape(n_w, a.seq + 1)
        ust = dict(order=rng.permutation(n_w), pos=0)

    def batch():
        if a.unique_tokens:
            out = []
            while len(out) < a.batch:
                if ust["pos"] == n_w:
                    ust["order"], ust["pos"] = rng.permutation(n_w), 0
                take = min(a.batch - len(out), n_w - ust["pos"])
                out.extend(ust["order"][ust["pos"]:ust["pos"] + take]); ust["pos"] += take
            return torch.from_numpy(uniq[np.array(out)].astype(np.int64)).to(dev, non_blocking=True)
        ix = rng.integers(0, len(train) - a.seq - 1, a.batch)
        return torch.from_numpy(train[ix[:, None] + ar].astype(np.int64)).to(dev, non_blocking=True)

    model = tb_model.GPT(vocab, a.d, a.layers, a.heads, a.seq, a.ff_mult, bool(a.qk_norm)).to(dev)
    opts = tb_muon.build_optimizers(model, a.lr, a.emb_lr, a.head_lr, 0.0)
    amp_dt = dict(fp16=torch.float16, bf16=torch.bfloat16).get(a.amp)
    use_amp = amp_dt is not None and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dt == torch.float16))
    fwd = torch.compile(model) if (a.compile and dev == "cuda") else model

    def loss_of(b):
        with torch.autocast("cuda", dtype=amp_dt, enabled=use_amp):
            logits = fwd(b[:, :-1])
        return F.cross_entropy(logits.float().reshape(-1, vocab), b[:, 1:].reshape(-1))

    def train_step(step, d0):
        loss = loss_of(batch())
        scaler.scale(loss).backward()
        if a.sched == "cos":
            w = int(round(a.warmup * a.steps))
            m = (step + 1) / w if step < w else a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, a.steps - w)))
        else:
            m = lr_mult(step, a.steps, a.warmup, d0)
        for o in opts:
            scaler.unscale_(o) if scaler.is_enabled() else None
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * m
            scaler.step(o) if scaler.is_enabled() else o.step()
        scaler.update()
        for o in opts:
            o.zero_grad(set_to_none=True)
        return loss

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot, n = 0.0, 0
        for i in range(0, len(val_w), 64):
            w = val_w[i:i + 64].to(dev)
            with torch.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                logits = fwd(w[:, :-1])
            tot += F.cross_entropy(logits.float().reshape(-1, vocab), w[:, 1:].reshape(-1), reduction="sum").item()
            n += w[:, 1:].numel()
        model.train()
        return tot / n

    if a.sched == "cos":
        return plain_run(a, model, train_step, evaluate, dev)
    shares = sorted({float(s) for s in a.shares.split(",")}, reverse=True)
    T = a.steps
    starts = [(T - int(round(f * T)), f) for f in shares]          # ascending d0
    trunk_end = starts[-1][0]
    n_params, n_nonemb = model.n_params(False), model.n_params(True)
    base = dict(d=a.d, layers=a.layers, heads=a.heads, seq=a.seq, batch=a.batch, steps=T, lr=a.lr,
                emb_lr=a.emb_lr, head_lr=a.head_lr, warmup=a.warmup, sched="wsd", min_lr_frac=0.0,
                amp=a.amp, ns_dtype=ns_kind, compile=a.compile, seed=a.seed, vocab=vocab)
    dev_name = torch.cuda.get_device_name() if dev == "cuda" else dev
    step, k, rows, steps_done, tstart = 0, 0, [], 0, time.time()
    diverged = False
    t50 = None
    nbad = 0
    while k < len(starts):
        d0, f = starts[k]
        while step < d0:
            loss = train_step(step, T)
            step += 1; steps_done += 1
            if steps_done == 50:
                if dev == "cuda": torch.cuda.synchronize()
                t50 = time.time()
            nbad = nbad + (~torch.isfinite(loss.detach())).int()  # GradScaler skips single non-finite fp16 steps
            if step % 200 == 0:
                if int(nbad) == 200:
                    diverged = True; break
                nbad = 0
            if a.max_steps and steps_done >= a.max_steps:
                break
        if a.max_steps and steps_done >= a.max_steps:
            break
        if diverged:
            break
        snap = dict(model=copy.deepcopy(model.state_dict()), opts=[copy.deepcopy(o.state_dict()) for o in opts],
                    scaler=copy.deepcopy(scaler.state_dict()), rng=copy.deepcopy(rng.bit_generator.state))
        tb = time.time(); s = step; last = []
        while s < T:
            loss = train_step(s, d0)
            s += 1; steps_done += 1
            if T - s < 20:
                last.append(loss.item())
        vl = evaluate()
        row = dict(tag=f"{a.tag}_f{f:g}", config=dict(base, decay=f), decay=f, val_loss=round(vl, 5),
                   val_bpb=round(vl / math.log(2) / val_bytes, 5) if val_bytes else None,
                   train_loss=round(float(np.mean(last)), 5) if last else None, diverged=not math.isfinite(vl),
                   params=n_params, nonemb_params=n_nonemb, tokens=T * a.batch * a.seq,
                   tokens_per_nonemb_param=round(T * a.batch * a.seq / n_nonemb, 2), device=dev_name,
                   branch_seconds=round(time.time() - tb, 1), finished=round(time.time(), 1))
        rows.append(row)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        model.load_state_dict(snap["model"])
        for o, sd in zip(opts, snap["opts"]):
            o.load_state_dict(sd)
        scaler.load_state_dict(snap["scaler"])
        rng.bit_generator.state = snap["rng"]
        del snap
        k += 1
    if dev == "cuda": torch.cuda.synchronize()
    el = time.time() - tstart
    summ = dict(summary=True, tag=a.tag, config=base, steps_done=steps_done, seconds=round(el, 1),
                total_seconds=round(time.time() - t0, 1), tok_per_s=round(steps_done * a.batch * a.seq / el),
                tok_per_s_steady=round((steps_done - 50) * a.batch * a.seq / (time.time() - t50)) if t50 and steps_done > 60 else None,
                params=n_params, nonemb_params=n_nonemb, device=dev_name, n_rows=len(rows), diverged=diverged,
                max_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(summ) + "\n")
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
