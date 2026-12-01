"""Speedrun baseline: behavior cloning with a small MLP on the PushT demonstrations until the FLOP budget is
used, then the mean coverage on the 50 fixed evaluation episodes.

    python3 train.py                  # from speedrun/tracks/robot-tiny/
    python3 train.py --budget 2e12    # shorter run, not a record
    python3 train.py --record         # record run: also counts every op of every step on this device

FLOPs: one step is counted on the meta device before training (common/flops.py, every op charged, cached),
the same counter as lm-tiny.

Model (the plain behavior cloning row of robot learning papers, e.g. the "BC" row of VQ-BeT on PushT): an MLP
maps the last 2 observations (40 numbers) to the next 16 targets (32 numbers); at test time it executes 8 of
them, then looks again (action chunking, as in Diffusion Policy). 3 hidden layers of 256, Mish, MSE loss.
Observations and actions are scaled to [-1, 1] per number (min and max over the demonstrations).
Adam, constant learning rate, then a linear cooldown to 0 over the last 30% of steps.
"""
import argparse
import contextlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRACK = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(TRACK, "eval.py")):  # a copy in records/<run>/ finds the track folder
    TRACK = os.path.dirname(TRACK)
sys.path[:0] = [TRACK, os.path.join(os.path.dirname(os.path.dirname(TRACK)), "common")]  # eval, flops
import eval as ev  # noqa: E402
import flops  # noqa: E402

BUDGET = 2e13  # the speedrun budget, in FLOPs (README.md)
N_OBS, HORIZON, N_ACT = 2, 16, 8  # observations in, targets predicted, targets executed
OBS_DIM, ACT_DIM = 20, 2
WIDTH = 256  # hidden layer width, 3 hidden layers
BATCH = 256
LR, COOLDOWN = 1e-3, 0.3


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_OBS * OBS_DIM, WIDTH), nn.Mish(), nn.Linear(WIDTH, WIDTH), nn.Mish(),
                                 nn.Linear(WIDTH, WIDTH), nn.Mish(), nn.Linear(WIDTH, HORIZON * ACT_DIM))

    def forward(self, obs):  # (B, N_OBS, OBS_DIM) scaled -> (B, HORIZON, ACT_DIM) scaled
        return self.net(obs.flatten(1)).view(-1, HORIZON, ACT_DIM)


def build():
    model = MLP()
    return model, [torch.optim.Adam(model.parameters(), lr=LR)]


def train_step(model, opts, obs, act):
    loss = F.mse_loss(model(obs), act)
    loss.backward()
    for o in opts:
        o.step()
    model.zero_grad(set_to_none=True)
    return loss.detach()


def make_inputs():  # the arguments of train_step after model and optimizers, for the FLOP count
    return torch.zeros(BATCH, N_OBS, OBS_DIM), torch.zeros(BATCH, HORIZON, ACT_DIM)


def load_windows():
    """Every step t of every demo gives one example: observations t-1, t and targets t-1 ... t+14, padded at
    the ends of each demo by repeating its first or last step (Diffusion Policy's sampler). Scaled to [-1, 1]."""
    d = np.load(os.path.join(TRACK, "data", "pusht.npz"))
    obs, act, ends = d["obs"], d["action"], d["episode_ends"]
    lo_o, hi_o, lo_a, hi_a = obs.min(0), obs.max(0), act.min(0), act.max(0)
    xs, ys, start = [], [], 0
    for end in ends:
        t = np.arange(start, end)
        oi = np.clip(t[:, None] + np.arange(-N_OBS + 1, 1), start, end - 1)
        ai = np.clip(t[:, None] + np.arange(-N_OBS + 1, HORIZON - N_OBS + 1), start, end - 1)
        xs.append(obs[oi])
        ys.append(act[ai])
        start = end
    x = (np.concatenate(xs) - lo_o) / (hi_o - lo_o) * 2 - 1
    y = (np.concatenate(ys) - lo_a) / (hi_a - lo_a) * 2 - 1
    scale = dict(lo_o=lo_o, hi_o=hi_o, lo_a=lo_a, hi_a=hi_a)
    return torch.from_numpy(x).float(), torch.from_numpy(y).float(), {k: torch.from_numpy(v) for k, v in scale.items()}


class Policy:
    """What eval.py runs: keeps the last N_OBS observations, returns N_ACT targets."""
    def __init__(self, model, scale):
        self.model, self.s = model, scale

    def reset(self, n):
        self.hist = None

    def act(self, obs):
        o = (obs - self.s["lo_o"]) / (self.s["hi_o"] - self.s["lo_o"]) * 2 - 1  # (B, n, 20): steps since last call
        if self.hist is None:  # start of the episode: repeat the first observation, as the training windows do
            self.hist = o[:, :1].repeat(1, N_OBS, 1)
        self.hist = torch.cat([self.hist, o], 1)[:, -N_OBS:]
        a = self.model(self.hist)[:, N_OBS - 1:N_OBS - 1 + N_ACT]
        return (a + 1) / 2 * (self.s["hi_a"] - self.s["lo_a"]) + self.s["lo_a"]


def peak_rss_mb():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1e6 if sys.platform == "darwin" else r / 1e3)  # bytes on macOS, KB on Linux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--full-count", action="store_true",
                    help="also count every op of every step on this device; needed only for entries with FFT, "
                         "decompositions, sorts, scans or scatters")
    ap.add_argument("--record", action="store_true", help="record run: the same as --full-count")
    args = ap.parse_args()
    full = args.full_count or args.record
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = "cpu"  # a small MLP runs fastest on the cpu
    torch.manual_seed(0)
    model, opts = build()
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    n_params = sum(p.numel() for p in model.parameters())
    x, y, scale = load_windows()
    print(f"device {device}, params {n_params:,}, budget {args.budget:.3g} FLOPs, examples {len(x):,}")

    t = time.time()
    step_flops, rep = flops.fast_count_inputs(build, train_step, make_inputs, key=flops.code_key(sys.modules[__name__]),
                                              cache=os.path.join(TRACK, "out", "flops_cache.json"))
    n_steps = int(args.budget // step_flops)
    print(f"FLOPs per step {step_flops:.4g} (fast count, {time.time() - t:.2f}s), steps {n_steps}, "
          f"epochs {n_steps * BATCH / len(x):.1f}")
    print("top ops " + json.dumps(rep["top_ops"]))
    if rep["nonstandard"] and not full:
        print(f"WARNING: non-standard ops {sorted(rep['nonstandard'])}: run with --full-count to see your real budget")
    elif not rep["nonstandard"]:
        print("standard ops, fast count is exact")

    meter = flops.Meter() if full else None
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    for i in range(n_steps):
        lr_scale = min(1.0, (1 - i / n_steps) / COOLDOWN)
        for o in opts:
            for gr in o.param_groups:
                gr["lr"] = gr["base_lr"] * lr_scale
        idx = torch.randint(0, len(x), (BATCH,), generator=g)
        xb, yb = x[idx], y[idx]
        with meter.step() if meter else contextlib.nullcontext():
            loss = train_step(model, opts, xb, yb)
        if i % 2000 == 0 or i == n_steps - 1:
            print(f"step {i}/{n_steps} loss {loss.item():.5f} flops {(i + 1) * step_flops:.4g} "
                  f"time {time.time() - t0:.0f}s", flush=True)
    train_time = time.time() - t0
    used = n_steps * step_flops
    counted = dict(flops=float(f"{used:.6g}"), counter=flops.COUNTER)
    if meter:
        diff = meter.total / used - 1
        print(f"full count {meter.total:.4g} ({diff:+.2%} vs fast) " + json.dumps(meter.report()))
        if abs(diff) > 0.01:  # README: past 1% the full count is the score
            used = meter.total
        counted.update(flops=float(f"{used:.6g}"), full_count=float(f"{meter.total:.6g}"))
    assert used <= args.budget * 1.0001, f"{used:.4g} FLOPs, over the budget {args.budget:.3g}"

    model.eval()
    score = ev.score(Policy(model, scale))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "per_item.json"), "w") as f:
        json.dump(score.pop("per_item"), f, separators=(",", ":"))
    result = dict(**score, version=ev.TRACK["version"], **counted, budget=args.budget, steps=n_steps,
                  params=n_params, device=device, train_seconds=round(train_time, 1), peak_rss_mb=peak_rss_mb())
    print("result " + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
