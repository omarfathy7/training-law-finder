"""Imitate runs in the coordinate frame of the T-shaped block."""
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
# All positions are in pixels. The two endpoints of the crossbar define the
# coordinate frame. Use the current frame for the entire history and plan.
N_OBS, HORIZON, N_ACT = 4, 16, 8
OBS_DIM, ACT_DIM = 20, 2
WIDTH, BATCH = 256, 512
LR, COOLDOWN = 1e-3, 0.35
MODES = 4


def to_local(vector, axis):
    x, y = vector.unbind(-1)
    c, s = axis.unbind(-1)
    return torch.stack((x * c + y * s, y * c - x * s), -1)


def to_world(vector, axis):
    x, y = vector.unbind(-1)
    c, s = axis.unbind(-1)
    return torch.stack((x * c - y * s, x * s + y * c), -1)


def features(obs):
    left, right = obs[..., 2:4], obs[..., 4:6]
    centers = (left + right) * 0.5
    axes = (right - left) / 121.9
    center, axis = centers[:, -1], axes[:, -1]
    pusher = obs[:, -1, -2:]
    rel_pusher = to_local(pusher - center, axis) / 75
    rel_goal = to_local(256 - center, axis) / 100
    # sin and cos of the angle between the crossbar and goal crossbar.
    c, s = axis.unbind(-1)
    angle = torch.stack(((s - c) * 0.70710678, (c + s) * 0.70710678), -1)
    pusher_motion = to_local(pusher - obs[:, 0, -2:], axis) / 30
    block_motion = to_local(center - centers[:, 0], axis) / 20
    turn = to_local(axes[:, 0], axis)[:, 1:] * 5
    x = torch.cat([rel_pusher, rel_goal, angle, pusher_motion, block_motion, turn], -1)
    return x, pusher, axis


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(11, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH),
                                 nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU(),
                                 nn.Linear(WIDTH, MODES * (HORIZON * 2 + 1)))

    def forward(self, x):
        pred = self.net(x).reshape(-1, MODES, HORIZON * 2 + 1)
        return pred[..., :-1].reshape(-1, MODES, HORIZON, 2), pred[..., -1]


def build(device=None):
    model = MLP()
    if device is not None:
        model = model.to(device)
    return model, [torch.optim.Adam(model.parameters(), lr=LR, foreach=False)]


def train_step(model, opts, obs, act):
    x, pusher, axis = features(obs)
    y = to_local(act - pusher[:, None], axis[:, None]) / 75
    # The T and its goal are mirror-symmetric. Flip lateral coordinates
    # together with the signs of relative yaw and angular velocity.
    sign = torch.randint_like(x[:, :1], 2) * 2 - 1
    one = torch.ones_like(sign)
    signs = torch.cat([sign, one] * 5 + [sign], 1)
    y = y * torch.cat((sign, one), 1)[:, None]
    plans, logits = model(x * signs)
    errors = F.smooth_l1_loss(plans, y[:, None].expand_as(plans), beta=0.15,
                              reduction="none").mean((-1, -2))
    best_error, best = errors.min(1)
    loss = best_error.mean() + 0.07 * F.cross_entropy(logits, best.detach())
    loss.backward()
    opts[0].step()
    model.zero_grad(set_to_none=True)
    return loss.detach()


def make_inputs():
    return torch.zeros(BATCH, N_OBS, OBS_DIM), torch.zeros(BATCH, HORIZON, ACT_DIM)


def load_windows():
    data = np.load(os.path.join(TRACK, "data", "pusht.npz"))
    obs, act = data["obs"], data["action"]
    xs, ys, start = [], [], 0
    for end in data["episode_ends"]:
        t = np.arange(start, end)[:, None]
        xs.append(obs[(t + np.arange(1 - N_OBS, 1)).clip(start, end - 1)])
        ys.append(act[(t + np.arange(HORIZON)).clip(start, end - 1)])
        start = end
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


class Policy:
    def __init__(self, model):
        self.model = model

    def reset(self, n):
        self.hist = None
        self.rng = torch.Generator().manual_seed(42)

    def act(self, obs):
        if self.hist is None:
            self.hist = obs[:, :1].repeat(1, N_OBS, 1)
        self.hist = torch.cat([self.hist, obs], 1)[:, -N_OBS:]
        x, pusher, axis = features(self.hist)
        plans, logits = self.model(x)
        mode = torch.multinomial(logits.softmax(1), 1, generator=self.rng)
        plan = plans[torch.arange(len(plans)), mode[:, 0]]
        return pusher[:, None] + to_world(plan[:, :N_ACT] * 75, axis[:, None])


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
    ap.add_argument("--save", help="optional output file for the trained weights")
    args = ap.parse_args()
    full = args.full_count or args.record
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    model, opts = build(device)
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    n_params = sum(p.numel() for p in model.parameters())
    x, y = (v.to(device) for v in load_windows())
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
    if device == "cuda":
        torch.cuda.synchronize()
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

    model.cpu().eval()
    torch.set_float32_matmul_precision("highest")
    if args.save:
        torch.save(model.state_dict(), args.save)
    score = ev.score(Policy(model))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "per_item.json"), "w") as f:
        json.dump(score.pop("per_item"), f, separators=(",", ":"))
    result = dict(**score, version=ev.TRACK["version"], **counted, budget=args.budget, steps=n_steps,
                  params=n_params, device=device, train_seconds=round(train_time, 1), peak_rss_mb=peak_rss_mb())
    print("result " + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
