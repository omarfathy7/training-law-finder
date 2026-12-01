"""Score a PushT policy on 50 fixed evaluation episodes: mean coverage, higher is better.

    per episode   max over its 300 steps of clip(coverage / 0.95, 0, 1)
    score         mean over the 50 episodes, start seeds 100000 ... 100049

This is the PushT "target area coverage" metric of Diffusion Policy (Chi et al., 2023): its runners start test
episodes at seed 100000 and report the max reward per episode. A policy that pushes the T fully onto the target
scores 1.0 on that episode; one that never touches it scores the coverage of the random start, often 0.
The standard error is bootstrapped over the 50 episodes (common/stats.py).

The policy is an object with
    reset(n)          called once before the 50 episodes start (all run side by side)
    act(obs) -> a     obs: float32 tensor (50, n, 20), the observations of every step since the previous call,
                           newest last (n = 1 on the first call, the start of the episode)
                      a:   float tensor (50, k, 2), the next k >= 1 targets; all k are executed, then act is called
                           again (action chunking). The policy keeps its own history of observations.
act runs only PyTorch ops on the trained weights, never calls env.py, under no_grad. Every op of act is counted
with common/flops.py and returned as eval_flops; the cap is track.json "eval_budget".

Private seed: a maintainer reruns a record with PUSHT_EVAL_SEED set to a seed that is never written in the
repository; the episodes then start at that seed instead of 100000, and the two scores must agree within 2
standard errors of their difference.

    python3 eval.py                     # reference scores (pusher stays still, random targets)
    python3 eval.py --seed S            # the same on episodes starting at seed S
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import env

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
import flops  # noqa: E402
import stats  # noqa: E402

TRACK = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "track.json")))
SEED0, EPISODES, MAX_STEPS = 100000, TRACK["eval_items"], 300
EVAL_BUDGET = TRACK["eval_budget"]
PRIVATE_ENV = "PUSHT_EVAL_SEED"  # set only by a maintainer for the private rerun


@torch.no_grad()
def episode_scores(policy, seed0=SEED0, meter=None):
    """Per-episode score, float64 (EPISODES,). All episodes run side by side; an episode that reaches 95%
    coverage stops early (its score is already 1.0)."""
    envs = [env.PushT() for _ in range(EPISODES)]
    obs = np.stack([e.reset(seed0 + i) for i, e in enumerate(envs)])
    best = np.zeros(EPISODES)
    done = np.zeros(EPISODES, bool)
    policy.reset(EPISODES)
    t, seen = 0, [obs.copy()]
    while t < MAX_STEPS and not done.all():
        x = torch.from_numpy(np.stack(seen, 1))
        if meter is not None:
            with meter.step():
                a = policy.act(x)
        else:
            a = policy.act(x)
        a = a.detach().cpu().double().numpy()
        assert a.ndim == 3 and a.shape[0] == EPISODES and a.shape[2] == 2 and a.shape[1] >= 1, a.shape
        seen = []
        for k in range(a.shape[1]):
            if t >= MAX_STEPS:
                break
            for i, e in enumerate(envs):
                if done[i]:
                    continue
                obs[i], r, _, d = e.step(a[i, k])
                best[i] = max(best[i], r)
                done[i] = d
            seen.append(obs.copy())
            t += 1
    return best


def score(policy):
    """The track's score: coverage (mean per-episode score), coverage_se, the text "0.31 ± 0.04" at the track's
    decimals, success (share of episodes above 95% coverage), eval_flops, eval_seed and per_item (each
    episode's score, 4 decimals)."""
    private = os.environ.get(PRIVATE_ENV)
    seed0 = int(private) if private else SEED0
    meter = flops.Meter()
    t = time.time()
    item = episode_scores(policy, seed0, meter)
    if meter.total > EVAL_BUDGET:
        print(f"WARNING: evaluation used {meter.total:.4g} FLOPs, over the cap {EVAL_BUDGET:.3g}: not a valid record")
    se = stats.se_of_mean(item)
    d = TRACK.get("decimals", stats.decimals(se))
    return dict(coverage=round(float(item.mean()), d), coverage_se=round(se, d),
                coverage_text=stats.fmt(item.mean(), se, d), success=round(float((item >= 1).mean()), 3),
                eval_flops=float(f"{meter.total:.6g}"), eval_seed="private" if private else "public",
                eval_seconds=round(time.time() - t, 1), per_item=[round(float(x), 4) for x in item])


class Still:
    """Reference: the pusher stays where it starts."""
    def reset(self, n):
        pass

    def act(self, obs):
        return obs[:, -1:, 18:20].clone()


class Random:
    """Reference: a random target every step, uniform over the area."""
    def reset(self, n):
        self.g = torch.Generator().manual_seed(0)

    def act(self, obs):
        return torch.rand(obs.shape[0], 1, 2, generator=self.g) * 512


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, help="start the episodes at this seed instead of 100000")
    args = ap.parse_args()
    if args.seed is not None:
        os.environ[PRIVATE_ENV] = str(args.seed)
    for name, p in (("pusher stays still", Still()), ("random targets", Random())):
        r = score(p)
        print(f"{name}: coverage {r['coverage_text']}, success {r['success']}, eval {r['eval_seconds']}s")
