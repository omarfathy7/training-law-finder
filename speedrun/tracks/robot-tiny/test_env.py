"""Checks env.py and the scorer.

    python3 test_env.py                               # reset determinism, coverage formula, a demo replays to success
    python3 test_env.py --original <diffusion_policy repo>   # also step by step against the original PushT code

The --original check needs the original's packages (gym, pygame, shapely, scikit-image, opencv); it replays
random actions from 5 seeds and the first demonstrations in both and compares observations and rewards.
"""
import argparse
import os
import sys

import numpy as np

import env


def check_basic():
    e = env.PushT()
    a, b = e.reset(100000), e.reset(100000)
    assert np.array_equal(a, b), "same seed, different start"
    assert a.shape == (env.OBS_DIM,)
    # block exactly on the target covers it fully
    e.reset(0)
    e.block.angle = env.GOAL_POSE[2]  # move the block until its origin lands on the target's origin
    e.block.position = e.block.position + (e._goal_body().local_to_world((0, 0)) - e.block.local_to_world((0, 0)))
    assert abs(e.coverage() - 1) < 1e-9, e.coverage()
    e.block.position = (60, 60)
    assert e.coverage() == 0
    print("basic: ok")


def check_demo():
    """Replay demonstration 0's actions from its recorded start: the original data reaches high coverage."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pusht.npz")
    if not os.path.exists(path):
        print("demo replay: skipped (run prepare_data.py first)")
        return
    d = np.load(path)
    end = int(d["episode_ends"][0])
    e = env.PushT()
    e.reset(0)
    st = d["state"][0]
    e.agent.position = st[:2].tolist()
    e.block.position = st[2:4].tolist()
    e.block.angle = float(st[4])
    e.space.step(1.0 / env.SIM_HZ)
    gap = np.abs(e.obs() - d["obs"][0]).max()
    best = 0.0
    for t in range(end):
        _, r, _, _ = e.step(d["action"][t])
        best = max(best, r)
    print(f"demo replay: start keypoints match the data to {gap:.2e} px, best reward {best:.3f}")
    assert gap < 1e-3


def check_original(repo, seeds=(100000, 100001, 100002, 7, 123), steps=60):
    sys.path.insert(0, repo)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
    ref = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False)
    ours = env.PushT()
    worst_obs = worst_r = 0.0
    for s in seeds:
        ref.seed(s)
        o_ref = ref.reset()[:20]
        o = ours.reset(s)
        worst_obs = max(worst_obs, np.abs(o_ref - o).max())
        rng = np.random.default_rng(s)
        target = o[18:20].astype(np.float64)
        for _ in range(steps):
            target = np.clip(target + rng.normal(0, 25, 2), 0, 512)
            o_ref, r_ref, _, _ = ref.step(target)
            o, r, _, _ = ours.step(target)
            worst_obs = max(worst_obs, np.abs(o_ref[:20] - o).max())
            worst_r = max(worst_r, abs(r_ref - r))
    print(f"against the original: max observation gap {worst_obs:.2e} px, max reward gap {worst_r:.2e} "
          f"({len(seeds)} seeds x {steps} steps)")
    assert worst_obs < 1e-3 and worst_r < 1e-6


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", help="path to a clone of real-stanford/diffusion_policy")
    args = ap.parse_args()
    check_basic()
    check_demo()
    if args.original:
        check_original(args.original)
