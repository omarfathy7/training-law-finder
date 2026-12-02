# robot-tiny status (2026-12-01)

State: track built, baseline record run on this Mac (cpu), record folder passes `common/check_submission.py`.
Nothing committed.

Update 2026-12-02: committed and public. Current record 0.96 ± 0.01 (records/2026-12-01_local-frame-mixture/);
maintainer rerun on a MacBook CPU 0.95 ± 0.02, private starts 0.97 ± 0.02 (record README).

Baseline result line (`python3 train.py --record`, records/2026-12-01_baseline/train.log):

    result {"coverage": 0.57, "coverage_se": 0.06, "coverage_text": "0.57 ± 0.06", "success": 0.1, "eval_flops": 571260000.0, "eval_seed": "public", "eval_seconds": 12.1, "version": 1, "flops": 19999900000000.0, "counter": "all-ops-v1", "full_count": 19818400000000.0, "budget": 20000000000000.0, "steps": 87668, "params": 150304, "device": "cpu", "train_seconds": 258.4, "peak_rss_mb": 334}

Wall time: 272 s for the whole record run (258 s training with the full count, 12 s evaluation), load average
about 3.5. Without `--record` training is about 200 s (the 2e12 run took 19.6 s). Peak memory 338 MB.
Full count -0.91% vs the fast count, inside the 1% tolerance.

Checks done:
- `test_env.py --original`: env.py against Diffusion Policy's PushTKeypointsEnv (legacy=True), 5 seeds x 60
  random steps: observation gap 1.5e-5 px (float32), reward gap 5e-15. Demo 0 replayed from its recorded start
  reaches reward 0.937.
- Reference scores: pusher still 0.08 ± 0.02, random targets 0.13 ± 0.03; baseline at 2e12 FLOPs 0.43 ± 0.05.
- Bug caught by the first baseline run: eval.py passed only the newest observation per `act` call, so a policy
  executing 8 targets saw observations 8 steps apart while it was trained on consecutive steps (score 0.13, equal
  to random). `act` now gets every observation since the previous call; the baseline went to 0.57.

env.py is Diffusion Policy's PushT rewritten without pygame, gym, shapely, opencv or scikit-image (coverage by
convex polygon clipping, the 9 keypoints hard-coded from the original's sampling).

Open:
1. The run used Python 3.11 with torch 2.7.1 and pymunk 6.2.1. Not checked: whether pymunk 6.2.1 installs on
   Python 3.12+, or whether pymunk 7 gives the same physics.
2. `check_submission.py` does not check the private-seed rerun; eval.py reads `PUSHT_EVAL_SEED`, but there is no
   `--private-rerun` helper as in world-model-tiny yet.
3. With 50 episodes the standard error is 0.05-0.06, so a new record needs a gain of about 0.1 or more (paired
   test, fewer if both policies fail and succeed on the same episodes).
