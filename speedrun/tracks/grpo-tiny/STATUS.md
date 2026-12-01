Status 2026-12-01: track built, baseline run.
Baseline (records/2026-12-01_baseline): acc 0.207 -> 0.439 (gain 0.232, paired SE 0.016), dloss +0.011 nats,
7.69e13 of 8e13 RL FLOPs, 29 steps, 309 s on a MacBook Pro M4 CPU (4 threads); another training process shared
the CPU for the last ~2 minutes. Peak memory 1.96e9 bytes. check_submission.py passes.
Earlier design runs (logs/runs.jsonl, not in git): budget 1e14 without dropping zero-advantage groups, 22 steps,
acc 0.293; budget 1e14 with dropping, 38 steps, acc 0.442, 365 s.
Not done: no second run of the baseline (seed spread unknown), no sweeps; the run has not been tried on another
Mac or on Linux.
