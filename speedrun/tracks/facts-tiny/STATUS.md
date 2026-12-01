# facts-tiny status (2026-12-01)

State: track built and baseline measured on this Mac (cpu). Nothing committed. No record folder yet.

Baseline result line (`python3 train.py`, data orders 0, 1, 2; run before `bpb_limit` and `decimals` were set
in track.json, so it shows the placeholder limit 9.0 and 3 decimals; with the final track.json the score is
0.15 ± 0.03 and val_bpb 2.0192 passes the 2.025 limit):

    result {"facts_kept": 0.148, "facts_kept_se": 0.0066, "facts_kept_orders": [0.1523, 0.1562, 0.1348], "val_bpb": 2.0192, "val_bpb_orders": [2.0217, 2.0179, 2.0179], "bpb_limit": 9.0, "bpb_ok": true, "version": 1, "flops": 29977200000000.0, "counter": "all-ops-v1", "budget": 30000000000000.0, "steps": 464, "tokens": 3801088, "planted": 8192, "params": 1115520, "device": "cpu", "schedule": "cos", "train_seconds": 551.3, "eval_seconds": 34.2}

Wall time: 149.6 / 183.7 / 218.0 s of training per run at load average about 9 (another session training on the
same Mac); 140.6 s for a run at lower load. Eval about 10 s per run. Peak memory about 1.5 GB.

Noise (one run per data order, baseline code): facts_kept 0.152, 0.156, 0.135, 0.203, 0.273 on orders 0-4
(sd 0.056); val_bpb 2.0217, 2.0179, 2.0179, 2.0217, 2.0153 (sd 0.0028). The per-person bootstrap standard
error of one run is 0.014-0.020, 3x smaller than the data-order spread, so the official score is a three-run
mean and the record gain is 0.09 (2 SE of the difference of two three-run means).

Open:
1. Record folder `records/2026-12-01_baseline/`: needs `python3 train.py --record | tee train.log` (full count of
   the first run; check_submission requires full_count in the log), then submission.json, README.md, train.py.
2. common/check_submission.py does not read `min_gain`, `orders`, `bpb_limit` or `param_limit` from track.json;
   eval.py enforces the parameter limit and reports bpb_ok, the 0.09 gain is a README rule for the maintainer.
3. Add a facts-tiny row to the tracks table in speedrun/README.md.
4. A smooth score (probability of the right value among the 148 words) may have a smaller data-order spread
   than the right/wrong share; untested.
