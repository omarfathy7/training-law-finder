# Baseline: 0.15 ± 0.03 facts kept (val_bpb 2.0192)

4 layers, width 128, 4 heads, MLP 384, 1,115,520 parameters (RMSNorm, RoPE, QK-norm, SwiGLU, no biases, untied
head). Muon on the block matrices, Adam on the rest, linear warmup over 2% of the steps, then cosine to 0.
464 steps of 32 x 256 tokens per run, 2.998e13 FLOPs per run.

| data order | facts kept | val_bpb | training |
|---|---|---|---|
| 0 | 0.1523 | 2.0217 | 150 s |
| 1 | 0.1562 | 2.0179 | 184 s |
| 2 | 0.1348 | 2.0179 | 218 s |
| mean | 0.148 | 2.0192 | 551 s |

The score is 0.15 ± 0.03: the ± is 2 standard errors of a three-run mean from the spread over five data orders
(sd 0.056 per run). val_bpb 2.0192 is under the 2.025 limit.

Run from `speedrun/tracks/facts-tiny/`: `python3 records/2026-12-01_baseline/train.py`. CPU, 4 threads, MacBook
M-series, at load average about 9 (another training process shared the CPU), so the wall times are long.
`per_item.json` holds the share of each of the 128 people's 4 facts answered right, averaged over the three runs.

The log was printed before track.json got its final `bpb_limit` and `decimals`, so its result line shows the
placeholder limit 9.0 and 3 decimals. The run was made without `--record`, so the log has no full count;
`check_submission.py --count` on 2026-12-02 counted 3 real cpu steps at 6.44748e10 FLOPs against the fast count
6.46061e10 (-0.20%, standard ops only), and track.json lists the baseline under `full_count_exempt`.
