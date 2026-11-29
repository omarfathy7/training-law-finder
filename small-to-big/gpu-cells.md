# GPU target cells (Kaggle T4 x2, free)

Each cell is a fixed GPU setting that a CPU box predicts before it runs. The box freezes its prediction
(sha256 + time) after reading the cell note in its `~/research/` and before the kernel is pushed. Scores go to
`small-to-big/proxy-scores.jsonl` (rows with `_src: work/gpu-scale-wsd/proxy-scores.jsonl`, `frozen: true`).
Results: [GPU-RESULTS.md](GPU-RESULTS.md). Code: [`tools/kaggle/wsd_branch.py`](../tools/kaggle/README.md) (testbed model: RMSNorm, RoPE, QK-norm, SwiGLU, untied head,
Muon on block matrices, Adam on the rest), packed by `make_kernel.py`, scored by `score.py` (WSD) and
`score_gpu.py` (r2m, r3b, r4r). Common settings: FineWeb-Edu, vocab 1,024, seq 256, 8 layers, heads = d/64,
fp16 + torch.compile, no weight decay. Kernels run 20-30 minutes; output arrives when a kernel ends.

Non-embedding params: d64 428K, d128 1.61M, d256 6.43M, d512 25.3M.

## How the cells were picked

A good target cell is one where the candidate rules disagree by more than the measurement noise.
1. List every rung the box trusts (and the published law, and "no change").
2. Compute each one's prediction over a grid of possible cells (width, tokens, batch, epochs).
3. Keep the cells where the predictions differ by at least 2x the noise (GPU noise: 0.0012 nats between two
   identical runs; lr-grid noise: about 0.17 in ln lr at x sqrt2 spacing).
4. Overlap the CPU sizes at the bottom (d128L8 = 1.61M, the size of the largest CPU rungs) so the ladder shows
   where an answer stops changing ("faithful scale"), then go up 4x and 16x.

## cpu-1 WSD decay share (rounds r1a, r1s/r1t)

Quantity: best decay share on the grid 0.1/0.2/0.4/0.6/0.8, regret of each rule's pick, 20% gap.
Branched sweep: `wsd_branch.py --d <d> --layers 8 --heads <d/64> --steps 8000 --lr <lr> --shares 0.1,0.2,0.4,0.6,0.8`

| cell | d | steps | lrs | why |
|---|---|---|---|---|
| r1s_d64L8_T8000 | 64 | 8,000 | 0.006, 0.012 | overlaps cpu-1's widths |
| r1s_d128L8_T8000 | 128 | 8,000 | 0.003, 0.006 | 4x params |
| r1s_d512L8_T8000 | 512 | 8,000 | 0.0015, 0.003 | 60x params; formula (f* ≈ 0.4) and headline (0.6) disagree |
| r1a_d256L4_T8000 | 256 (4 layers) | 8,000 | 0.00075-0.012 | lr sweep at one size (deleted 11:40 before it ended) |

## cpu-12 max stable lr (round r2m)

Quantity: the edge (lr where final val loss = best + 0.5, cpu-12's edge()) and the best lr.
`--sched cos --steps 1500 --batch 32 --lr L --emb_lr L --head_lr L --qk_norm {0,1}`, lr grid 1e-3 x 1.4^k, k = 2..14
(+16, 18 with QK-norm).

| cell | d | QK-norm | why |
|---|---|---|---|
| r2m_d128L8_qk0/qk1_T1500 | 128 | off / on | overlaps CPU widths |
| r2m_d256L8_qk0/qk1_T1500 | 256 | off / on | slope -1 (C/width) vs -0.65 starts to separate |
| r2m_d512L8_qk0/qk1_T1500 | 512 | off / on | separation 1.6x; depth-8 correction tested |

## cpu-6 critical batch (round r3b)

Quantity: token multiplier m = tokens batch B needs / tokens batch 16 needs, to reach the loss batch B reaches at
D = 16.8M tokens (read off the lr-tuned batch-16 curve at D, D/2, D/4, D/8).
`--sched cos --batch {16,64,256} --steps D/(B*256) --lr L --emb_lr 0.02 --head_lr 0.02`, 3 lrs x sqrt2 per run group.

| cell | d | batch (tokens/step) | why |
|---|---|---|---|
| d128L8_b64, d128L8_b256 | 128 | 16k, 65k | same params as cpu-6's width-256 rung |
| d256L8_b64, d256L8_b256 | 256 | 16k, 65k | B_c as tokens (m = 4.7-6.1 at b256) vs as sequences (m = 1.6) |
| d512L8_b64, d512L8_b256 | 512 | 16k, 65k | 16x params: does B_c shrink with width (CPU: 12.4k → 8.9k)? |

## cpu-8 data repetition (round r4r)

Quantity: best-lr ratio lr*(E)/lr*(1) and tuned excess loss dL(E), at fixed total tokens D, unique = D/E.
`--sched cos --batch 32 --lr L --emb_lr L --head_lr L --unique_tokens D/E`, 5 lrs per E.

| cell | d | D | D/N_total | why |
|---|---|---|---|---|
| d128L8_D32M_E8/E16 | 128 | 33.6M | 17.9 | R_c(D/N) knee predicts 0.59 at E8, a fixed knee 0.34 |
| d256L8_D16M_E8/E16 | 256 | 16.8M | 2.41 | both rules agree (control) |
| d512L8_D16M_E8/E16 | 512 | 16.8M | 0.64 | R_c knee 0.20 vs fixed knee 0.34 |

## Next boxes (after these): cpu-13 depth transfer, cpu-9 vocab size, cpu-11 MoE granularity, cpu-2 warmup length.
