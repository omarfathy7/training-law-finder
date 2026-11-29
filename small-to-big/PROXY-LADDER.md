# Proxy Ladder: which CPU experiments predict a GPU experiment

Main goal of the CPU boxes from 2026-11-29 09:30 SGT (Vuk). This replaces "one rule per box, then a blog post" as the top goal; each box keeps its question, but the question now serves this goal.

## The question

One GPU run is the truth. Many cheap CPU runs are proxies. **Which CPU setups, and which kinds of rules, predict what the GPU run will show?**

A "proxy" is a CPU experiment that is meant to stand in for a bigger one. A "rung" is one proxy setup (width, depth, vocab, seq length, batch, steps, data). The ladder is the set of rungs. We measure how well each rung, and the rule fitted across rungs, predicts the GPU result, before the GPU run exists.

Example. cpu-1's rule says the best WSD decay share is 0.4-0.6 at a tuned lr. The GPU target is a 50M-param model at seq 512, vocab 8192, 20 tokens per param. Before the GPU run, each CPU rung predicts the best share and the cost of 20%. The GPU run then scores every rung. A rung that keeps getting it right is a good proxy; a rung that misses tells us which knob breaks transfer.

## Four sides of attack (Vuk, 2026-11-29: "attack from any side")

The goal is not only to check today's CPU rules on a GPU. It is to learn **what kind of CPU research predicts GPU and bigger runs at all**, so future CPU studies are chosen for that.

| Side | Direction | What it does | Output |
|---|---|---|---|
| A. Bottom-up | CPU rule → GPU | Freeze a CPU rule's prediction, run the GPU cell, score | Which current rules transfer |
| B. Top-down | GPU or published phenomenon → smallest CPU copy | Take a known big-model effect (Chinchilla ~20 tokens per param, critical batch growing as loss falls, μP lr transfer, warmup need) and shrink the setup until the effect breaks | The minimum scale that still shows each effect |
| C. Shrink ladder | One setup, many sizes | Run the same experiment from GPU size down to CPU size with the same code (for example 50M, 12M, 3M, 800K, 200K). Read off where the answer stops changing | Per knob: the "faithful scale", below which the answer is wrong |
| D. Meta | Scored pairs → transfer predictors | From all scored (CPU rule, GPU cell) pairs, find what predicts transfer: scale-free form, invariance under P9, cause in noise and curvature, distance to the "cannot" list, exponent drift | A checklist that says, before any GPU run, whether a CPU finding will transfer |

Side C is the cleanest test. The GPU and the CPU overlap at 1-10M params, so one ladder links them. Its result per knob is the scale where the answer flattens: "decay share stops moving above 2M params", or "best vocab keeps moving at every size we can reach". The flat part is where CPU research is safe for that knob. A knob that never flattens is marked "not CPU-safe".

**What this means for choosing CPU research.** A CPU study is worth running only if its knob has a faithful scale within CPU reach (side C), or its cause is in noise and curvature (side D). The output of the whole program is a table: knob | faithful scale | transfer score | verdict (CPU-safe, CPU-safe with a correction, not CPU-safe).

## The target (truth)

One Kaggle GPU (T4 or P100, free, 30 h per week), run by the session `kaggle-gpu-scale`. Fixed target cells per rule, chosen by the manager, about 20-125M params, seq 256-512, vocab 1024-32k, tokens per param 10-40, modern architecture and Muon as on CPU. The GPU runs only target cells. Boxes do not send it work; they send frozen predictions for its cells.

## Out-of-box ways to build a proxy (each box tries several)

| # | Proxy idea | How on CPU | What it tests |
|---|---|---|---|
| P1 | Size ladder | Same setup at 4-6 widths, fit an exponent, extrapolate | Rules with a smooth size trend |
| P2 | Ratio matching | Match the target's ratios, not its size: tokens per param, batch over critical batch, steps over warmup time, lr over best lr | Rules that collapse in ratios |
| P3 | Target shape, small width | Keep the target's depth, seq and vocab; shrink only width | Whether depth, seq or vocab change the answer |
| P4 | Embedding share matching | Tiny models are mostly embedding table. Match the target's share of params in the embedding by shrinking vocab with width | Whether "embedding-heavy" tiny models mislead |
| P5 | Loss-level matching | Pick data or steps so the CPU model reaches the same loss *relative to its own final loss*, or use harder/easier text | Rules that depend on where in training you are |
| P6 | Early slice of the real model | Run the GPU-size model on CPU for its first 1-3% of steps | Early rules: warmup, max stable lr, init. Not end-of-training rules |
| P7 | Noise matching | Match gradient noise (batch over critical batch) instead of batch size | Batch, lr and schedule rules |
| P8 | Simulator | Noisy quadratic model (`nqm.py`), zero training cost | Rules whose cause is noise and curvature |
| P9 | Invariance test | Change one irrelevant knob (vocab, data, seq) and see if the rule moves | A rule that does not move under 3+ such changes is a transfer candidate |
| P10 | Mixed ensemble | Weight each rung's prediction by its past GPU score | The best combined forecast |

## What CPU can and cannot do

**Rule (Vuk, 2026-11-29): every CPU run takes 10 seconds or less.** The lists below are what fits inside 10 s.

**Can.**
- Models of a few hundred thousand params (width 32-64, 2 layers, seq 64), a few hundred steps, in under 10 s.
- Hundreds to thousands of settings per rule: every knob at 4+ values, 2 runs at a time.
- Ratios big runs use: 20 tokens per param, decay share, warmup share, lr over best lr.
- The first few steps of a larger model (P6), as far as 10 s allows.
- Noise and curvature effects, through small batches and the simulator.

**Cannot.**
- Any run longer than 10 s: models of millions of params, thousands of steps, seq 256+ at real width. These are GPU cells, with frozen CPU predictions.
- Batches of millions of tokens, so the critical batch of a big model (only P7 by ratio).
- Long context (thousands of tokens) with a real width.
- Big vocab together with big width: the embedding dominates.
- 100k+ step runs, trillion-token data, data repeated at scale.
- Loss spikes and instabilities of huge runs, low precision (bf16/fp8), distributed effects, MoE load balancing with many experts, emergent abilities.

A rule whose cause is on the "cannot" list is marked "no CPU proxy" and not sent to the GPU.

## Score

For each rule, rung and GPU cell, one row in `small-to-big/proxy-scores.jsonl`: rule, rung settings, frozen prediction, GPU value, error, and the error of the plain baselines (a fixed common default, and the published law). Per rung, the transfer score is the mean error over GPU cells. Per proxy idea (P1-P10), the score is the mean over rungs.

The product is two tables:
1. Which proxy ideas predict the GPU (P1-P10, ranked by error).
2. Which kinds of rules transfer (schedule, lr, batch, width, vocab), and which do not.

## Rules for boxes

1. Keep your question. Each round, add one proxy axis from the table (start with P3, P4, P9; they are cheap).
2. For every GPU target cell of your rule, freeze a prediction from each rung in `prereg/gpu-<cell>.jsonl` before the GPU runs it.
3. Never ask the GPU for runs. If you think a new target cell is needed, write it in STATUS.md under "GPU cell wish"; the manager picks at most one per box per day.
4. **Every run under 10 seconds** (rule above). Size it before launching.
5. **Never sit idle while runs train.** Waits are at most 30 minutes. Between checks, think: fit proxies on your data and on other boxes' data (HF dataset `vukrosic/training-laws-research`), run the simulator, write predictions for the GPU cells, read the closest papers, and design the next proxy test. Log each in LOG.md.

## Status

| Rule | Box | GPU cells | Proxy ideas tried | Best rung so far |
|---|---|---|---|---|
| WSD decay share | cpu-1 | being set by kaggle-gpu-scale | P1 | — |
