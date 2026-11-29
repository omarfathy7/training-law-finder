# With a tuned learning rate, cool down over 40-60% of training, not 20%

*2026-11-29. Small-scale study on a 4-core CPU. All runs, job files, frozen predictions and scripts: [studies/wsd-decay on Hugging Face](https://huggingface.co/datasets/vukrosic/training-laws-research/tree/main/studies/wsd-decay).*

## The question

WSD (warmup, stable, decay) trains at a flat learning rate, then decays it linearly to zero at the end.
How long should the decay be? A common choice is 20% of the steps. We asked three things. Does the best share
depend on run length, width, learning rate and batch? How much does a wrong share cost? And what should a big
run use?

## The answer in one sentence

**If the peak learning rate is tuned, the best decay share is 0.4-0.6 (0.6 in every wide or long run), and 20%
costs 0.01-0.04 nats, more at larger width; only a peak lr well below its best wants a shorter decay.**

## The rule

T is the number of steps, w the width and lr the peak learning rate (Muon on the block matrices; the testbed keeps Adam only on embeddings, norms and scalars). The model is a modern small transformer: RMSNorm, RoPE, QK-norm, SwiGLU.

```
f*      = f_sat / (1 + (lr_knee / lr)^1.16)                   best decay share
f_sat   = 0.77 * (w/64)^0.14 * (T/400)^-0.21                   plateau, reached at and above the best lr
lr_knee = 0.0061 * (w/64)^-0.50 * (T/400)^-0.81                lr where f* is half the plateau

extra loss of share f = k * u^2 * exp(0.36 u),   u = ln(f / f*)
k = 0.029 * (w/64)^0.26 * (T/400)^-0.15
```

In words, the best share rises with the peak lr until the lr reaches about its best value, then stays flat.
The knee moves with the best lr: both fall with width (about w^-0.5). The knee also falls fast with steps.
So in long runs any sensible lr sits on the plateau, and the share stops depending on the lr.

In scale-free terms, write rho = lr / lr_best. At rho = 1 the measured best share is 0.32, 0.36, 0.33 and 0.39
at widths 32, 64, 128 and 256 (400 steps). Below the best lr it falls about as rho^0.3-0.5.

Cost of a miss: at width 64 and 400 steps, half the best share costs about 0.011 nats and twice the best share
about 0.017. The cost grows with width and shrinks slowly with steps. Too long hurts a bit more than too short.

![best share](fig_fstar.png)

*Dots: the best share measured in each sweep (7-8 shares from 0.05 to 1.0, one run each). Lines: the round-3
fit (a power of the width-scaled lr), shown by run length. The flattening at high lr is what the knee rule adds.*

![cost](fig_cost.png)

*Every run, as loss above the best run of its sweep, against u = ln(f/f*). One curve fits all widths, lengths and lrs.*

## How it was checked

We trained about 1,000 tiny language models on FineWeb-Edu with a vocab of 1,024:

- widths 32 to 512, 2 layers (and 4 in one check);
- 150 to 16,000 steps, batch 4 to 128 sequences of 64 tokens;
- 4 to 150 tokens per non-embedding parameter (width 64 reaches 20 tokens per parameter at about 2,100 steps).

Each sweep holds every setting fixed and changes only the decay share. "Regret" is the loss lost by using the
share a rule picks instead of the best share in that sweep, in nats of final validation loss.

**Score 1, held out.** We left out one value of steps, lr or width, fit on the rest and predicted the left-out
sweeps (80 sweeps, 560 runs; `score1_final.txt`):

| rule | held-out steps | held-out lr | held-out width |
|---|---|---|---|
| knee rule (this post, 11 constants) | 0.0027 | 0.0021 | 0.0020 |
| Tissue et al. 2024 loss law, its best share | 0.0117 | 0.0074 | 0.0123 |
| Wang et al. 2025, f* = c T^-0.946 | 0.0219 | 0.0190 | 0.0165 |
| always 20% | 0.0124 | 0.0124 | 0.0124 |
| always 40% | 0.0108 | 0.0108 | 0.0108 |

Those 80 sweeps include many deliberately mistuned lrs. On the 14 sweeps whose lr is within a factor √2 of the
best lr (`tuned.txt`), fixed 0.45 loses 0.0012 on average, 0.3 loses 0.0037, 0.2 loses 0.014 (worst 0.035) and
0.1 loses 0.041.

**Score 2, predicted before the runs existed.** Predictions were frozen with a sha256 time stamp (`FREEZE.md`).
Rounds 2-6 used earlier forms of the rule:

| round | what was new | runs | ours | Tissue | Wang | 20% | 40% |
|---|---|---|---|---|---|---|---|
| 2 | widths 48, 96, 256; lr outside the fit range | 91 | 0.0018 | 0.0152 | 0.0222 | 0.0163 | 0.0160 |
| 3 | 4-16x longer runs | 63 | 0.0016 | 0.0015 | 0.0308 | 0.0061 | 0.0009 |
| 5 | width 512; 16,000 steps (10x) | 28 | 0.0001 | 0.0683 | 0.0141 | 0.0321 | 0.0052 |
| 6 | 4 layers; width 128 at 1,600 steps | 28 | 0.0021 | 0.0080 | 0.0250 | 0.0160 | 0.0005 |
| 10 | largest CPU sizes, fit on widths ≤128 only (`prereg/wsd-decay-r10.jsonl`) | 35 | 0.0020 | 0.0414 | 0.0267 | 0.0242 | 0.0012 |
| 12 | long and wide: w128 x 6,400, w256 x 3,200, w512 x 800 (`prereg/wsd-decay-r12.jsonl`) | 18 | 0.0008 | 0.0133 | 0.0534 | 0.0259 | 0.0028 |
| 13 | longest: w256 x 6,400, w512 x 1,600 (`prereg/wsd-decay-r13.jsonl`) | 10 | 0.0002 | 0.0172 | 0.0246 | 0.0246 | 0.0033 |
| 14 | lr 2-4x the best: w128 x 6,400, w256 x 1,600, w512 x 800 (`prereg/wsd-decay-r14.jsonl`) | 18 | 0.0000 | 0.0069 | 0.0596 | 0.0278 | 0.0030 |
| 15 | new widths: w96 x 12,800, w192 x 6,400, w384 x 1,600 (`prereg/wsd-decay-r15.jsonl`) | 15 | 0.0003 | 0.0160 | 0.0185 | 0.0185 | 0.0015 |

In round 10, the frozen rule picked the measured best share (or its neighbour) in 4 of 5 sweeps at width 256 x 1,600
steps and width 512. A plain 40% did a bit better (0.0012 vs 0.0020): at a tuned lr every large sweep sits on the
plateau, where a constant is the answer. The rule's one miss was above the best lr at width 512 (it said 0.68; the best
was 0.45), so the plateau does not keep rising with width. Round 12 then ran three long, wide sweeps at a tuned lr.
All three wanted 0.6, the frozen rule lost only 0.0008, and fixed 40% lost 0.0028. Round 13 (width 256 x 6,400 steps, width 512 x
1,600) wanted 0.6 again; the rule lost 0.0002. Round 14 set the lr 2-4x above its best at three large
sizes. The best share stayed at 0.45-0.8, and the frozen rule picked it exactly in all three. Round 15 tried three
new widths (96, 192, 384) up to 12,800 steps: all wanted 0.6.

Round 3 caught a wrong term: the older rule said the lr effect flips sign in long runs. It does not; it fades.
Round 6 caught a second one: width keeps its effect in long runs. Both led to the knee rule.

**Existing runs.** The repo's older runs hold three full sweeps at 320 steps. They come from a different
trainer, with batch 32, 2-4 layers and decay to 10%. The best share is 0.4 in all three, and a fixed 20% loses
0.003-0.070 there.

## Why: what the decay removes

With a fixed-size update (Muon) or noisy gradients, a flat lr leaves the weights bouncing around the valley floor,
and the bounce grows with the lr. The decay removes that bounce, so a higher lr needs a longer decay. Two checks:

- **Simulator.** A noisy matrix-regression model with a Muon-like update (`nqm_wsd.py`, from the repo's `nqm.py`)
  shows the same knee: the best share climbs with the lr at every batch and noise level. But at its best lr the
  simulator wants a full linear decay (share 1.0), as convex theory says (Schaipp et al. 2025). Real language
  models stop at about 0.4. The noise model explains the knee, not the plateau level.
- **Batch.** At width 32, batches above the critical batch (about 32 sequences here, measured at a fixed token
  budget) lower the plateau from about 0.45 to 0.25. At width 64 the plateau stays at 0.36-0.50 from batch 4 to
  128. So batch is not a reliable term, and the rule has none.

## Against published results

- **Hägele et al. 2024** (arXiv:2405.18392): a constant lr plus about 20% cool-down matches cosine. Here, best lr
  against best lr (cosine checked up to lr 0.02), WSD at 20% beats cosine by 0.01-0.06 at 400 steps, shrinking
  to 0.016 at 6,400 steps (`hagele.txt`). At our largest long run (width 256, 1,600 steps) WSD 20% and cosine tie (0.003 apart), and
  WSD at 0.6 beats both by 0.025. So we agree that 20% is at least as good as cosine, and the gap is heading toward their
  long-run match. We disagree that 20% is the right length: with a tuned lr, 0.45 beats it by about 0.014 nats at small width, and 0.6 beats it by 0.02-0.04 at widths 256-512.
  Hägele et al. also saw longer cool-downs help, so the direction agrees.
- **Tissue et al. 2024** (arXiv:2408.11029): loss from the lr area minus an annealing area. Fit on our runs, it
  picks a good share in long runs (round 3 tie). It fails in short or wide runs (regret 0.07 at width 512) and
  gets the shape of the cost curve wrong (curve error 0.10 vs 0.012).
- **Wang et al. 2025** (arXiv:2512.13705): f* = c T^-0.95 and f* growing with peak lr. We agree on the lr. We
  find no 1/T fall: from 200 to 16,000 steps the best share stays within 0.2-0.6.

## The big-model prediction, and where it may break

**For a big run with a tuned peak lr and a batch near or below the critical batch, decay over about half of the
steps (0.4-0.6 is safe); 20% will cost on the order of 0.02-0.05 nats, and the cost of a short decay grows with
width.**

**GPU check (Kaggle T4, 2026-11-29).** Before any GPU run we froze the rule's picks. On 8-layer models with
0.43M and 1.6M non-embedding parameters (8,000 steps, two lrs each), the best share on the grid 0.1-0.8 was
0.4 in all 4 sweeps. The fitted knee formula picked 0.4 every time (regret 0). A fixed 0.6 lost 0.0017 nats on
average, and a fixed 0.2 lost 0.0039. At 8 layers the best share sits nearer 0.4 than 0.6. A 25M-parameter
sweep is queued. Details: [small-to-big/GPU-RESULTS.md](../../small-to-big/GPU-RESULTS.md).

It may break:

- **Optimizer.** Every run uses Muon on the block matrices. The rule is a claim about Muon training only.
- **Very long runs.** At widths 32-64 the plateau drifts down a little with steps (0.3-0.37 at 6,400-16,000
  steps). At widths 128-512 it does not: 6,400 steps at widths 128 and 256 still want 0.6. We have
  not gone past 16,000 steps or width 512.
- **Batch above the critical batch.** At width 32 this cut the best share to 0.25.
- **Untested settings.** Weight decay (all runs use none), decay shapes other than linear (for example 1-sqrt),
  and decay to a nonzero floor.

## Reproduce

```
cd training-law-finder && python3 -I testbed/prepare_data.py --vocab 1024
hf download vukrosic/training-laws-research --repo-type dataset --include 'studies/wsd-decay/*' --local-dir /tmp/tlr
mv /tmp/tlr/studies/wsd-decay work/wsd-decay       # scripts expect this path
cd work/wsd-decay && ./run.sh r1_w32                            # one sweep file (jobs_r1_w32.jsonl)
python compare.py 'runs/r[1-7]_*.jsonl' all                    # score 1 table
python score2.py pred_r2_break.jsonl runs/r2_break.jsonl       # score 2, round 2
python scalefree.py 'runs/r[1-7]_*.jsonl'                      # best lr and share at rho = 1 per width
```

Every run is one JSON line in `runs/*.jsonl` with all its settings and its final loss. Job files are
`jobs_*.jsonl`; frozen predictions are in `prereg/` and `FREEZE.md`.
