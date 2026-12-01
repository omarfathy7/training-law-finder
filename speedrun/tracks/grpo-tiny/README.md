# Track grpo-tiny

Raise a pretrained base model's accuracy on held-out arithmetic with reinforcement learning (GRPO), within a fixed
RL FLOP budget, without forgetting its pretraining text. The baseline takes about 5 minutes on an M-series MacBook CPU.

| model | tasks | metric | constraint | forgetting cap | hardware | baseline |
|---|---|---|---|---|---|---|
| SmolLM2-135M base (134.5M weights) | `tasks.py`: arithmetic, 5 levels, numpy, made locally | greedy accuracy on 1,000 held-out problems, higher is better | 8e13 RL FLOPs, counted per token | FineWeb-Edu loss may rise at most 0.05 nats | MacBook CPU (fp32, 4 threads, under 2 GB), about 5 min | 0.44 ± 0.02 (base model 0.21) |

The rules are also in `track.json`, which [common/check_submission.py](../../common/check_submission.py) reads.
All tracks: [speedrun/](../../). The multi-size version for one GPU (135M / 360M / 1.7B, Countdown, a formula
for gain and forgetting) is [post-training](../post-training/); this track is the 5-minute laptop one.

## What matches large-model RL post-training

- A pretrained base model with no chat tuning, prompted with a few solved examples (as in R1-Zero-style runs).
- Before RL it already solves some problems: 0.21 greedy and 0.09 of samples at temperature 1. RL raises that
  share, it does not teach from zero. 37-40% of 8-sample groups have both right and wrong answers, which GRPO needs.
- Levels of difficulty, as in RL math datasets: level 1 starts at 0.43, level 5 at 0.07, and they move differently.
- Verifiable 0/1 reward, group-normalized advantages, LoRA adapters, held-out evaluation, and a forgetting number
  on pretraining text.

What does not match: answers are at most 6 tokens, so there is no chain of thought, and the model has 134.5M weights.
What RL changes here is which answer the model puts first, not long reasoning.

## Leaderboard

| acc | dloss | RL FLOPs | date | name | who | what changed |
|---|---|---|---|---|---|---|
| 0.44 ± 0.02 | 0.011 | 7.69e13 | 2026-12-01 | [baseline](records/2026-12-01_baseline/) | vukrosic | GRPO, 16 problems x 8 samples, LoRA rank 16, lr 3e-4, 29 steps |

| level | problem | base model | baseline |
|---|---|---|---|
| 1 | 2-digit + 1-digit | 0.425 | 0.835 |
| 2 | 2-digit - 1-digit | 0.215 | 0.410 |
| 3 | 2-digit * 1-digit | 0.165 | 0.260 |
| 4 | 2-digit + 2-digit | 0.160 | 0.605 |
| 5 | three 1-digit numbers, + and - | 0.070 | 0.085 |

## Rules

1. **Budget.** At most 8e13 RL FLOPs. Count N = 134,515,008 FLOPs per token per pass: 2N per token for every
   forward pass (sampling, a reference model, a reward model), 4N per token for a forward + backward pass of an
   update. Prompt tokens count each time they are processed; padding does not count. Evaluation does not count.
   `train.py` counts this way; count any other model call too.
2. **Score.** `eval.py` as it is: greedy answers to the 1,000 fixed held-out problems (`tasks.eval_set()`,
   5 levels x 200), first line only, at most 6 new tokens. `acc` = share right.
3. **Forgetting cap.** `dloss` = loss on 32 x 256 tokens of FineWeb-Edu after training minus before. Above 0.05
   the run is not a record. Both numbers are in the result line.
4. **Model and data.** Start from SmolLM2-135M base loaded by `eval.load()`; no other weights. Train only on
   `tasks.make_set` problems or text you add and describe; never a held-out problem or the FineWeb-Edu evaluation text.
5. **Free:** algorithm (GRPO, PPO, filtering, curricula), group size, prompts per step, learning rate, KL weight,
   temperature, adapters or full weights, precision, prefix caching of the shared prompt.
6. **New record.** It must beat the current record by more than 2 standard errors of the paired difference over
   the 1,000 problems (`per_item.json`), as in "Records" of [speedrun/README.md](../../README.md). With the
   baseline's spread that is about +0.03.

## Data and run

```bash
cd speedrun/tracks/grpo-tiny
pip install torch transformers numpy huggingface_hub
python3 prepare_data.py          # FineWeb-Edu text (sha256-checked) + SmolLM2-135M, about 270 MB
python3 test_tasks.py            # generator and reward checks, no model
python3 train.py --dry           # setup check, a few seconds
nice -n 10 python3 train.py --per_item per_item.json | tee train.log
```

About 5 min on an M-series MacBook CPU with 4 threads: about 30 steps of 8-10 s and a 30-40 s final evaluation.
The first run also evaluates the base model (about 30 s) and caches it in `data/`. The last log line is
`result {...}` with acc, acc0, dacc and its paired standard error, dloss, rl_flops and accuracy per level.
`--eval_every 10` adds a curve (each evaluation adds 30-40 s); `--steps N` or `--budget X` give a shorter run.

## Design choices (measured 2026-12-01)

- **Device: CPU fp32.** On mps the allocator holds 1.06 GB (bf16) to 1.11 GB (fp32) after loading this model,
  and the run then fails under a 2 GB per-process cap. On CPU a step of 128 samples takes 7-10 s and peak memory is
  1.96e9 bytes, with generation in chunks of 16 sequences (one call on 128 adds 0.7 GB, mostly full-vocabulary
  logits at prefill) and backward passes of 8 sequences.
- **Budget: RL FLOPs, not wall time.** On the same Mac a step took 5.6 s or 14 s depending on what else ran, so
  a wall-clock budget would rank machines and background load, not methods. The FLOP count is the same on every
  machine, as in the other tracks. 8e13 was picked so the baseline ends in about 5 minutes on an M4 CPU.
- **Tasks: arithmetic only, no Countdown.** Base SmolLM2-135M on Countdown (post-training's tasks, 48 problems x
  8 samples per level): share of right samples 0.14, 0.02, 0.01, 0.00 for levels 1-4, so groups are almost never
  mixed above level 1; TinyZero also reports that Countdown RL fails at 0.5B. The 5 arithmetic levels each have
  720 or more distinct problems, so 200 per level can be held out, and the base model solves 7-43% of them greedily.
  1-digit sums (81 problems) were dropped: too few for a held-out split.
- **Prompt.** Four solved examples (34 tokens). A 2-example prompt gave 0.06 on 2-digit sums against 0.23 for this one.
- **Sizes.** 1,000 held-out problems give a paired standard error of 0.016 on the gain; an evaluation takes
  30-40 s. 16 problems x 8 samples per step: at a sample accuracy of 0.1-0.4, 31-69% of groups are mixed.
  Groups with one reward for all 8 samples are left out of the update and cost only their sampling; with this,
  the same budget ran 38 steps instead of 22.

## Ideas not tried

Prefix caching of the 34 shared prompt tokens (about 80% of every sequence), larger groups for the hard levels,
a curriculum over levels, a KL term or a lower learning rate against the forgetting number, temperature below 1.
