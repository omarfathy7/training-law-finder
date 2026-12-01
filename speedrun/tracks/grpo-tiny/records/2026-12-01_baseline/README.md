# Baseline: 0.44 ± 0.02 held-out accuracy (base model 0.21)

GRPO with LoRA adapters on SmolLM2-135M base, 29 steps, 7.689e13 of the 8e13 RL FLOPs.

- Each step: 16 training problems (all 5 levels mixed), 8 samples each at temperature 1, at most 6 new tokens,
  reward 1 for a right answer. Advantage = (reward - group mean) / group std. Groups where all 8 samples got the
  same reward are left out of the update (40% of groups were mixed on average, so the update ran on 40% of the
  samples). One on-policy update per step, no KL term, no clipping (the ratio is 1 on-policy).
- LoRA rank 16, alpha 32 on every linear layer of the 30 blocks (4,884,480 adapter weights); the 134,515,008 base
  weights stay frozen in fp32. Adam, lr 3e-4 constant, gradient norm clipped at 1.0.
- RL FLOPs: 2N per sampled token (prompt and completion) plus 4N per token in the update, N = 134,515,008.

| level | problem | base model | after 29 steps |
|---|---|---|---|
| 1 | 2-digit + 1-digit | 0.425 | 0.835 |
| 2 | 2-digit - 1-digit | 0.215 | 0.410 |
| 3 | 2-digit * 1-digit | 0.165 | 0.260 |
| 4 | 2-digit + 2-digit | 0.160 | 0.605 |
| 5 | three 1-digit numbers, + and - | 0.070 | 0.085 |
| all | 1,000 held-out problems | 0.207 | 0.439 |

Gain 0.232, paired standard error 0.016 (274 problems became right, 42 became wrong). Training reward (mean of
the 128 samples) went from 0.09 at step 1 to 0.40 over the last 5 steps. FineWeb-Edu loss rose from 3.0821 to
3.0936 nats per token (dloss 0.011, cap 0.05).

Run from `speedrun/tracks/grpo-tiny/`: `nice -n 10 python3 records/2026-12-01_baseline/train.py --per_item per_item.json`.
CPU, 4 threads, MacBook Pro M4 16 GB: 309 s in all (267 s RL, 32.5 s final evaluation, the rest loading); another
training process shared the CPU for the last ~2 minutes. Peak resident memory 1.96e9 bytes. The base-model
evaluation came from the cache in `data/` (about 30 s more on a first run).
`per_item.json` holds the 0/1 score of each of the 1,000 held-out problems in `tasks.eval_set()` order.
