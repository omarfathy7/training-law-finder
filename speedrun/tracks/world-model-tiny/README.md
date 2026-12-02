# Track world-model-tiny

Train the best world model you can with 1e14 training FLOPs: from 4 frames and the actions, predict the next 12
frames of a small 2D world. Scored by rollout error on 512 fixed validation rollouts, on a 0-100 scale.

| model | data | metric | constraint | hardware | baseline |
|---|---|---|---|---|---|
| action-conditioned frame predictor | `env.py`: bouncing balls and a square moved by actions, 32 x 32 RGB, generated locally | 12-frame rollout score: 100 * MSE / MSE of repeating the last frame, lower is better | 1e14 training FLOPs (every op) | MacBook (M4, mps), or any machine | 20.0 ± 0.9 |

The name says only the model and its size (see [speedrun/](../../)); the environment, budget, hardware and metric are the ones above.
The same rules are in `track.json`, which [common/check_submission.py](../../common/check_submission.py) reads. All tracks: [speedrun/](../../).

Closest existing benchmark: Moving MNIST next-frame prediction (Srivastava et al., 2015); this track adds actions,
collisions and a fixed FLOP budget, and it runs on a laptop.

## The world

Each rollout is 16 frames of 3 x 32 x 32 pixels. One to three balls of random size and speed bounce off the
walls, off each other and off an orange 5 x 5 square. 15 actions (stay, up, down, left, right) move the square
1.5 pixels per step; they come from a random policy that changes its action with probability 0.3 per step.
The world is deterministic, so a perfect model scores close to 0. Two things make it hard: the model must
work out each ball's speed from 4 small frames, and its errors grow as it rolls forward on its own predictions.

`env.generate(n, seed)` makes `n` rollouts in plain numpy. The same seed gives the same bytes on every machine
(`env.py` says why). Nothing is downloaded and nothing is stored.

## Leaderboard

| score | val MSE | FLOPs | date | name | who | what changed |
|---|---|---|---|---|---|---|
| 20.0 ± 0.9 | 0.00711 | 9.996e13 | 2026-11-27 | [baseline](records/2026-11-27_baseline/) | vukrosic | conv U-Net, 351k parameters, one-step teacher forcing, Adam |

Reference scores, no training (`python3 eval.py`): repeating the last frame 100.0 (MSE 0.03549), an empty frame
70.1 (MSE 0.02487), a perfect model 0.0.

## Rules

1. **Budget.** At most 1e14 training FLOPs, about 2 minutes on a MacBook (M4, mps). Every op counts, with the
   same counter and op table as [lm-tiny](../lm-tiny/#rules) ([common/flops.py](../../common/flops.py), counter
   `all-ops-v1`). `train.py` counts one full training step (forward, backward and optimizer step) on the `meta`
   device with `flops.fast_count_inputs` (the fast count, cached), and runs budget / step FLOPs steps.
   `train.py --record` also counts every step on the device that trains; if that full count differs from the
   fast count by more than 1%, the full count is the score. If your steps differ, count each kind. Generating
   rollouts and cutting them into training examples are not part of the budget; everything that trains on them is
   (fair play 3). Evaluation has its own cap (fair play 5).
2. **Score.** `eval.score`: per rollout, 100 * MSE / MSE of repeating the last frame (0.03549), averaged over
   the 512 validation rollouts; MSE is over the 12 predicted frames, 3 channels and all pixels of
   (prediction - truth)^2, pixels in [0, 1]. Your model is a function
   `predict(context (B, 4, 3, 32, 32), actions (B, 15)) -> (B, 12, 3, 32, 32)`; it never gets a frame it must
   predict. It runs only the trained model, never calls `env.py`, and may use at most 1e13 FLOPs for the 512
   rollouts (fair play 4 and 5). Use `eval.py`, `env.py` and `common/flops.py` as they are.
3. **Data.** Train only on rollouts from `env.generate` with seeds other than `eval.VAL_SEED` (20261127). Any
   number of rollouts, any rollout length, any seeds. No network calls during training or evaluation.
4. **Anything else is free:** model size, architecture (conv, transformer, recurrent, diffusion, latent),
   training objective (multi-step, noise, curriculum), optimizer, batch size, precision.
5. **New record.** Precision, the minimum gain and the track version follow [speedrun/](../../#records); the
   standard error comes from the 512 rollouts, so scores have 1 decimal. A maintainer reruns it before it goes on the
   board, once on the public rollouts and once on a private seed (fair play 6).

## Fair play

Each rule blocks one shortcut. `common/check_submission.py` checks what it can automatically.

1. **Every op counts.** Same counter as lm-tiny. Example it blocks: mixing pixels with an FFT that a
   matrix-multiply count would charge 0 FLOPs.
2. **Records are counted on a real device.** `train.py --record` counts every step on the machine that trains.
   Example it blocks: code that does less work while the meta-device count runs.
3. **Training rollouts reach the model only through counted PyTorch steps.** Outside a step, code may only call
   `env.generate`, cut the rollouts into examples and move them to the device. Every call to the model during
   training, including a multi-step unroll, happens inside `train_step`. Inputs and targets come only from the
   frames and actions `env.generate` returns. Example it blocks: a numpy table of millions of rollouts, or
   training on the hidden ball speeds inside `env.py`.
4. **Evaluation runs only the trained model.** `predict` gets the 4 frames and the actions, runs PyTorch ops on
   the trained weights, never calls `env.py` and never updates the weights. Example it blocks: reading the ball
   positions from the frames and running `env.py`'s physics forward, or training on each rollout's 4 frames
   during evaluation.
5. **Evaluation uses at most 1e13 FLOPs for the 512 rollouts.** `eval.py` counts every op of `predict` with
   `common/flops.py` and puts `eval_flops` in the result. The baseline uses 4.81e11, so there is room for several
   passes per frame (diffusion steps, a few models averaged). Example it blocks: a 1,000-model ensemble or a
   search over many possible futures.
6. **The validation rollouts are only for scoring.** The maintainer rerun also scores the record on a private
   seed that is never written in the repository (`python3 eval.py --private-rerun records/<run> --seed <seed>`).
   The two scores must agree within 2 standard errors of their difference. Example it blocks: `predict`
   regenerating `env.generate(512, eval.VAL_SEED)` and returning the true frames.
7. **No outside weights or data.** Weights start random or from a simple formula.
8. **No torch.compile or custom kernels in a step.** They hide ops from the counter.

## Run

```bash
cd speedrun/tracks/world-model-tiny
pip install torch numpy
python3 test_env.py              # checks the world and the scorer
python3 eval.py                  # reference scores
python3 train.py --record | tee train.log   # record run: cuda, then mps, then cpu
```

The last line of the log is `result {...}` with `val_score`, `val_mse`, `flops`, `full_count`, `eval_flops`, the
device and the wall time;
the per-rollout scores go to `per_item.json` next to `train.py`.

## Submit

Open a pull request that adds one folder, `records/<date>_<name>/`, with:

1. `README.md`: what you changed and why, in a few lines.
2. `submission.json`: `name`, `github`, `date`, `version`, `val_score`, `val_score_se`, `val_mse`, `flops`,
   `counter` (`all-ops-v1`), `full_count`, `eval_flops`, `device`, `train_seconds`, `params`, plus `per_item.json` (about 3 KB).
3. `train.log`: the log of `train.py --record`, trimmed to under 50 KB.
4. `train.py`: the exact script. It must run with `python3 records/<date>_<name>/train.py` from this folder.
   If it needs other packages, add `requirements.txt`.

Add your row to the leaderboard above in the same pull request. `python3 tools/check.py` (from the repository root)
must pass; it runs `speedrun/common/check_submission.py` on every record.
