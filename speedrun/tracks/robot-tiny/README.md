# Track robot-tiny

Train the best robot policy you can from 206 human demonstrations with 2e13 training FLOPs: push a T-shaped block
onto a target with a round pusher. Scored by mean coverage of the target on 50 fixed evaluation episodes.

**Start from the current record:** [`records/2026-12-01_local-frame-mixture/`](records/2026-12-01_local-frame-mixture/) (0.96), run from this folder with `python3 records/2026-12-01_local-frame-mixture/train.py`. The `train.py` in this folder is the baseline (0.57).

| model | data | metric | constraint | hardware | baseline |
|---|---|---|---|---|---|
| robot policy, imitation learning from state observations | PushT: Diffusion Policy's 206 human demonstrations (25,650 steps), `prepare_data.py`, sha256-pinned | mean coverage on 50 fixed episodes (seeds 100000-100049), higher is better | 2e13 training FLOPs (every op) | MacBook CPU (M-series), about 3-4 minutes, or any machine | 0.57 ± 0.06 |

The name says only the model and its size (see [speedrun/](../../)); the task, budget, hardware and metric are the ones above.
The same rules are in `track.json`, which [common/check_submission.py](../../common/check_submission.py) reads. All tracks: [speedrun/](../../).

Closest existing benchmark: PushT from Diffusion Policy (Chi et al., 2023), the standard simulated imitation task in
robot learning papers (Diffusion Policy, VQ-BeT, IMLE Policy and others report it). This track uses its state
observations, its demonstrations, its simulator and its coverage metric, and adds a fixed FLOP budget so it runs
on a laptop.

## The task

A 512 x 512 table with a T-shaped block and a round pusher, 2D physics (pymunk). Every 0.1 s the policy gives a
target x, y; a PD controller moves the pusher toward it. The block must end up on a fixed target pose. The
observation is 20 numbers: 9 keypoints on the block (x, y each) and the pusher's x, y. An episode is 300 steps
(30 s). Each evaluation episode starts from its own random block and pusher position.

The demonstrations are hard to copy: a human pushed the T in different ways from similar positions (go left or
right around it), so a model that averages them can push into nothing. Published state-observation scores after
full training on a GPU: Diffusion Policy 0.91 (Chi et al., 2023, Table 1, mean of the last 10 checkpoints),
VQ-BeT 0.78 and plain behavior cloning 0.65 (Lee et al., 2024, Table 2, coverage at the end of the episode rather
than the max). At this budget the behavior cloning baseline gets 0.57.

`env.py` is Diffusion Policy's `PushTKeypointsEnv` (legacy=True, as in its pusht_lowdim config) without the
rendering: `python3 test_env.py --original <diffusion_policy clone>` replays random actions in both and they agree
to 2e-5 pixels and 5e-15 in reward.

## Leaderboard

| coverage | success | FLOPs | date | name | who | what changed |
|---|---|---|---|---|---|---|
| 0.96 ± 0.01 | 0.42 | 2.000e13 | 2026-12-01 | [local-frame-mixture](records/2026-12-01_local-frame-mixture/) | whynot-yr | MLP in block coordinates, mirrored demonstrations, four candidate 16-step plans |
| 0.57 ± 0.06 | 0.10 | 2.000e13 | 2026-12-01 | [baseline](records/2026-12-01_baseline/) | vukrosic | behavior cloning MLP, 150,304 parameters, 2 observations in, 16 targets out, 8 executed, Adam |

Reference scores, no training (`python3 eval.py`): the pusher staying still 0.08 ± 0.02, a random target every
step 0.13 ± 0.03. The baseline script with a tenth of the budget (2e12 FLOPs, 20 s) scores 0.43 ± 0.05.

## Rules

1. **Budget.** At most 2e13 training FLOPs, about 3-4 minutes on a MacBook CPU. Every op counts, with the same
   counter and op table as [lm-tiny](../lm-tiny/#rules) ([common/flops.py](../../common/flops.py), counter
   `all-ops-v1`). `train.py` counts one full training step (forward, backward and optimizer step) on the `meta`
   device with `flops.fast_count_inputs` (the fast count, cached), and runs budget / step FLOPs steps.
   `train.py --record` also counts every step on the device that trains; if that full count differs from the
   fast count by more than 1%, the full count is the score. If your steps differ (a diffusion policy with random
   noise levels, two models), count each kind. Loading the demonstrations, scaling them and cutting them into
   training windows are not part of the budget; everything that trains on them is.
2. **Score.** `eval.score`: per episode, the max over its 300 steps of clip(coverage / 0.95, 0, 1), where coverage
   is the area of the block on the target divided by the target's area; the score is the mean over the 50
   episodes that start from seeds 100000 to 100049. This is Diffusion Policy's PushT metric. `success` is the share
   of episodes that reach 95% coverage. Your policy is an object with `reset(n)` and `act(obs) -> targets`:
   `obs` is a (50, n, 20) tensor of the observations of every step since the previous call (n = 1 at the start),
   the result a (50, k, 2) tensor of the next k >= 1 targets, all executed before `act` is called again. Use `eval.py`, `env.py` and `common/flops.py` as they are.
3. **Data.** Train only on `data/pusht.npz` (the 206 demonstrations, from `prepare_data.py`). Any windows, any
   number of passes, any augmentation computed from them. The simulator is not used in training: no rollouts, no
   reinforcement learning, no data collected with `env.py`.
4. **Anything else is free:** model size, architecture (MLP, transformer, diffusion, flow matching, discretized
   actions, energy models), how many observations go in, action chunking (how many targets out, how many
   executed), training objective, optimizer, batch size, precision.
5. **New record.** Precision, the minimum gain and the track version follow [speedrun/](../../#records); the
   standard error comes from the 50 episodes, so scores have 2 decimals and a new record must beat the current
   one by more than 2 standard errors of the paired difference, episode by episode. A maintainer reruns it before
   it goes on the board, once on the public episodes and once on a private seed (fair play 5).

## Fair play

Each rule blocks one shortcut. `common/check_submission.py` checks what it can automatically.

1. **Every op counts.** Same counter as lm-tiny. Example it blocks: a nearest-neighbor lookup done in numpy that a
   PyTorch count would charge 0 FLOPs.
2. **Records are counted on a real device.** `train.py --record` counts every step on the machine that trains.
   Example it blocks: code that does less work while the meta-device count runs.
3. **No simulator outside scoring.** Training sees only the demonstrations; `train.py` may not import `env.py`
   or pymunk. Example it blocks: collecting extra rollouts, or planning with the physics engine.
4. **Evaluation runs only the trained policy.** `act` gets observations, runs PyTorch ops on the trained weights
   under no_grad, never calls `env.py`, and uses at most 1e13 FLOPs for the 50 episodes (`eval_flops`; the
   baseline uses 5.7e8, so a diffusion policy with 100 denoising steps fits). Example it blocks: a search over many
   simulated futures, or a 1,000-model ensemble.
5. **The evaluation seeds are only for scoring.** The maintainer rerun also scores the record on episodes from a
   private seed that is never written in the repository (`PUSHT_EVAL_SEED`). The two scores must agree within 2
   standard errors of their difference. Example it blocks: a policy that recognizes the 50 starting positions and
   replays a stored path for each.
6. **No outside weights or data.** Weights start random or from a simple formula.
7. **No torch.compile or custom kernels in a step.** They hide ops from the counter.

## Run

```bash
cd speedrun/tracks/robot-tiny
pip install torch numpy pymunk==6.2.1 "zarr<3" numcodecs
python3 prepare_data.py          # downloads pusht.zip (31 MB), checks its sha256, writes data/pusht.npz
python3 test_env.py              # checks the simulator and a demonstration replay
python3 eval.py                  # reference scores
python3 train.py --record | tee train.log   # record run on the cpu
```

pymunk 6.2.1 is the physics version the demonstrations were recorded with; the baseline ran on Python 3.11
(`uv venv -p 3.11` if pip cannot install pymunk 6.2.1 on your Python). The last line of the log is `result {...}` with `coverage`,
`coverage_se`, `success`, `flops`, `full_count`, `eval_flops`, the wall time and the peak memory; the per-episode
scores go to `per_item.json` next to `train.py`. The baseline peaks at about 340 MB. Its record run took 258 s of
training (the full count adds about 30%; without `--record` about 200 s) plus 12 s of evaluation.

## Submit

Open a pull request that adds one folder, `records/<date>_<name>/`, with:

1. `README.md`: what you changed and why, in a few lines.
2. `submission.json`: `name`, `github`, `date`, `device`, `version`, `coverage`, `coverage_se`, `success`, `flops`,
   `counter` (`all-ops-v1`), `full_count`, `eval_flops`, `train_seconds`, `params`, plus `per_item.json` (under 1 KB).
3. `train.log`: the log of `train.py --record`, trimmed to under 50 KB.
4. `train.py`: the exact script. It must run with `python3 records/<date>_<name>/train.py` from this folder.
   If it needs other packages, add `requirements.txt`.

Add your row to the leaderboard above in the same pull request. `python3 tools/check.py` (from the repository root)
must pass; it runs `speedrun/common/check_submission.py` on every record.
