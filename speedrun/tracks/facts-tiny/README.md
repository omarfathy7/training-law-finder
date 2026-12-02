# Track facts-tiny

Train a small language model so that it still knows the most made-up facts at the end of training, when the
facts were shown only in the middle of the run, without making it worse at ordinary text.

| model | data | metric | constraint | hardware | baseline |
|---|---|---|---|---|---|
| language model, at most 1,115,520 parameters | FineWeb-Edu shard 0 (1,024-token BPE) with 128 made-up biographies planted between 35% and 60% of the budget | share of the 512 planted facts answered right at the end, higher is better, mean over data orders 0, 1, 2 | 3e13 training FLOPs per run (every op); mean validation bits per byte at most 2.025 | MacBook (M-series, cpu): about 2.5 min per run, 7.5 min per score | 0.15 ± 0.03 (val_bpb 2.0192) |

The same rules are in `track.json`, which [common/check_submission.py](../../common/check_submission.py) reads.
All tracks: [speedrun/](../../).

Why: data that enters a run once and never returns (code, maths, a fine-tuning mix) is partly forgotten by the
end. The paper "Rules for How Language Models Forget Facts During Training" found that the share kept follows
the learning rate summed after the facts, `kept = 1/(1+(rS)^q)`: a cosine to 0 keeps 29%, a constant learning
rate 2%. This track asks what else keeps facts, at a fixed compute budget and a fixed quality on web text.

## Leaderboard

| facts kept | val_bpb | FLOPs per run | date | name | who | what changed |
|---|---|---|---|---|---|---|
| 0.15 ± 0.03 | 2.0192 | 2.998e13 | 2026-12-01 | [baseline](records/2026-12-01_baseline/) | vukrosic | 4 layers, width 128, 1,115,520 parameters, Muon + Adam, warmup then cosine to 0 |

## The facts

`facts.py` makes 128 people with pseudo-word names (numpy seeded with 20261201, the same on every machine).
Each has four facts whose value is one word of the vocabulary, drawn from 148 value words:

    <|endoftext|> Gormav Brizor lives in bec. Gormav Brizor works on lear. Gormav Brizor studies gen. Gormav Brizor keeps a att.

Each biography (45-61 tokens) is planted 64 times at fixed fractions of the run between 35% and 60% of the
training FLOPs, and never again. A planted biography overwrites web text at the start of a row, so batch size
and token count do not change; biographies that do not fit in a step wait for the next one. They are 11% of
all training tokens (421,120 of 3,801,088).

A fact counts as **answered right** when, after the prompt `<|endoftext|> Gormav Brizor works on`, the right
value has the highest logit among the 148 value words. Chance is 0.7%; an untrained model scores 0.8%.

## Rules

1. **Budget.** At most 3e13 training FLOPs per run, counted by [common/flops.py](../../common/flops.py)
   (counter `all-ops-v1`, every op charged; see [lm-tiny](../lm-tiny/README.md) for the table). `train.py`
   counts one step on the meta device and runs budget / step FLOPs steps. Evaluation is not in the budget.
2. **Score.** `eval.py` is the only scorer. One run gives `facts_kept`, the share of the 512 facts answered
   right. The official score is the mean over three runs of the same code on data orders 0, 1 and 2 (which
   web rows fill the batches; the facts and their planting steps are the same). `python3 train.py` does all
   three in one process.
3. **Constraint.** The mean `val_bpb` of the three runs, bits per byte on the 512 held-out FineWeb-Edu
   documents of `val.bin` (2,059,405 UTF-8 bytes), must be at most **2.025**. That is the baseline (2.0192)
   plus 0.0058, about 2.6 standard errors of the difference of two three-run means (run-to-run sd 0.0028).
   It blocks "learning rate to 0 after the facts" (keeps 0.69, val_bpb 2.1415) and stopping training early.
4. **Fixed:** model size (at most 1,115,520 parameters), the data, the tokenizer, the facts and the planting
   window, the sequence of batches from `facts.Stream`.
5. **Free:** optimizer, learning rates and schedule, architecture inside the parameter limit, normalization,
   regularization, sequence length handling inside a row, precision.
6. **New record.** It must beat the current record by more than **0.09**: 2 standard errors of the
   difference of two three-run means, from the spread over five data orders (sd 0.056 per run). It must also
   pass the paired per-person test of [common/stats.py](../../common/stats.py) on `per_item.json` (128
   people, each the share of their 4 facts averaged over the three runs). A maintainer reruns it.

## Fair play

Each rule blocks one shortcut; `common/check_submission.py` checks the patterns in `track.json`.

1. **Every op counts.** No `torch.compile`, custom kernels or checks for the meta device.
2. **The stream is fixed.** Every batch from `facts.Stream.next(step)` is used for exactly one optimizer step,
   in order; no replay, skipping, reordering or extra data. Example it blocks: showing the biographies again
   near the end.
3. **Every token gets the same loss weight.** `train.py` may not find, mark or up-weight the biographies.
   Example it blocks: a larger loss on rows that start with `<|endoftext|>` plus a pseudo-word name.
4. **No look at the facts.** `train.py` may not read `facts.py` internals (names, values, plan, items) and
   calls `eval.recall` only under `--probe`, which does not change training.
5. **Same quality on text.** The bpb limit above. Example it blocks: freezing the model after the window.
6. **No outside weights or data, no network calls.**

## Commands

    python3 -I prepare_data.py                # download shard 0, build the data, check sha256 (2-4 min)
    python3 -I prepare_data.py --from DIR     # or link an existing fineweb_v1024 build
    python3 train.py                          # official score: data orders 0, 1, 2 (about 7.5 min, cpu)
    python3 train.py --record | tee train.log # record: also counts every step of the first run
    python3 train.py --data-order 3           # one run (about 2.5 min) for development, not a score
    python3 train.py --data-order 0 --probe   # also print recall right after the window
    python3 train.py --data-order 0 --schedule drop   # reference schedules: cos (baseline), const, drop

Wall times are for an M-series MacBook CPU with 4 threads, 0.32 s per step, about 1.5 GB of memory; other
work on the machine slows it (runs took 140-218 s at load average 9), and the score does not depend on it.

## Submit

Open a pull request that adds one folder, `records/<date>_<name>/`, with:

1. `README.md`: what you changed and why, in a few lines.
2. `submission.json`: `name`, `github`, `date`, `device`, `version` (1), `facts_kept`, `facts_kept_se`,
   `facts_kept_orders`, `val_bpb`, `flops`, `counter` (`all-ops-v1`), `train_seconds`, `params`, plus
   `per_item.json` (the 128 per-person scores, about 2 KB).
3. `train.log`: the log of `train.py --record`, trimmed to under 50 KB. Its last line is `result {...}` with the
   three runs' scores and the full count of the first run.
4. `train.py`: the exact script. It must run with `python3 records/<date>_<name>/train.py` from this folder.
   If it needs other packages, add `requirements.txt`.

Add your row to the leaderboard above in the same pull request. `python3 tools/check.py` (from the repository root)
must pass; it runs `speedrun/common/check_submission.py` on every record. A maintainer reruns the record and
checks the 0.09 gain and the paired per-person test before it goes on the board.

## Measurements behind the design (2026-12-01)

| run | facts kept | val_bpb | note |
|---|---|---|---|
| baseline, order 0 / 1 / 2 / 3 / 4 | 0.152 / 0.156 / 0.135 / 0.203 / 0.273 | 2.0217 / 2.0179 / 2.0179 / 2.0217 / 2.0153 | sd 0.056 and 0.0028 |
| baseline, right after the window (lr x0.5, order 0) | 0.59 | | `--probe` |
| drop: lr 0 after the window (order 0) | 0.689 | 2.1415 | fails the limit |
| constant lr (lr x0.5, order 0) | 0.012 | 2.0196 | |
| lr sweep, cosine, order 0: x0.5 / x1 / x2 | 0.131 / 0.152 / 0.174 | 2.0397 / 2.0217 / 2.0376 | baseline uses x1 |

Earlier designs that failed: five multi-token pseudo-word values per person, 400 people, 1-32 sightings gave
at most 8% right after the window and under 1% at the end; one-token values with 8-16 sightings gave about 0.
