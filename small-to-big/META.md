# Meta question: how to do quick CPU research that transfers to GPUs and bigger models

Main task of the manager and all 13 boxes from 2026-11-29 11:50 SGT (Vuk: "focus on finding out how to do quick research on many CPUs that transfer to GPUs and bigger models"). Each box's own knob is now one data point for this question.

## The question in one line

Which features, measured on CPU alone in minutes, tell us in advance whether a CPU finding will hold on a GPU model 10-100x bigger and agree with published big-model laws?

If we find them, every future CPU study can be judged in its first hour: keep it (it will transfer) or drop it (it will not).

## Three truth sources, fastest first

| Truth | Scale | Speed | Used for |
|---|---|---|---|
| T-pub. Published big-model laws ([ANSWER-KEY.md](ANSWER-KEY.md)) | 100M-100B params | free, now | Does the 10-second setup recover a known law's direction and exponent? |
| T-cpu. The box's own shrink ladder | 30K-1M params | minutes | Does the answer stop moving as size grows (flat = safe), or drift? |
| T-gpu. Kaggle cells (`kaggle-gpu-scale`) | 2-26M params | one kernel every 20-30 min | The final score of each frozen forecast |

## Candidate transfer features (the hypotheses)

Each is measured on CPU only, and each box records all of them for its knob in `transfer-card.json`.

| # | Feature | Hypothesis |
|---|---|---|
| F1 | Ladder drift: slope of the answer vs log(params) over 5+ CPU sizes, in scale-free units | Near-zero slope means it transfers; a steady slope transfers if extrapolated |
| F2 | Flattening: the answer stops moving above some size inside CPU reach | A knob that flattens inside CPU reach is CPU-safe above that size |
| F3 | Scale-free form: the rule is written in ratios (tokens per param, lr / best lr, share of steps) | Ratio rules transfer better than rules in raw steps or raw widths |
| F4 | Recovers a published law: the same 10-second setup reproduces a known big-model law for this knob | A setup that recovers a known law can be trusted on a new one |
| F5 | Cause in noise and curvature: the simulator (`nqm.py`) shows the same effect | Noise and curvature causes exist at every size, so they transfer |
| F6 | Invariance: the answer does not move under 3 unrelated changes (vocab, data seed of text order, seq) | Invariant answers transfer |
| F7 | Embedding share: the answer does not change when the embedding share is matched to the target (P4) | Tiny models that are mostly embedding table mislead |
| F8 | Distance to the "cannot" list ([PROXY-LADDER.md](PROXY-LADDER.md)) | Causes on the list (precision, huge batch, long context) do not transfer |

## The meta forecast (the key step)

Before any GPU result for its cells exists, each box freezes one forecast in `transfer-card.json`: `will_transfer` (true/false), `p` (its probability), and the predicted GPU value. The GPU then scores both the value and the forecast. With 13 knobs and several cells each, we can test which features (F1-F8) separate transferring findings from failing ones. The product is a checklist for choosing CPU research.

## Rule

Every CPU run takes under 10 seconds (Vuk, 2026-11-29). The ladder uses sizes that fit in 10 s; anything bigger is a GPU cell.

## Files

- `work/<topic>/ladder.jsonl` on each box: one row per (size, setting) answer.
- `work/<topic>/transfer-card.json` on each box: features F1-F8, the published-law check, the frozen forecast with sha256 and time.
- `small-to-big/TRANSFER-TABLE.md`: built by the manager from all cards, proxy scores and GPU rows (`work/boxes/_manager/transfer_table.py`).

## Prior work to know

- Wortsman et al. 2023, "Small-scale proxies for large-scale Transformer training instabilities" (arXiv:2309.14322): reproduced big-model lr instabilities at small scale and showed which fixes (QK-norm, z-loss) transfer. The closest paper to this question; we extend it from instabilities to every hyperparameter rule and add frozen forecasts.
- μP (Yang et al. 2022) and depth-μP (Yang et al. 2023; Bordelon et al. 2023): parametrizations that make the best lr transfer across width and depth by construction.
