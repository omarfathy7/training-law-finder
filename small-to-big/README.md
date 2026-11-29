# Small to big: useful LLM science from CPU runs

**Question.** How can runs on a few CPUs (models under about 1M parameters, a few million tokens) produce findings that hold for big LLMs (100M to 100B+ parameters)?

Started 2026-11-28 by Vuk. This folder is documentation only: the methods we try, the big-model numbers we check against, and the score of each method. The runs happen on the rented CPU boxes (see `work/boxes/`), never on the Mac.

## Result after the first round (2026-11-29)

13 CPU boxes (4 cores, no GPU) each studied one training knob for three days, every run under about 10 seconds (models of 30K-1M parameters), about 120,000 runs in total. Each box froze a forecast for small GPU models (2-26M parameters, Kaggle) before those GPU runs existed; the GPU runs then scored it.

| Knob | GPU skill | Verdict |
|---|---|---|
| data repetition (best lr vs epochs) | 0.79 (2 cells) | transfers |
| WSD decay share | 0.45, 4 of 4 forecasts right | transfers with a correction |
| critical batch size | -0.07 | does not transfer |
| max stable lr | -0.08 | does not transfer |
| 9 other knobs | no GPU cell yet | CPU only |

Later GPU runs (15 kernels, d512 ladders) refine these verdicts: see [GPU-RESULTS.md](GPU-RESULTS.md).

Skill = 1 - (GPU error of the CPU forecast) / (GPU error of the default setting): 1 is perfect, 0 is no better than the default.

What we learned about the method:
- **None of the 8 CPU-only signs we expected to predict transfer does.** Ladder slope, flattening, ratio form, published-law check and the rest give leave-one-knob-out R² of at most 0, alone and together. So far there is no way to tell from CPU runs alone whether a finding will hold on a GPU.
- **Freezing the forecast first helps.** Forecasts frozen before the bigger run beat fits made after it by +0.34 skill in 9 of 11 knobs.
- **The bigger-model check is thin.** Only 4 knobs have a GPU cell, all at 2-26M parameters, so nothing here speaks yet for 100M+ models.

Full table with every feature: [TRANSFER-TABLE.md](TRANSFER-TABLE.md). All runs, ladders, frozen cards and per-knob write-ups are on Hugging Face: [vukrosic/training-laws-research](https://huggingface.co/datasets/vukrosic/training-laws-research/tree/main/studies), folder `studies/small-to-big/` and one `studies/<knob>-cpu-N/` folder per box.

## The idea in one sentence

A CPU cannot train a big model, but it can measure how a rule changes across many small sizes, explain why it changes, and then check that rule against numbers big labs already published.

## How we know a method works

A method is trusted only after it passes a **calibration test**: we use it on a question whose big-model answer is already known (for example Chinchilla's "about 20 tokens per parameter"), with CPU runs only, and see if it recovers that answer. A method that recovers known big-model laws from small runs earns the right to predict unknown ones.

Score of a method = how many known big-model laws it recovers (direction right, exponent within a stated margin), out of how many it was tried on.

## Files

- [GPU-RESULTS.md](GPU-RESULTS.md): GPU scores of every frozen CPU forecast, and answer vs size for each knob.
- [METHODS.md](METHODS.md): the methods, each with how it works, what it can and cannot reach, and its calibration test.
- [ANSWER-KEY.md](ANSWER-KEY.md): published big-model numbers and laws we check against. Values from training data are marked "verify" until checked against the paper.
- [TRIALS.md](TRIALS.md): every trial: method, box, question, result, verdict.
- [STRATEGY.md](STRATEGY.md): rules for which box runs which question, and the current plan.
- [PROXY-LADDER.md](PROXY-LADDER.md): the main goal from 2026-11-29: which CPU experiments predict a GPU experiment, and what CPU can and cannot do.
- [META.md](META.md): the meta question, the 8 candidate transfer features and the frozen-forecast protocol.
- [TRANSFER-TABLE.md](TRANSFER-TABLE.md): one row per knob with its features, frozen forecast and GPU score (built from the boxes' frozen cards).
- [gpu-cells.md](gpu-cells.md): the GPU cells each forecast was scored on.

## What a CPU cannot reach

We skip effects that only appear at big scale: emergent abilities, loss spikes and instabilities of huge runs, routing with hundreds of experts, long-context behaviour beyond a few thousand tokens, hardware-level throughput. A finding that depends on any of these is out of scope.

## End product

A short guide, "How to do LLM science that scales on a CPU", with the methods that passed calibration, their scores, and one worked example (cpu-3's learning-rate rule). It goes in `blog/` when at least two methods have passed.
