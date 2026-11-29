# Blog posts

One post per finished study, newest first. Each post states one rule of training, the runs that test it and how well it predicts runs it never saw. How a post is written and when a study counts as finished: [agents/focused-persistence.md](../agents/focused-persistence.md).

A post may live in this folder (`blog/<yyyy-mm-dd>-<slug>/README.md`) or somewhere else; either way it gets a line here. The runs for every post are on Hugging Face at [vukrosic/training-laws-research](https://huggingface.co/datasets/vukrosic/training-laws-research) under `studies/<slug>/`.

| Date | Post | Rule in one sentence | Data |
|---|---|---|---|
| 2026-11-29 | [Cool down over 40-60% of training, not 20%](2026-11-29-wsd-decay/README.md) | With a tuned peak lr (Muon), the best WSD decay share is 0.4-0.6 at widths 32-512 and 150-16,000 steps; 20% costs 0.01-0.04 nats, more at larger width | [studies/wsd-decay](https://huggingface.co/datasets/vukrosic/training-laws-research/tree/main/studies/wsd-decay) |
