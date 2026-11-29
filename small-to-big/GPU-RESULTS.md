# GPU check of the CPU findings (Kaggle T4, 2026-11-29)

Each CPU box froze predictions (sha256 + time) for fixed GPU cells before they ran. The GPU runs then scored them.
Models: 8 layers, seq 256, vocab 1,024, Muon, FineWeb-Edu, 0.4M-25M non-embedding params. 15 kernels, 484 runs.
Runner: [tools/kaggle/](../tools/kaggle/README.md). All rows, frozen predictions and logs: Hugging Face
[vukrosic/training-laws-research](https://huggingface.co/datasets/vukrosic/training-laws-research/tree/main/studies/wsd-decay-gpu), folder `studies/wsd-decay-gpu/`.

Error = |ln(predicted) - ln(GPU answer)|, averaged over cells. "No change" = reuse the CPU answer measured at the same width.

## Verdicts

| knob (box) | GPU cells | CPU rule error | no-change error | verdict |
|---|---|---|---|---|
| WSD decay share (cpu-1) | d64, d128 (4 sweeps) | regret 0.000 nats (fitted knee rule picks 0.4) | fixed 20%: 0.004, CPU headline 0.6: 0.002 | transfers with a correction: use the knee formula, not the 0.6 plateau |
| best lr (cpu-12) | d128-d512, QK-norm on/off (6) | 0.49 | 0.76 | transfers with the steps + depth corrections |
| max stable lr (cpu-12) | same, read in fp32 (5) | 0.71 | 0.70 | does not transfer |
| critical batch (cpu-6) | d128-d512, batch 64/256 (5) | 0.47 (cpu-6's const-form rung); 0.27 when B_c is counted in sequences | 0.52 | does not transfer as found; counting B_c in sequences (388) works |
| best lr at 4 epochs (cpu-8) | ladder d128-d512 | ratio 0.43 / 0.42 on GPU vs 0.37-0.47 on CPU | - | CPU-safe |
| best lr at 8-16 epochs (cpu-8) | d128-d512 (5) | 0.42 (R_c(D/N) knee rung) | 1.99 | transfers with the knee rule; forecast right 5/5 |

## Answer vs size (shrink ladder)

Same protocol as each box's CPU ladder, widths extended on the GPU.

| quantity | CPU ladder | GPU ladder | faithful scale |
|---|---|---|---|
| cpu-1 best decay share | 0.4-0.6 | 0.4 at 0.43M and 1.6M (8 layers) | from 0.43M at 8 layers |
| cpu-12 C_edge = edge x width x sqrt(steps) | constant | 274 / 314 / 1106 at d128 / d256 / d512 | none: grows with width |
| cpu-6 critical batch B_c (tokens) | 3.1k-10.6k, falling with width (widths 16-256) | 35k (d384), 33k (d512); at d768 batch 256 needs no extra tokens | none: rises 3-10x past width 256 |
| cpu-8 lr ratio at 4 epochs | 0.37-0.47 (238k-418k params) | 0.65 / 0.43 / 0.42 at 0.66M / 2.1M / 7.4M | about 240k params |
| cpu-8 lr ratio at 8 epochs | flat at 0.2 (92k-323k) | 0.15 / 0.069 / 0.043 | none: keeps falling |

## What this says about the method

- The overlap cells (CPU config rerun on the GPU) matched within 1-5%, so every miss above comes from model size, not from the GPU.
- A CPU answer that looks flat over a 3x range of sizes is not proof of a plateau: cpu-6's B_c and cpu-8's 8-epoch ratio both moved again 4-16x higher.
- Rules written as a ratio with a size-dependent knee (cpu-1, cpu-8) transferred; constants fitted at fixed depth (cpu-12 edge) did not.

## Open

- cpu-1 at d512 (25M) and cpu-8 at d512 with 16 epochs: pushed, waiting in the Kaggle queue.
- At d256 and d512 the 8-epoch best lr sits at the lowest lr tried, so those ratios are upper bounds.
- cpu-13, cpu-9, cpu-11 and cpu-2 have no GPU cells yet (boxes stopped before freezing predictions).
