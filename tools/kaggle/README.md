# Research on free Kaggle GPUs (T4 x2)

Runner used for the small-to-big GPU checks ([small-to-big/GPU-RESULTS.md](../../small-to-big/GPU-RESULTS.md)).
Free quota: 30 GPU hours a week, 2 sessions at once (a QUEUED kernel counts as one), 2 T4 per session.

## Files

| file | what it does |
|---|---|
| `tok_shard.py` | tokenizes one more FineWeb-Edu parquet shard (vocab-1024 tokenizer, uint16) to add to the train split; the base split comes from `testbed/prepare_data.py` |
| `wsd_branch.py` | one training run (cosine, WSD, or a branched WSD sweep) on `testbed/model.py` + `testbed/muon.py`, one JSON row per run |
| `make_kernel.py` | packs `wsd_branch.py`, the testbed and a job list into one script kernel (internet off) |
| `poll.sh` | checks up to 2 kernels every 60 s for 8 minutes, stops when one ends |

## Steps

1. Data: `testbed/prepare_data.py` (plus `python tok_shard.py <shard.parquet> <tokenizer.json> <out.bin>` for more train data), then `kaggle datasets create -p <dir>` once. A new dataset version takes about 5 minutes to be ready.
2. Jobs: a JSON list of `{"tag", "args": {wsd_branch flags}, "est_s"}`.
3. Kernel: `python make_kernel.py <name> jobs.json --per_gpu 3 --deadline_h 1.2`, then `kaggle kernels push -p k_<name>`.
4. Wait: `sh poll.sh <owner>/<name>`. Output arrives only when the kernel ends.
5. Pull: `kaggle kernels output <owner>/<name> -p out_<name>`. The first pull is often partial; pull again until `results.jsonl` is there.

## Speed on one T4 (seq 256, batch 32)

| model | non-emb params | fp32 tok/s | fp16 + torch.compile tok/s |
|---|---|---|---|
| d256 L4 | 3.2M | 102k | 191k (3 processes: 250k total) |
| d512 L8 | 25.3M | 18k | 57k |
| d768 L8 | 56.6M | 9k | 32k |
| d1024 L12 | 152M | - | 11k |

- fp16 + GradScaler + torch.compile is 3x faster than fp32. The T4 has no bf16, so Muon's Newton-Schulz runs in fp16.
- 3 processes per GPU help only below about 5M non-embedding params.
- Keep kernels at 20-30 minutes, smallest widths first, so a result lands every 20-30 minutes.

## Rules learned

- **Read any stability edge in fp32 (`--amp none`).** In fp16 every run at lr >= 0.057 blew up, while the same runs trained in fp32. Below the edge fp16 and fp32 agree within 0.01 nats.
- **Branched sweeps:** for "when to change something late in training" (decay start, data mix), train the shared trunk once and branch. 5 decay shares cost 3 runs instead of 5. Branch vs separate run: 0.0012 nats apart, the GPU noise floor.
- **Overlap cell first:** rerun one CPU config exactly on the GPU. In 4 boxes the CPU and GPU answers matched within 1-5%, so later misses come from size, not hardware.
- **Check the lr grid edge.** A best lr at the lowest grid point gives only a bound; add 2 lower lrs and rerun.
- **Freeze before running:** every prediction gets a sha256 and SGT time before the kernel is pushed.
