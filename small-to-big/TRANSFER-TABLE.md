# Transfer table: which CPU findings hold on GPU

Built by `work/boxes/_manager/transfer_table.py` from each box's `transfer-card.json`, `ladder.jsonl` and the frozen GPU rows. Plan: [META.md](META.md). Skill = 1 - GPU err / default err.

| Knob | Box | Ladder sizes (span) | F1 slope per ln(params) | F2 flattens above | F3 ratio form | F4 published law | F5 noise cause | F6 invariance | F7 emb share | F8 cannot list | Forecast (p) | GPU skill | Forecast right | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| critical-batch | cpu-6 | 29 (169x) | 0.042 | - | partly: the penalty is a ratio B/B_c,... | partial | no: nqm.py (Muon dial) gives a critic... | fails: seq 16/64 and 4 layers move th... | partly tested: width 256 (25% of para... | yes | no transfer (0.4) | -0.072 | 3/5 | not CPU-safe |
| data-repetition | cpu-8 | 27 (262x) | {'E4': 0.228, 'E4_se': 0.122, 'E8': -... | {'E4': 'not within CPU reach (still r... | yes | partial | no: cause is memorizing repeated wind... | batch 4-16: ratios move <0.2 ln at ba... | untested (vocab 8192 too slow for 10 ... | partly: 'data repeated at scale' is o... | transfer (0.55) | 0.79 | 2/2 | CPU-safe |
| depth-transfer | cpu-13 | 20 (10x) | 0.086 | 7.7e+04 | yes | partial | no (mostly): in a deep linear residua... | moves <= 0.12 under seq 32/64/128, ba... | moves <= 0.12 when the embedding shar... | no | transfer (0.6) | - | - | pending |
| depth-width | cpu-4 | 24 (30x) | 0.173 | - | no | fail | no: equal embedding width for all sha... | k moves under 0.02 for seq 32/64/128,... | changes the answer: with equal embedd... | yes | no transfer (0.1) | - | - | pending |
| lr-vs-steps | cpu-3 | 27 (38x) | 0.086 | untested: no trend inside 2.1k-27k pa... | partly: the pause starts at about 10 ... | partial | partial: the noisy-quadratic sim (sim... | depth 2 -> 4: q = lr*(128)/lr*(32) 0.... | moves with how the lr is set, not wit... | partly: the late fall at width 64-128... | transfer (0.55) | - | - | pending |
| max-stable-lr | cpu-12 | 15 (6x) | -0.016 | 1.39e+04 | yes | partial | untested (cause is Muon weight growth... | logit edge moves < 20% under seq/batc... | logit edge moves < 20% when the embed... | yes | transfer (0.45) | -0.075 | 3/6 | not CPU-safe |
| moe-granularity | cpu-11 | 62 (192x) | -0.039 | none: the gain never flattens inside ... | no | partial | no. Cause tests point to capacity (ex... | the early gap moves < 0.02 under dept... | untested | no | transfer (0.6) | - | - | pending |
| muon-momentum | cpu-7 | 7 (13x) | -0.08 | 2.8e+04 | no | partial (longer runs); fail (10-secon... | partial: the noisy quadratic simulato... | seq 32/64/128 at fixed tokens/step: h... | untested | no | transfer (0.7) | - | - | pending |
| muon-weight-decay | cpu-5 | 20 (13x) | -0.85 | 1.33e+04 | yes | partial | untested in a simulator (no nqm.py on... | best wd stays in 0.5-2 under block in... | moves: with vocab 1,024 (embedding-he... | no | transfer (0.55) | - | - | pending |
| seq-length | cpu-10 | 78 (14x) | 0.032 | not reached: the answer still moves a... | partial: the ramp share (50-70% of st... | partial | no: the cause is data and features (s... | floor answer (best seq 16-32) moves b... | floor answer unchanged between 38% (v... | no | transfer (0.6) | - | - | pending |
| vocab-size | cpu-9 | 23 (80x) | 0.477 | 4e+04 | no | partial | untested (nqm not run); the cause is ... | moves <=0.18 octave under seq 128->64... | untested as matching; the right head ... | yes | transfer (0.5) | - | - | pending |
| warmup-length | cpu-2 | 55 (8x) | -0.0303 | - | no | partial | no (sim_warmup.py noisy linear model ... | V moves up to 0.027 under seq 16/64/1... | P4 (match embedding share) error 0.02... | no | transfer (0.55) | - | - | pending |
| wsd-decay | cpu-1 | 35 (194x) | 0.0272 | 8.3e+03 | yes | partial | partial: nqm_wsd.py reproduces an lr ... | moves < one grid step under warmup 2-... | no effect: 71% -> 45% embedding (widt... | no | transfer (0.6) | 0.45 | 4/4 | with correction |

## Which CPU features go with transfer

| Feature | Knobs with it: median GPU skill | Knobs without: median GPU skill |
|---|---|---|
| F1 |slope| < 0.05 | -0.07 (n=3) | 0.79 (n=1) |
| F2 flattens in CPU reach | 0.19 (n=2) | 0.36 (n=2) |
| F3 ratio form | 0.45 (n=3) | -0.07 (n=1) |
| F4 published law pass | - (n=0) | 0.19 (n=4) |
| F8 not on cannot list | 0.45 (n=1) | -0.07 (n=3) |
