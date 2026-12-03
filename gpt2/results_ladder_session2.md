# Ladder session 2 (Kaggle notebook5a6256f502, T4 x2, 10.76 h, 2026-11-30)

Resumed from notebook57444379ed's output (B_30m from step 571, G_30m from 601). Speed options hgrn,pool,bucket
passed the GPU check (bits 8.28811 vs 8.28812); fla kernel ok (fwd rel err 7.0e-4, grad 1.1e-3).

Status: B_30m done, G_30m done, A_16m done; A_30m paused at step 925/1017; S_16m paused at step 55;
B_16m, M_16m, G_16m, S_30m, M_30m not started.

## Final evaluation (OWT val bpb, same 0.5B tokens)

| Arm | Size | Non-emb. params | OWT val bpb | WikiText-103 bpb | HellaSwag acc_norm | Train h (T4) |
|---|---|---|---|---|---|---|
| A GPT-2 | 16m | 3.1M | 1.6547 | 2.0142 | 0.2530 (bytes) | 2.35 |
| B Grove-Delta | 30m | 30.2M | 1.7442 | 2.1195 | 0.2598 | 17.81 |
| G + 3D grid | 30m | 30.2M | 1.7451 | 2.1214 | 0.2598 | 17.57 |

Calibration: B ECE 0.0061 (temperature 1.00), G 0.0052, A_16m 0.0099 (token level). FLOPs/byte fwd: A_16m 8.2M, B/G_30m 14.7M.

## Paired training curve at 30M (train bpb, same batches; H6 test)

| Step | A_30m | B_30m | gap B - A |
|---|---|---|---|
| 80 | 2.2018 | 3.5131 | 1.311 |
| 130 | 2.0434 | 2.6051 | 0.562 |
| 180 | 1.9435 | 2.2547 | 0.311 |
| 240 | 1.8756 | 2.0767 | 0.201 |
| 290 | 1.8425 | 2.0322 | 0.190 |
| 350 | 1.7762 | 1.9596 | 0.183 |
| 400 | 1.7355 | 1.9213 | 0.186 |
| 450 | 1.7173 | 1.9023 | 0.185 |
| 510 | 1.6404 | 1.8332 | 0.193 |
| 560 | 1.6253 | 1.8201 | 0.195 |
| 610 | 1.6108 | 1.8072 | 0.196 |
| 670 | 1.5981 | 1.7987 | 0.201 |
| 720 | 1.5698 | 1.7695 | 0.200 |
| 770 | 1.5715 | 1.7756 | 0.204 |
| 830 | 1.5522 | 1.7607 | 0.209 |
| 880 | 1.5471 | 1.7610 | 0.214 |
| 920 | 1.5235 | 1.7353 | 0.212 |

Steps 80-560 for B come from session 1 (notebook57444379ed). Single logged batches are noisy (about +-0.01).
The gap closes fast early (1.31 at step 80 -> 0.20 by step 240, a quarter of training), then stays at
0.18-0.21 and widens slightly to the end (0.183 at 350 -> 0.212 at 920). H6's first half holds (B starts behind
and catches up early); the catch-up stops at a constant offset. G tracks B within 0.001 bpb at every logged step (memory unused).

Tuning: S needs a 65,536 (16m) / 49,152 (30m) byte budget; projected S 11.6 h (16m), 15.4 h (30m).
Profile cell: B and G rows show 0% for every part (profiling misses the fast path); M rows are valid
(delta-rule core 86-87%, byte level 9-10%, memory 1-3%).
