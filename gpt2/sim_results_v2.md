# Sim v2 results (Colab T4, 2026-12-03)

**Setup.**
- Notebook: `colab_sim.ipynb`.
- Data: enwik8 with the markup stripped. Train is the first 20 MB (14.2 MB of prose after cleaning); held out is the last 5 MB (3.6 MB).
- Tokenizer: an 8,192-token BPE for GPT-2.
- Size: d = 128, every arm at **matched total parameters**, lookup tables included (A 1.87M, B 1.72M).
- Training: 600 steps of 16 windows of 256 tokens, the same batches for every arm, fp32.
- Score: held-out bits per byte, mean ± sd over seeds. Learning rate 2e-3 unless noted.

| Arm | Seeds | Held-out bpb | vs A (2e-3) |
|---|---|---|---|
| A GPT-2 | 3 | 2.3242 ± 0.0096 | 0 |
| A, lr 1e-3 | 1 | 2.4087 | +0.085 |
| A, lr 4e-3 | 1 | 2.3177 | −0.006 |
| B, 1 table per order (current Grove) | 3 | 2.3283 ± 0.0024 | +0.004 |
| B, lr 1e-3 | 1 | 2.4686 | +0.144 |
| B, lr 4e-3 | 1 | 2.2139 | −0.110 |
| B, 2 tables per order, summed | 3 | 2.3026 ± 0.0020 | −0.022 |
| B, 4 tables per order, summed | 3 | 2.2853 ± 0.0013 | −0.039 |
| B, 8 tables per order, summed | 3 | 2.2717 ± 0.0020 | −0.053 |
| **B, 4 tables per order, concatenated** | 3 | **2.2240 ± 0.0016** | **−0.100** |

Paired training gap to A (mean of 20 steps) at 10 / 25 / 50 / 75 / 100% of the run:

| Arm | 10% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| B sum1 | +1.140 | +0.125 | −0.001 | −0.004 | −0.008 |
| B sum2 | +1.059 | +0.072 | −0.031 | −0.030 | −0.033 |
| B sum4 | +0.976 | +0.035 | −0.049 | −0.048 | −0.052 |
| B sum8 | +0.903 | +0.007 | −0.060 | −0.062 | −0.065 |
| B cat4 | +1.132 | +0.037 | −0.107 | −0.111 | −0.112 |

## Findings

1. **Splitting the hashed tables helps at the same number of parameters.** The gain grows with the number of tables: 1 → 2 → 4 → 8 gives 2.328 → 2.303 → 2.285 → 2.272. Concatenating 4 slices (each table R rows × 16 dims) is best, at 2.224, which is −0.104 bpb against the single table. The seed spread is about 0.002, so all of these are clear.
2. **Grove prefers a higher learning rate than GPT-2.** Going from 2e-3 to 4e-3 gains 0.114 for Grove and 0.006 for GPT-2. 4e-3 sits at the edge of the range tested, so higher may be better still.
3. **Calibration is still off.** At matched total parameters the sim has Grove level with GPT-2 at the same learning rate, and ahead when each uses its better rate. On the GPU, Grove was 0.2 behind at 30M. So the sim is reliable for comparisons *within* Grove (low noise) but not yet for Grove vs GPT-2.

   A possible lead: the GPU ladder used GPT-2's tuned rate (6e-4) for both arms, and finding 2 suggests that may have held Grove back. That needs checking on the GPU.

## Scaling sweep (colab_sim_scaling.ipynb, one seed per point, ~1.25 tokens per parameter, 95 MB train text)

| Width | GPT-2 params / bpb | Grove 1 table params / bpb | Grove 4 concat params / bpb |
|---|---|---|---|
| 64 | 737,856 / 2.7473 | 712,200 / 2.9115 | 712,200 / 2.7877 |
| 128 | 1,868,928 / 2.3193 | 1,719,440 / 2.3147 | 1,719,440 / 2.2102 |
| 192 | 3,393,216 / 2.0881 | 2,948,376 / 2.0861 | 2,948,376 / 2.0129 |
| 256 | 5,310,720 / 1.9370 | 4,521,888 / 1.9561 | 4,521,888 / 1.9017 |

Power-law fits (bpb ∝ N^slope): GPT-2 −0.177, Grove 1 table −0.217, Grove 4 concat −0.209. The rough extension to
124M gives 1.104 / 0.934 / 0.930, and to 1B gives 0.763 / 0.593 / 0.601 (`sim_scaling.png`, `sim_scaling_plot.py`).

- At the smallest size, Grove is behind GPT-2: the concatenated version by 0.04, the single table by 0.16.
- From about 1.7M parameters up, the concatenated version is ahead, even though it has fewer parameters than GPT-2 at each width.
- Interpolated to 4.5M parameters, GPT-2 is at about 1.991, so the concatenated version is 0.089 better and the single table 0.035 better.
- Grove's curves fall faster.

Caveats:
- one seed per point;
- the learning rate is fixed at 2e-3 at every size;
- the sim is still kinder to Grove than the GPU runs;
- 1B is about 190× beyond the largest point.

## Best versions, both at learning rate 4e-3 (CPU, seed 0, 600 steps, same data as above)

| Arm | Total params | Held-out bpb | vs GPT-2 | Paired train gap at 10 / 25 / 50 / 75 / 100% |
|---|---|---|---|---|
| A GPT-2 | 1,868,928 | 2.3130 | — | — |
| B, 4 concatenated tables | 1,719,440 | 2.1295 | −0.184 | +0.639 / −0.151 / −0.222 / −0.208 / −0.198 |
| K = B + recall layer, 4 concatenated tables | 1,720,982 | **1.9714** | **−0.342** | +0.372 / −0.291 / −0.344 / −0.321 / −0.299 |

With each model at the better of the learning rates tried, the best Grove beats GPT-2 by 0.18. The recall layer adds another 0.16, and it helps early too (+0.37 vs +0.64 at 10%).

Caveats:
- one seed;
- the sim still favours Grove compared with the GPU, where plain Grove ties GPT-2 in the sim but lost by 0.2;
- Wikipedia prose has many repeated names, which the exact recall layer copies.

## Next

- Combine: concatenated tables (try 8 slices) + the higher learning rate + arm K (recall layer). Screen in the sim.
- Test the real transfer on the GPU: B with concatenated tables, and B at a higher learning rate, against plain B at 16M.
