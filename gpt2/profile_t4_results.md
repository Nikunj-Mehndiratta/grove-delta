# T4 profile of a fair-test training step (Kaggle grove-t4-profile v1, grove-delta 76227b1, 2026-12-08)

Setup: one T4, the fair test's 16M settings: batch 16, micro-batches of 4, float16 autocast, lr 4e-3, Muon. Both models are the "+ Muon" arms. Times are averaged over 10 steps after 3 warm-up steps; the whole run took 605 s.

## Seconds per training step

| Model | Variant | s/step | Forward | Backward | Optimiser | vs GPT-2 | Peak GB |
|---|---|---|---|---|---|---|---|
| GPT-2 | as in the fair test | 0.273 | 0.107 | 0.146 | 0.019 | 1.00× | 2.9 |
| GPT-2 | whole batch per pass | 0.272 | 0.110 | 0.139 | 0.023 | 1.00× | 10.7 |
| Grove | as in the fair test | 0.775 | 0.298 | 0.449 | 0.027 | 2.84× | 1.8 |
| Grove | whole batch per pass | **0.527** | 0.153 | 0.346 | 0.027 | **1.93×** | 6.4 |
| Grove | torch.compile | 0.582 | 0.230 | 0.325 | 0.027 | 2.14× | 1.6 |
| Grove | recall search off | 0.751 | 0.272 | 0.451 | 0.027 | 2.76× | 1.8 |
| Grove | fla hgrn scans | failed: `fla.ops` missing (`pip install --no-deps` skipped fla-core) | | | | | |

## Where Grove's forward time goes (CUDA ms per step, fair-test variant)

| Part | ms | Share of forward |
|---|---|---|
| Delta-rule memory (chunked matrix form, fp32) | 186.5 | 42% |
| Decoder minGRUs (2) | 60.5 | 14% |
| Recall match search | 52.2 | 12% |
| Encoder minGRU | 30.3 | 7% |
| Hash n-gram tables | 19.5 | 4% |
| Block MLPs | 4.9 | 1% |
| Everything else (embedding, pooling, norms, projections, head) | < 10 | 2% |

Top kernels over whole steps (forward + backward): the minGRUs' `logcumsumexp` scans (82 ms per step), then thousands of small elementwise multiply, copy and add kernels (about 6,400 multiply kernels per 2 steps). Much of Grove's backward is many tiny kernels rather than a few big ones.

GPT-2, by comparison, spends most of its time on the 50,257-way output layer and its softmax (about 104 ms of softmax forward + backward per 2 steps), not on attention.

## Reading

1. **Grove is launch-bound at micro-batch 4.** Running the whole batch of 16 in one pass computes the same gradient and cuts Grove's step from 0.775 s to 0.527 s, while GPT-2 doesn't change. The fair test used micro-batches of 4 for both models, which costs Grove about 1.5× and GPT-2 nothing. Memory allows it: 6.4 GB on a 15 GB T4.
2. **torch.compile helps on its own** (0.582 s). It hasn't been tried together with the whole-batch pass yet.
3. **The delta rule is the biggest single part** (42% of forward), even in its chunked form. The fused flash-linear-attention kernels (`chunk_gated_delta_rule`, `chunk_hgrn` for the scans) are the next thing to try; they need `fla-core` installed and an exactness check on the T4.
4. **The recall layer is cheap** (about 3% of a step), so it isn't the problem.
