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

# Version 3 (grove-delta fb841bb, 2026-12-09, 3,556 s): combined speedups, ultrafast Grove, quality check

Every variant starts from the same weights. The "first-batch bpb" columns score one fixed batch before training and again after 13 steps, so they show whether a speed change also changed the maths.

| Model | Variant | s/step | Forward | Backward | Optimiser | vs GPT-2 | Peak GB | First-batch bpb: start / after |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | as in the fair test | 0.272 | 0.107 | 0.145 | 0.020 | 1.00× | 2.9 | 3.42950 / 2.32111 |
| Grove | as in the fair test | 0.819 | 0.319 | 0.469 | 0.029 | 3.01× | 1.8 | 8.10903 / 3.07709 |
| Grove | whole batch | 0.530 | 0.154 | 0.345 | 0.030 | 1.95× | 6.4 | 8.10903 / 3.07713 |
| Grove | whole batch + compile | 0.433 | 0.128 | 0.276 | 0.029 | 1.59× | 5.8 | 8.10904 / 3.07707 |
| **Grove ultrafast** | whole batch + compile | **0.265** | 0.072 | 0.168 | 0.025 | **0.97×** | 3.4 | 8.22028 / 2.98202 |
| Grove | + two words per patch | 0.389 | 0.118 | 0.242 | 0.028 | 1.43× | 5.1 | 8.11417 / 3.09807 |
| Grove ultrafast | + two words per patch | 0.237 | 0.065 | 0.148 | 0.023 | 0.87× | 3.0 | 8.21690 / 3.00361 |
| Grove | fla fused kernels | failed: Triton needs 69,640 bytes of shared memory per block; the T4 has 65,536 | | | | | | |

**600-step quality check** (lr 4e-3, Muon, float16; held-out windows 1500–1799). Fair-test reference at this setting: Grove + Muon 1.6717, GPT-2 + Muon 1.8283.

| Model | Variant | Held-out bpb | Minutes (2 at a time) | Params | Delta-rule blocks |
|---|---|---|---|---|---|
| Grove | whole batch + compile | 1.6719 | 20.2 | 16,165,534 | 3 |
| **Grove ultrafast** | whole batch + compile | **1.6630** | 19.9 | 15,426,326 | 2 |
| Grove ultrafast | + two words per patch | 1.7156 | 9.4 | 15,426,326 | 2 |
| Grove | + two words per patch | 1.7244 | 9.7 | 16,165,534 | 3 |

## Reading

1. **Whole batch + compile is exact and 1.9× faster.** It goes from 0.819 to 0.433 s/step. The first-batch scores match to 5 decimals, and the 600-step score (1.6719) matches the fair test's 1.6717.
2. **Ultrafast Grove trains at GPT-2's speed** (0.265 vs 0.272 s/step), 3.1× faster than the fair-test Grove. It also scores better at 600 steps (1.6630 vs 1.6719), with fewer parameters.
3. **Two words per patch isn't worth it.** It is 10–15% faster but costs about 0.05 bpb at 600 steps.
4. **The fla fused kernels don't run on the T4** (shared-memory limit), so they are dropped.
5. **Open question: does ultrafast hold up over 6,000 steps?** Its convolutions see only the last 8 bytes, and GPT-2 + Muon only overtook classic Grove after about 3,000 steps. The fair test's ultrafast arm "UM" is set up to answer that.
6. **The first quality pair took about 20 minutes each, the second about 9.5.** That points to one-off torch.compile cost (the cache was cold) rather than to the per-step speed.
