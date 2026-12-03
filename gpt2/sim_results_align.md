# Sim alignment ablation (colab_sim_align.ipynb, Colab T4, 2026-12-03)

**Goal:** make the sim reproduce the GPU ladder, where Grove was 0.2 bpb behind GPT-2 at 30M. Starting from the current sim, each config switches one factor to the ladder's setting.

**Setup:** d = 128, 600 steps of 16 windows, one seed, held-out bits per byte (lower is better). The gap is Grove − GPT-2, so positive means Grove is behind.

| Config | Change from the current sim | GPT-2 | Grove | Grove − GPT-2 | Grove shape (dense / total params) |
|---|---|---|---|---|---|
| 0 | none (clean enwik8, 8K BPE, total-param rule, lr 2e-3, 256-token windows) | 2.3347 | 2.3256 | −0.009 | 2 layers, 0.67M / 1.72M |
| 1 | + OpenWebText | 2.3466 | 2.3278 | −0.019 | 2 layers, 0.67M / 1.72M |
| 3 | + the ladder's dense rule (65K-row tables not counted) | 2.3347 | 2.0837 | −0.251 | 7 layers, 1.83M / 18.61M |
| 4 | + lr 6e-4 (the nanoGPT recipe) | 2.4792 | 2.6366 | **+0.157** | 2 layers, 0.67M / 1.72M |
| 5 | + 1,024-token windows | 2.2127 | 2.2314 | +0.019 | 3 layers, 0.90M / 1.95M |
| 7 (GPT-2 only so far) | all five, the ladder's exact 16M GPT-2 | 2.0019 | – | – | 16.29M |

Configs 2 (GPT-2 tokenizer), 6 (all five at d = 128) and 7 (Grove and the 4-concatenated-table Grove at 16M) are being rerun: they failed on a tokenizer bug and on GPU memory.

## The ladder's exact 16M models (T4, OpenWebText, GPT-2 tokenizer, ladder parameter rule, 1,024-token windows, ~10M tokens)

| Learning rate | GPT-2 (16.29M) | Best Grove: recall + 4 concatenated tables (32.31M total, 15.5M dense) | Grove − GPT-2 |
|---|---|---|---|
| 2e-3 | 1.9353 | **1.7516** | **−0.184** |
| 6e-4 | 2.0019 | lost (the Colab runtime ended when the browser pane closed) | |

Grove's training curve at lr 2e-3 (recent batches): step 100 → 2.192, 200 → 1.929, 300 → 1.885, 400 → 1.809, 500 → 1.765.

Caveats:
- Under the ladder's parameter rule, Grove has 32.3M parameters in total against GPT-2's 16.3M. Its hashed tables are not counted, and that rule alone favoured Grove by 0.25 in the d = 128 ablation.
- The run is short (about 10M tokens, batch 16) and uses one seed.

The next fair test (built: `fair.py`, `fair_test.ipynb`): total-parameter matching at 16M and 32M, ~98M tokens, a
learning-rate sweep for each model chosen on separate held-out windows, and 2-3 seeds. The 6e-4 point is part of
covered by the sweep: it widens to 5e-4 if a model's best rate is 1e-3.

## Reading so far

- **The learning rate is the factor that flips the result.** At GPT-2's 6e-4, Grove falls 0.157 behind, against roughly level at 2e-3. Grove loses 0.31 bpb from the lower rate; GPT-2 loses 0.14.

  The ladder ran both arms at 6e-4, so part of its 0.2 gap may be under-tuning of Grove rather than architecture. Caveat: these are short runs (600 steps), where a low learning rate costs most. The ladder's 1,017 steps is also short.
- **The ladder's parameter rule strongly favours Grove** (−0.251). Grove's uncounted 16.8M table entries are a big advantage at small size, yet on the GPU Grove still lost. So the rule is not what produced the GPU gap; if anything, the gap would be larger under fair counting.
- **The data source barely matters** (OpenWebText vs Wikipedia: −0.019 vs −0.009).
- **Longer windows help GPT-2 slightly** (+0.019): attention gets more context to use.

**Implication for the GPU:** rerun the 16M comparison with a learning-rate sweep for *each* arm (e.g. 6e-4, 1.2e-3, 2.4e-3) and total-parameter matching. That isolates architecture from tuning.
