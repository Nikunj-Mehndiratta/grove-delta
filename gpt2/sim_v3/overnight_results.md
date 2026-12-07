# Overnight Grove improvement screen (CPU sim)

Baseline: the current best Grove, arm K (recall layer) + 4 concatenated hashed tables, lr 4e-3, d=128, matched to
GPT-2's total parameters (tables counted), clean enwik8, 8K BPE, 600 steps of 16 x 256-token windows.

  phase 1  one change at a time, seed 0: DeltaProduct core, multi-byte prediction, table optimiser, Muon, one wider
           state head; plus GPT-2 (arm A) at the same learning rate as the reference
  phase 2  every change that beat the baseline by >= 0.01 bpb, together ("combo"): seeds 0-2; baseline seeds 1-2
  phase 3  longer (1,000 steps, about one pass over the training text, so no repeats), seed 0: GPT-2, baseline, combo - do the gains last?


## Phase 1: one change at a time (seed 0, 600 steps)

| Arm | Change | Params | Held-out bpb | vs baseline | Paired train gap to baseline at 10/25/50/75/100% |
|---|---|---|---|---|---|
| base | current best Grove (K + 4 concat tables) | 1,720,982 | 1.9714 | +0.0000 |  |
| dprod | DeltaProduct core: 2 delta-rule writes per patch | 1,789,594 | 1.9621 | -0.0093 | +0.009 / -0.003 / -0.010 / -0.011 / -0.007 |
| mtp | multi-byte prediction (byte t+2, weight 0.5, training only) | 1,754,006 | 1.9915 | +0.0201 | +0.033 / +0.027 / +0.018 / +0.020 / +0.023 |
| tables | tables: no weight decay, 3x learning rate | 1,720,982 | 1.9504 | -0.0211 | -0.242 / -0.062 / -0.031 / -0.026 / -0.024 |
| muon | Muon for hidden matrices (lr 0.02) | 1,720,982 | 1.9112 | -0.0602 | +0.211 / -0.063 / -0.061 / -0.056 / -0.055 |
| heads1 | one 128x128 state per block instead of two 64x64 | 1,720,590 | 1.9646 | -0.0068 | +0.035 / -0.007 / -0.011 / -0.009 / -0.004 |
| gpt2 | GPT-2 (arm A), same lr | 1,868,928 | 2.3130 | +0.3415 |  |

## Phase 2: tables + muon together, over seeds

| Arm | Seeds | Params | Held-out bpb (mean ± sd) | vs baseline |
|---|---|---|---|---|
| baseline | 3 | 1,720,982 | 1.9692 ± 0.0020 | 0 |
| combo | 3 | 1,720,982 | 1.9044 ± 0.0026 | -0.0648 |

Per-seed paired differences (combo − baseline): -0.0655, -0.0672, -0.0617

## Phase 3: 1000 steps (one pass over the training text), seed 0

| Arm | Params | Held-out bpb | vs GPT-2 | vs baseline |
|---|---|---|---|---|
| GPT-2 | 1,868,928 | 2.1219 | +0.0000 | +0.2371 |
| baseline Grove | 1,720,982 | 1.8848 | -0.2371 | +0.0000 |
| combo | 1,720,982 | 1.8365 | -0.2854 | -0.0483 |

Paired training gap combo − baseline at 10/25/50/75/100%: -0.191 / -0.077 / -0.053 / -0.052 / -0.051

## Log

started 2026-12-07 01:09
- done K_mtp s0: 1.9915 bpb, 1,754,006 params, 20 min
- done K_base s0: 1.9714 bpb, 1,720,982 params, 20 min
- done K_dprod s0: 1.9621 bpb, 1,789,594 params, 21 min
- done K_heads1 s0: 1.9646 bpb, 1,720,590 params, 19 min
- done K_muon s0: 1.9112 bpb, 1,720,982 params, 21 min
- done K_tables s0: 1.9504 bpb, 1,720,982 params, 21 min
- done A_gpt2 s0: 2.3130 bpb, 1,868,928 params, 6 min
phase 1 winners (>= 0.01 bpb better): ['tables', 'muon']
- done K_combo s1: 1.9014 bpb, 1,720,982 params, 21 min
- done K_combo s0: 1.9059 bpb, 1,720,982 params, 21 min
- done K_combo s2: 1.9059 bpb, 1,720,982 params, 23 min
- done K_base s1: 1.9685 bpb, 1,720,982 params, 17 min
- done K_base s2: 1.9676 bpb, 1,720,982 params, 17 min
- done A_gpt2_long s0: 2.1219 bpb, 1,868,928 params, 16 min
- done K_base_long s0: 1.8848 bpb, 1,720,982 params, 31 min
- done K_combo_long s0: 1.8365 bpb, 1,720,982 params, 32 min
finished 2026-12-07 03:05 (1.9 h)
