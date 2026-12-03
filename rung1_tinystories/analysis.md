# Grove-Delta 8M falsification run: analysis (2026-11-25)

Sources: `v1/` is Kaggle Version 1 (all four arms; B and C used the slow recurrence because of a kernel bug). `v2/` is
Version 2 (B and C rerun with flash-linear-attention, 35x faster). Both runs used identical data and identical
Grove-CM dumps (test-set bits match exactly). A and D come from `v1`, B and C from `v2`.

## Held-out bits per byte (4 MB of TinyStories validation, frozen)

| Arm | bpb | Bytes read in 110 min on one T4 | Speed |
|---|---|---|---|
| A: BPE transformer | **0.533** | 2,385 MB | 362 KB/s |
| B: Grove-Delta, no counters | 0.601 | 691 MB | 105 KB/s |
| C: Grove-Delta + Grove-CM features + mixer | 0.620 | 619 MB | 94 KB/s |
| D: Grove-CM alone | 1.160 | 100 MB, read once | (online) |

C's own network head, scored without the counters, gets 0.723. Letting the mixer keep learning on the test text gives
0.6199, no change.

## At equal data read (training-batch bpb, averaged near each point)

| Bytes read | A | B | C |
|---|---|---|---|
| 50 MB | 0.745 | 0.894 | 0.836 |
| 100 MB | 0.645 | 0.753 | 0.748 |
| 200 MB | 0.583 | 0.650 | 0.655 |
| 400 MB | 0.535 | 0.560 | 0.563 |
| 600 MB | 0.516 | **0.510** | 0.521 |

These are training-batch numbers, not held-out ones. All arms loop over the same 90 MB, so 600 MB is about 6.6
passes. The transformer learns faster early. By about 600 MB the delta-rule core (B) has caught up. The transformer's
win at equal time comes mostly from its 3.5x higher throughput on a T4.

## Shifted domain

The shifted text is 1 MB of enwik8 Wikipedia XML; SODA was unreachable.

| | Frozen | Learning while reading |
|---|---|---|
| D: Grove-CM | 5.03 | **1.91** |
| C: mixed | 6.24 | 3.56 |
| A: transformer | 6.34 | (n/a) |
| B | 7.33 | (n/a) |

## Rules

- **K1 fired.** C is 3.2% worse than B. Counter features and the mixer add nothing once the network has trained on
  hundreds of MB, and C's network leans on them: its own head is weaker than B's.
- **K2, bpb half: true at equal time** (C 16% behind A). At equal data, B roughly ties A by about 600 MB. The
  judged-consistency half has not been run.
- **K4 passed** (+43% for C online). On new text the counters alone adapt far better than C does (1.91 vs 3.56): the
  mixer does not shift its trust to the counters fast enough.

## What this suggests

1. The **delta-rule core (B) is competitive per byte with a same-size transformer** at this scale. Its handicap is
   kernel speed on a T4. That makes B, not C, the candidate for the GPT-2-small rung. Comparing at a fixed token budget
   makes speed a cost question, not a fairness one.
2. **Counters belong outside the network**, as an online adapter: test-time mixing of a frozen network with Grove-CM
   learning online, with a mixer that can move trust quickly. That plays to the one strength measured here (adaptation,
   +62% for D online over D frozen on new text). It is untested.
3. Still unmeasured: held-out bpb at equal data (only training-batch curves exist), and the judged story quality of
   all four arms.

## Outer-adapter test (Kaggle Version 3, 2026-11-25)

Frozen B plus Grove-CM, blended per bit by an online mixer (128 weight sets chosen by bit position and both
confidence buckets). The mixer learning rate is chosen on the first quarter of each text; scores are bits per byte on
the last three quarters.

| Text | B frozen | Grove-CM frozen | Grove-CM online | B + CM frozen | **B + CM online** |
|---|---|---|---|---|---|
| TinyStories test | 0.6024 | 1.1606 | 1.0501 | 0.5935 | **0.5888** |
| Wikipedia XML (shifted) | 7.2916 | 5.0014 | 1.8522 | 4.0537 | **1.8501** |

- On familiar text the adapter improves B by 2.3% (0.6024 to 0.5888), still behind the transformer's 0.533.
- On unfamiliar text it matches the counters (1.85) and is about 4x better than B alone or the frozen transformer (6.34).
- It was never worse than the better of its two inputs, so the mixer picks the right source in both settings.
- Caveat: this wrapper is not specific to Grove-Delta. The same online counter adapter could wrap the transformer, and
  that comparison has not been run.

## Blind story judge (gpt-oss-120b on Groq, 2026-11-25)

All 400 continuations were judged: 50 prompts x 2 samples x 4 arms. Scores are out of 10, with 95% bootstrap
intervals for consistency. Full records are in `merged/judged.json`.

| Arm | Held-out bpb | Consistency | Grammar | Creativity | Plot |
|---|---|---|---|---|---|
| A: transformer | 0.533 | **6.93** (6.64-7.20) | 5.71 | 4.50 | 4.90 |
| B: Grove-Delta, no counters | 0.601 | 5.76 (5.37-6.14) | 4.67 | 4.11 | 4.10 |
| C: Grove-Delta + counters | 0.620 | 4.78 (4.40-5.17) | 3.98 | 4.00 | 3.45 |
| D: Grove-CM alone | 1.160 | 2.00 (1.86-2.17) | 2.28 | 2.75 | 1.72 |

- **K2 fired:** C is 16% worse on bpb and 2.15 points worse on consistency than A, at equal time.
- **K3 fired:** C's consistency is 4.78, below 5, while A's is 6.93.
- **K3b did not fire:** the test was not underpowered.
- B also trails A clearly (5.76 against 6.93; the intervals don't overlap). This is at equal time, where A read about
  3.5x more text; no equal-data story comparison exists.
- Counters on their own write incoherent stories (2.0), consistent with rung 2.

## GPU speed benchmark (Kaggle Version 4, T4, fp16 autocast, 2026-11-25)

Correctness: fused minGRU scan vs log-space scan max |diff| 0.00024; whole-model logits fast vs original max |diff|
0.002 (logit scale 0.45). The fast paths compute the same model.

| Arm | Batch | Fused scan | Sort-free pool | torch.compile | ms/step | KB/s | Peak GB |
|---|---|---|---|---|---|---|---|
| A | 32 | - | - | no | 172.9 | 378 | 2.74 |
| A | 32 | - | - | yes | 173.7 | 376 | 2.74 |
| A | 64 | - | - | yes | 337.8 | 386 | 5.22 |
| B | 32 | no | no | no | 701.0 | 93 | 6.24 |
| B | 32 | yes | no | no | 640.4 | 102 | 5.77 |
| B | 32 | yes | yes | no | 647.7 | 101 | 5.77 |
| B | 32 | yes | yes | yes | 527.7 | **124** | 4.64 |
| B | 64 | yes | yes | yes | 1038.7 | 126 | 8.74 |
| B | 128 | yes | yes | yes | out of memory | | |

- Best B is **+33%** (93 to 124 KB/s). The gap to the transformer shrinks from about 4x to **3x** on a T4.
- Profile of fast B (630 ms of GPU time per step): flash-linear-attention's delta-rule kernels take about 40%. One
  chunk forward takes 13 ms; these Triton kernels are tuned for Ampere and newer, not the T4's Turing. Most of the
  remaining ~60% is many small elementwise kernels from the byte-level parts.
- So on a T4 the gap is mostly the delta-rule kernel itself plus per-byte overhead. The next levers are the design
  change (no per-byte recurrence: hashed lookups plus a patch decoder) and a newer GPU (A100 or RTX PRO 6000), where
  these kernels run as intended.
