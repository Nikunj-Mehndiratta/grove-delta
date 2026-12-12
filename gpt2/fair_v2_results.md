# Fair test v2 results (Kaggle notebook405ef46f02, Version 5, grove-delta c64b160)

Ran 2026-12-07/08 as a Kaggle commit on GPU T4 x2, 23,106 s (6.4 h), 33 of 33 runs finished.
Data: OpenWebText, GPT-2 tokenizer, 1,024-token windows; scored in bits per byte on held-out text.
Precision: float16 for both (100-step check, fp16 - fp32: GPT-2 +0.0006, Grove -0.0012).
Copied from the run log; the full fair_results.zip is in the version's Output tab (not downloaded).

## Learning-rate sweep (600 steps, held-out windows 1500-1799)

| Size | Model | 5e-4 | 1e-3 | 2e-3 | 4e-3 | 8e-3 | 1.6e-2 | Chosen |
|---|---|---|---|---|---|---|---|---|
| 16m | GPT-2 | 2.0506 | 1.9991 | 2.0401 | 2.0509 |  |  | 1e-3 |
| 16m | GPT-2 + Muon |  | 1.9307 | 1.8557 | 1.8283 | 1.8373 |  | 4e-3 |
| 16m | Grove (recall + 4 concat tables) |  | 1.8809 | 1.8087 | 1.7553 | 1.7375 | 1.7616 | 8e-3 |
| 16m | Grove + Muon + table optimiser |  | 1.7845 | 1.7076 | 1.6717 | 1.6839 |  | 4e-3 |

## Long runs (6,000 steps, ~98M tokens, held-out windows 0-999)

| Size | Model | Total params | Layers | lr | Seeds | Held-out bpb per seed | Mean +- sd | Time per run |
|---|---|---|---|---|---|---|---|---|
| 16m | GPT-2 | 16,288,000 | 4 | 1e-3 | 3 | 1.5229, 1.5218, 1.5238 | 1.5228 +- 0.0010 | ~30 min |
| 16m | GPT-2 + Muon | 16,288,000 | 4 | 4e-3 | 3 | 1.4372, 1.4390, 1.4348 | 1.4370 +- 0.0021 | ~29 min |
| 16m | Grove (recall + 4 concat tables) | 16,165,534 | 3 | 8e-3 | 3 | 1.5225, 1.5057, 1.5048 | 1.5110 +- 0.0100 | ~77 min |
| 16m | Grove + Muon + table optimiser | 16,165,534 | 3 | 4e-3 | 3 | 1.4623, 1.4672, 1.4664 | 1.4653 +- 0.0026 | ~79 min |

Paired by seed (3 seeds):
- Grove - GPT-2 = -0.0118 bpb (sd 0.0100): Grove better, but seed 0 is a tie (1.5225 vs 1.5229).
- Grove + Muon - GPT-2 + Muon = +0.0283 bpb (sd 0.0032): GPT-2 + Muon better, on every seed.
- Grove + Muon - Grove = -0.0457 bpb (sd 0.0125).
- GPT-2 + Muon - GPT-2 = -0.0858 bpb (sd 0.0030).

## Held-out curve (200 windows, every 1,000 steps; seed 0)

| Step | GPT-2 | GPT-2 + Muon | Grove | Grove + Muon |
|---|---|---|---|---|
| 1000 | 1.8912 | 1.7242 | 1.7062 | 1.6372 |
| 2000 | 1.7295 | 1.5723 | 1.6783 | 1.5631 |
| 3000 | 1.6410 | 1.5141 | 1.6132 | 1.5229 |
| 4000 | 1.5642 | 1.4696 | 1.5843 | 1.4892 |
| 5000 | 1.5233 | 1.4366 | 1.5382 | 1.4667 |

## Reading

- With the best optimiser on both sides, GPT-2 wins at 16M by 0.028 bpb, consistently across seeds.
- Muon helps GPT-2 about twice as much as it helps Grove (-0.086 vs -0.046), which closes and reverses the plain-AdamW lead.
- Grove learns faster early (ahead at 600 and 1,000 steps, and level at about 2,000), but GPT-2 + Muon overtakes by about 3,000 steps and the gap widens.
- Grove takes about 2.6x the wall-clock per step on T4, so at equal compute the gap is larger than the per-step numbers show.
- The earlier 1.752 vs 1.935 "Grove win" came from Grove having twice the parameters, a short run and an untuned GPT-2 learning rate. At matched parameters and tuned settings it does not hold.

# Fair test v3: ultrafast Grove (Kaggle Version 6, grove-delta f45d598, 2026-12-11)

The same rules as above: 16M, OpenWebText, tuned learning rate, 6,000 steps × 3 seeds. It ran 18 runs in 2.1 h.
- **Grove:** ultrafast (convolutions instead of per-byte minGRUs, 2 delta-rule blocks), with whole batch per pass + torch.compile. These speed settings don't change the maths.
- **GPT-2 + Muon:** unchanged.

**Learning-rate sweep** (600 steps, held-out windows 1500–1799):

| Model | 1e-3 | 2e-3 | 4e-3 | 8e-3 | Chosen |
|---|---|---|---|---|---|
| GPT-2 + Muon | 1.9307 | 1.8567 | 1.8290 | 1.8374 | 4e-3 |
| Grove ultrafast + Muon + table optimiser | 1.7675 | 1.6945 | 1.6627 | 1.6708 | 4e-3 |

**Long runs** (6,000 steps, held-out windows 0–999):

| Model | Params | Blocks/layers | Held-out bpb per seed | Mean ± sd | Minutes per run |
|---|---|---|---|---|---|
| GPT-2 + Muon | 16,288,000 | 4 | 1.4367, 1.4375, 1.4347 | 1.4363 ± 0.0014 | 28.1 |
| Grove ultrafast + Muon + table optimiser | 15,426,326 | 2 | 1.4524, 1.4546, 1.4524 | 1.4531 ± 0.0013 | 28.0 |

**Grove ultrafast − GPT-2 + Muon = +0.0168 bpb** (paired by seed, sd 0.0010): GPT-2 + Muon is better.

**Held-out curve** (200 windows, seed 0):

| Step | GPT-2 + Muon | Grove ultrafast |
|---|---|---|
| 1000 | 1.7266 | **1.6249** |
| 2000 | 1.5728 | **1.5489** |
| 3000 | 1.5128 | **1.5061** |
| 4000 | **1.4688** | 1.4748 |
| 5000 | **1.4365** | 1.4546 |

## Reading

- **Speed is now equal.** Both take 28 minutes per 6,000-step run, against 79 minutes for classic Grove. The slow steps seen during the sweep were one-off compile warm-up.
- **Ultrafast beats classic Grove** (1.4531 vs 1.4653, −0.012) with fewer parameters, and **closes about 40% of the gap to GPT-2 + Muon** (+0.0168 vs +0.0283).
- **GPT-2 + Muon still wins at 6,000 steps,** and on every seed. Grove leads until about step 3,000–3,500, then GPT-2 + Muon passes it and the gap widens: 0.006 at step 4,000, 0.018 at step 5,000. Since the speed is now equal, this is also the equal-compute result.
- **The pattern is the same as before:** Grove learns faster early but improves more slowly later. That points at capacity late in training, not speed. Ultrafast has only 2 delta-rule blocks at this parameter budget.

# Ultrafast+ screen (grove-t4-profile Version 4, grove-delta 1c75200, 2026-12-11)

Each run is 3,000 steps with the same settings as the fair test (16M total parameters, OpenWebText, lr 4e-3, Muon, float16) and scored on held-out windows 1500–1799. It's **one seed per run**. Seed-to-seed spread in the 6,000-step runs was about 0.002 sd, so differences under ~0.005 are within noise. Every Grove variant has its tables sized so the total matches GPT-2 (16,287,5xx parameters).

| Model | Change | Held-out bpb | vs Grove baseline | vs GPT-2 + Muon | Minutes* |
|---|---|---|---|---|---|
| GPT-2 + Muon | reference | 1.4981 | | 0 | 14.3 |
| Grove ultrafast | baseline: 2 blocks | 1.5033 | 0 | +0.0052 | 34.2† |
| Grove ultrafast | 4 blocks | 1.4870 | −0.0163 | −0.0111 | 19.8 |
| Grove ultrafast | 6 blocks | 1.4835 | −0.0198 | −0.0146 | 21.8 |
| Grove ultrafast | wider table cells (128, half the rows) | 1.4974 | −0.0059 | −0.0007 | 16.4 |
| Grove ultrafast | position within patch | 1.5004 | −0.0029 | +0.0023 | 16.3 |
| Grove ultrafast | self-feedback | 1.4903 | −0.0130 | −0.0078 | 17.5 |
| **Grove ultrafast** | **4 blocks + wider cells + position + feedback** | **1.4706** | **−0.0327** | **−0.0275** | 20.8 |

\* Two runs shared the 4-core CPU with 4 threads each, so times are inflated and only roughly comparable.
† The first Grove run includes torch.compile warm-up.

## Reading

- **More blocks help most:** −0.016 for 4 blocks, −0.020 for 6. This fits the capacity diagnosis.
- **Self-feedback is the second biggest gain** (−0.013), for about +7% time.
- **Wider cells** (−0.006) **and position within the patch** (−0.003) are small. Position is close to noise.
- **The gains roughly add up:** the separate effects sum to about −0.038, and together they gave −0.033.
- **The combination beats GPT-2 + Muon by 0.028 bpb at 3,000 steps,** against −0.005 behind for the baseline.
- **Caveats:**
  - **One seed, 3,000 steps.** Grove has led GPT-2 early before and then lost late, so the 6,000-step, 3-seed fair test is the real check.
  - **Per-step cost:** with 4 blocks + feedback, Grove takes about 25–30% more time per step than the 2-block version. At equal *time*, its lead would be somewhat smaller than at equal steps.

# Fair test v4: ultrafast+ Grove beats GPT-2 + Muon (Kaggle Version 7, grove-delta 4d670bf, 2026-12-12)

The same rules as every fair test: 16M total parameters (tables counted), OpenWebText, tuned learning rate, float16, 6,000 steps × 3 seeds, held-out windows 0–999. It ran 18 runs in 2.65 h.

| Model | Params | lr | Held-out bpb per seed | Mean ± sd | Minutes per run |
|---|---|---|---|---|---|
| GPT-2 + Muon | 16,288,000 | 4e-3 | 1.4369, 1.4391, 1.4349 | 1.4369 ± 0.0021 | ~29.5 |
| **Grove ultrafast+** (4 blocks, wide cells, position, feedback) + Muon | 16,287,526 | 4e-3 | 1.4145, 1.4153, 1.4155 | **1.4151 ± 0.0005** | 37.5–43.6 |

**Grove ultrafast+ − GPT-2 + Muon = −0.0219 bpb** (paired by seed, sd 0.0022): **Grove is better, on every seed.** This is the first Grove win under the full fair rules.

**Held-out curve** (200 windows, seed 0):

| Step | GPT-2 + Muon | Grove ultrafast+ | Gap |
|---|---|---|---|
| 1000 | 1.7264 | 1.6095 | −0.117 |
| 2000 | 1.5738 | 1.5235 | −0.050 |
| 3000 | 1.5148 | 1.4776 | −0.037 |
| 4000 | 1.4695 | 1.4418 | −0.028 |
| 5000 | 1.4373 | 1.4186 | −0.019 |

**Learning-rate sweep** (600 steps): GPT-2 + Muon 1.9308 / 1.8571 / 1.8305 / 1.8359; Grove ultrafast+ 1.7395 / 1.6691 / 1.6419 / 1.6458 at lr 1e-3 / 2e-3 / 4e-3 / 8e-3. Both picked 4e-3, an interior point.

## Reading

- **Grove leads at every checkpoint and finishes 0.022 bpb ahead,** about 10× the seed-to-seed spread. Grove's own spread is tiny (sd 0.0005).
- **The lead still narrows during training** (−0.117 at 1k, −0.019 at 5k), but far more slowly than before. Earlier versions were overtaken at about step 3,500.
- **What this does not yet show:**
  - **Equal wall-clock:** Grove takes about 1.3–1.5× longer per run.
  - **A win over a modern Llama-style transformer.**
  - **A win at larger scale.** These are the next tests.
