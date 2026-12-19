# Grove-Delta: an attention-free byte language model vs GPT-2, on identical data

Grove-Delta is a byte-level language model with no attention:
- hashed byte n-gram embeddings and a minGRU byte encoder;
- patches that end at word boundaries;
- a gated delta-rule core (Gated DeltaNet-style) that runs once per patch;
- a minGRU byte decoder.

This repository tests it against GPT-2 under a strictly fair protocol:
- the same OpenWebText tokens, in the same seeded order;
- the same number of training steps and the same recipe;
- dense parameters at or below GPT-2's;
- the same precision and GPU type;
- every arm scored in bits per byte on the same held-out text.

Everything here ran on free Kaggle T4 GPUs.

## Latest: new Grove ahead of GPT-2 and a Llama-style transformer (updated 19 December 2026)

A new version of Grove against GPT-2 trained with Muon, at equal total parameters, data and steps (held-out bits per byte, lower is better):

| Size | GPT-2 + Muon | New Grove | Seeds (GPT-2 / Grove) |
|---|---|---|---|
| 16M | 1.4370 | **1.3621** | 3 / 3 |
| 32M | 1.3681 | **1.3019** | 3 / 3 |

Grove is also ahead of a Llama-style transformer (rotary positions, SwiGLU, RMSNorm, Muon, its own learning-rate sweep, same budget and data), 3 seeds each:

| Size | Llama-style + Muon | New Grove | Grove's lead |
|---|---|---|---|
| 16M | 1.4013 | **1.3621** | −0.039 |
| 32M | 1.3366 | **1.3019** | −0.035 |

Grove is slower to train: about 3.6× as long as GPT-2 at 32M. Its code is not published yet. Results, a short explanation and limits: [RESULTS_2026-12-16.md](RESULTS_2026-12-16.md).

## Earlier results

**Size ladder, 0.5B OpenWebText tokens per arm** (`gpt2/results_ladder_session2.md`):

| Arm | Size | Non-embedding params | OWT val bpb | WikiText-103 bpb | T4 hours |
|---|---|---|---|---|---|
| A GPT-2 (nanoGPT recipe) | 16M | 3.1M | **1.655** | 2.014 | 2.4 |
| B Grove-Delta | 30M | 30.2M | 1.744 | 2.120 | 17.8 |
| G B + 3D grid memory | 30M | 30.2M | 1.745 | 2.121 | 17.6 |

**Paired learning curve at 30M** (training bpb on the same batches):

| Step | 80 | 180 | 240 | 400 | 560 | 920 |
|---|---|---|---|---|---|---|
| Gap, Grove-Delta − GPT-2 | 1.31 | 0.31 | 0.20 | 0.19 | 0.20 | 0.21 |

The gap closes in the first quarter of training, then stays flat. This falsifies the hypothesis that the recurrent model keeps catching up within a run. The learned vector memories (arms M and G) gave no gain.

**Rung 1, 8M on TinyStories** (`rung1_tinystories/analysis.md`): held-out bpb was 0.533 for the transformer and 0.601 for Grove-Delta. At equal data, Grove-Delta roughly caught up on this easier text.

## Current work: closing the recall gap without attention

The flat gap looks like an in-context recall limit: a fixed-size recurrent state cannot copy arbitrary earlier text the way attention can. The literature review (`gpt2/research_non_transformer.md`) points the same way. In progress:

- **Arm K, recall layer** (`gpt2/recall.py`): an exact in-context match model in the PAQ / context-mixing style. For orders 4–32 it finds the most recent earlier occurrence of the last n bytes and takes the byte that followed. Learned gates read it at the byte decoder, and a learned logit bonus is added to the proposed byte. There are no query-key products, and an untrained K computes exactly the base model.
- **Arm P, sparse slot memory** (`gpt2/slots.py`): K plus a hashed slot memory in the patch core. Each read is a softmax over at most 16 retrieved entries, so its cost does not grow with context length.
- **`breakdown`** (`gpt2/pipeline.py`): bits per GPT-2 token for each arm, split into copyable / seen-earlier / new tokens and word-start / inside positions, with each class's share of the gap.
- **Local CPU sim** (`gpt2/sim.py`): the same protocol scaled down to enwik8 and about 1M parameters, with several seeds. It is used to screen ideas before spending GPU time.
- **Learning-curve prediction** (`gpt2/curves.py`): backtested on the measured curves. An arm's gap to GPT-2 measured at 60% of a run predicts its final gap within about 0.015 bpb.

## Layout

```
gdelta/model.py        Grove-Delta (arms B, C), the gated delta rule, the Transformer used in rung 1
gdelta/fast.py         GPU fast paths (fused minGRU scan, sort-free pooling, chunked delta rule)
gdelta/run.py          rung 1 (8M, TinyStories) runner
gpt2/models.py         GPT-2 (nanoGPT architecture), size ladder, arm constructors, speed options
gpt2/pipeline.py       data prep (identical tokens/bytes), training, evaluation, calibration, FLOPs, summary, breakdown
gpt2/memory.py         arms M and G (vector memories with a versioned journal)
gpt2/recall.py         arm K (recall layer)        gpt2/slots.py   arm P (slot memory)
gpt2/spacebyte.py      arm S (SpaceByte baseline)  gpt2/sim.py     CPU sim       gpt2/curves.py  curve prediction
gpt2/build_kaggle.py   builds the Kaggle notebooks (code embedded; T4 x2, resumable across sessions)
gpt2/paper/            paper draft (main.tex, PDF)
```

Tests (CPU): `python -m gpt2.smoke`, `python -m gpt2.test_recall`, `python -m gpt2.test_slots`, `python -m gpt2.test_memory`, `python -m gpt2.test_spacebyte`, all run from the repository root. The optional counters arm C needs the Grove-CM dump engine, which is not included here.

## Status

This is research in progress. The first versions of Grove-Delta lost to GPT-2 at matched size and data ("Earlier results" above). Later versions are ahead at 16M, but the published one loses that lead at 32M. The new version is ahead at 16M and 32M (3 seeds each), against GPT-2 and against a Llama-style transformer. Larger sizes and equal training time have not been tested.
