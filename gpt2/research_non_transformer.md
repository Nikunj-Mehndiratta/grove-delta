# Non-transformer and sub-quadratic language models: what closes the gap

Research notes for Grove-Delta (gdelta/gpt2). Compiled 2026-12-03.

## Our setup

Grove-Delta is a byte-level model with no attention. It has hashed byte n-gram embeddings, a minGRU byte encoder, word-boundary patches, a gated delta-rule core that runs once per patch, and a minGRU byte decoder. Measured result: at 30M parameters on 0.5B OpenWebText GPT-2 tokens, it ends about 0.2 bits/byte behind a same-size GPT-2. The gap closes fast in the first 25% of training, then stays constant. The GPT-2 arm reads GPT-2 BPE through tiktoken (gpt2/README.md, line 15), so the comparison is byte versus BPE as well as recurrent versus attention. Two additions are new: an exact in-context match model, and an LSH-hashed slot memory in the core (4096 slots, top-16 read).

## How this was verified

- **Verified (full text):** facts were read from the arXiv HTML full text. This covers BLT, Memory Layers at Scale, MambaByte, SpaceByte, Gated DeltaNet, H-Net, AU-Net, Lester et al., Repeat After Me, In-Context Language Learning, Zoology, Titans, the Meta hybrid study, Griffin, xLSTM (Table 1 only), Mega, Megalodon, Memory Mosaics, Mamba, TTT, RWKV-7, Log-Linear Attention, RetNet, Jamba, Sparse Delta Memory, FwPKM, HOLA and Kiruluta et al.
- **Abstract-level:** title, authors, date and abstract claims were checked through the arXiv API, but the tables were not read. These entries are tagged **[abstract only]**.
- **[unverified]:** anything I could not confirm from a primary source.
- **n/r:** the paper does not report that item.
- Numbers are copied from the papers. Settings differ from paper to paper (tokenizer, data, eval split), so compare numbers within a paper, not across papers.

---

## Part 1. Meta (FAIR / AI at Meta) work

### 1.1 MEGA: Moving Average Equipped Gated Attention
- **Paper:** Ma, Zhou, Kong, He, Gui, Neubig, May, Zettlemoyer. USC, CMU, SJTU and Meta AI. 2022 (ICLR 2023). https://arxiv.org/abs/2209.10655
- **Mechanism:** a multi-dimensional damped EMA (h=16 for language modelling) feeds a single-head gated attention (GAU-like). Mega-chunk splits the sequence into fixed chunks for linear cost, and the EMA carries context across chunk boundaries. This is attention-based.
- **Headline:**
  - WikiText-103: 18.07 ppl at 252M, versus 18.30 for Transformer-XL (257M).
  - enwik8: 1.02 bpc at 39M, versus 1.06 for Transformer-XL (41M).
  - LRA average: 88.21, versus 59.24 for a Transformer.
  - About 9x faster inference than a Transformer on WT-103 (48k tok/s).
- **(a) Recall:** n/r.
- **(b) Data efficiency:** n/r.
- **(c) Bytes:** enwik8 is a character-level result: 1.02 bpc at 39M.
- **(d) Speed:** Mega-chunk runs at 5.5x Transformer speed with 0.13x the memory on LRA Text 4K.

### 1.2 Megalodon
- **Paper:** Ma, Yang, Xiong, Chen, Yu, Zhang, May, Zettlemoyer, Levy, Zhou. Meta, USC, CMU, UCSD. 2024. https://arxiv.org/abs/2404.08801
- **Mechanism:** Mega plus complex EMA (CEMA), timestep normalization, normalized attention, and a pre-norm two-hop residual. Softmax attention runs within 4096-token chunks. It is still attention-based, but chunk-local.
- **Headline (7B, 2T tokens, same data as Llama2):**
  - Training loss is 1.70, versus 1.75 for Llama2-7B and 1.67 for Llama2-13B.
  - MMLU 49.8 versus 45.3.
  - At about 252M: WikiText-103 17.23 ppl, versus 18.30 for Transformer-XL and 18.07 for Mega.
- **(a) Recall:** n/r. Long-context: NarrativeQA 23.9 versus 18.8 for Llama2-7B-4K.
- **(b) Data efficiency:** this is the closest published analogue to our curve, with the opposite sign. Megalodon is slightly worse than Llama2 in the first quarter of training (under about 500B tokens), then has lower NLL for the rest. The authors attribute the early deficit mainly to raising the RoPE base from 10k to 100k.
- **(c) Bytes:** n/r. The paper has no enwik8 result.
- **(d) Speed:** 6% slower than Llama2 at 4K context, and 32% faster at 32K.

### 1.3 Large Memory Layers with Product Keys
- **Paper:** Lample, Sablayrolles, Ranzato, Denoyer, Jégou. Facebook AI Research. NeurIPS 2019. https://arxiv.org/abs/1907.05242
- **Mechanism:** a trainable key-value memory that replaces an FFN. The query is split into two halves, each half is scored against √N sub-keys, and the top-k of the product set gives exact nearest-neighbour search over N keys. Up to about 1B extra parameters at negligible compute.
- **Headline (abstract):** on up to 30B words, a 12-layer model with memory beats a 24-layer baseline transformer and is about twice as fast at inference. Per-table numbers were not read.
- **(a) Recall:** this is parametric memory (facts learned in training), not in-context memory.
- **(b), (c):** n/r.
- **(d) Speed:** about 2x faster inference than the deeper baseline of equal quality.

### 1.4 Memory Layers at Scale
- **Paper:** Berges, Oğuz, Haziza, Yih, Zettlemoyer, Ghosh. Meta FAIR. 2024. https://arxiv.org/abs/2412.09764
- **Mechanism:** product-key memory ("Memory+").
  - 2^10 half-keys give about 1M values by default, up to 64M keys and 128B memory parameters.
  - The key dimension is half the model dimension.
  - The output has an input-dependent SiLU gate. QK-norm is used for small models.
  - One memory pool is shared by 3 layers that replace FFNs.
- **Headline:**
  - At a 134M base (937M total with memory): NQ 3.16 versus 0.91, TriviaQA 18.77 versus 7.7.
  - At 1.3B: NQ 13.68 versus 7.76 for dense, 8.14 for MoE and 12.33 for PEER.
  - At an 8B base, 1T tokens: MMLU 63.04 versus 59.68 for dense.
- **(a) Recall:** gains are for factual (parametric) recall, not in-context recall.
- **(b) Data efficiency:** gains are larger at 200B tokens than at 1T tokens at 8B (MMLU 50.14 versus 41.35). The authors read this as faster fact learning, but it rests on only two checkpoints.
- **(c) Bytes:** n/r.
- **(d) Speed:** memory layers are bound by memory bandwidth. A custom kernel is about 6x faster than PyTorch EmbeddingBag.
- **Ablation:** about 3 memory layers is best. More layers hurt because they remove dense FFN capacity.

### 1.5 Continual Learning via Sparse Memory Finetuning
- **Paper:** Lin, Zettlemoyer, Ghosh, Yih, Markosyan, Berges, et al. Meta FAIR. 2025. https://arxiv.org/abs/2510.15103 **[abstract only]**
- **Mechanism:** finetune only the memory-layer slots that new data activates highly relative to pretraining usage.
- **Headline:** NaturalQuestions F1 drops 89% after full finetuning, 71% with LoRA, and 11% with sparse memory finetuning, for the same new-knowledge gain.
- **(a)-(d):** n/r. Relevant to our Grove-CM continual-learning work rather than to the recall gap.

### 1.6 Byte Latent Transformer (BLT)
- **Paper:** Pagnoni, Pasunuru, Rodriguez, Nguyen, Muller, Li, Zhou, Yu, Weston, Zettlemoyer, Ghosh, Lewis, Holtzman, Iyer. Meta FAIR. 2024. https://arxiv.org/abs/2412.09871
- **Mechanism:**
  - A small byte LM's next-byte entropy sets dynamic patch boundaries.
  - The local encoder has byte embeddings plus **hashed byte n-gram embeddings (n=3..8, rolling polynomial hash)**, with cross-attention pooling bytes into patches.
  - A large latent transformer runs once per patch.
  - The local decoder cross-attends from bytes to patches.
- **Headline:** the first FLOP-controlled byte-versus-BPE scaling study, up to 8B parameters and 4T bytes.
  - BLT-Entropy at 8B averages 61.1, versus 60.0 for Llama 3 (1T tokens). It wins 4 of 7 tasks.
  - At fixed inference cost, BLT overtakes BPE beyond about 2.5x the compute-optimal budget.
- **Hash n-gram ablation (1B, 100B bytes):**
  - Training-distribution bpb is 0.850 without n-gram embeddings and 0.826 with them (n=3..8, 400K entries per n).
  - Wikipedia improves from 0.892 to 0.831, and GitHub from 0.506 to 0.478.
  - Smaller n contributes most. The table size per n matters most. Returns diminish past about 300K entries per n.
- **Patching:** space (word-boundary) patching is a close second to entropy patching, and both beat fixed strides. At 8B, the space-patched model averages 58.0 at 6.1 bytes/patch, versus 61.1 for entropy patching at 4.5 bytes/patch.
- **(a) Recall:** n/r.
- **(b) Data efficiency:** BLT matches BPE at compute-optimal budgets and pulls ahead only at larger budgets with larger patches.
- **(c) Bytes:**
  - CUTE character tasks: 54.1 versus 27.5 for Llama 3.
  - Noisy HellaSwag: 64.3 versus 56.9.
- **(d) Speed:** up to about 50% fewer inference FLOPs at patch size 8.

### 1.7 MEGABYTE (background)
- **Paper:** Yu, Simig, Flaherty, Aghajanyan, Zettlemoyer, Lewis. Meta AI. 2023. https://arxiv.org/abs/2305.07185 **[abstract only]**
- **Mechanism:** fixed-size byte patches, with a global transformer across patches and a local transformer within each patch.
- **Headline:** byte-level models become competitive with subword models on long-context language modelling. In MambaByte's and SpaceByte's tables it is the weakest patched baseline.

### 1.8 From Bytes to Ideas: Autoregressive U-Nets (AU-Net)
- **Paper:** Videau, Youbi Idrissi, Leite, Schoenauer, Teytaud, Lopez-Paz. Meta FAIR, INRIA, INSA. 2025. https://arxiv.org/abs/2506.14761
- **Mechanism:** reads raw bytes and pools them at **word boundaries defined by a regex on spaces and punctuation**, then into 2-word and 4-word units. Pooling selects the vector at each split position. Deeper stages predict further ahead, and multi-linear upsampling feeds back down through skip connections. Attention is used at each stage.
- **Headline (1B, 370B tokens, DCLM):**
  - HellaSwag 72.9 for AU-Net-3 and 73.7 for AU-Net-4, versus 70.2 for BPE.
  - MMLU 31.7 for AU-Net-4 versus 27.0.
  - At 8B (200B tokens): HellaSwag 79.1 versus 77.2.
  - GSM8K and MMLU still trail BPE at 1e22 FLOPs in the scaling runs.
- **(a) Recall:** n/r.
- **(b) Data efficiency:** gains on MMLU and GSM8K "start later". The authors say deeper hierarchies need more data, and call this preliminary.
- **(c) Bytes:** this is the closest Meta design to our word-boundary patching. Shallow hierarchies tie BPE. It fails on languages without spaces (Chinese MMLU 28.0 versus 33.0).
- **(d) Speed:** throughput comparable to BPE (225k versus 210k bytes/s per GPU for AU-Net-2).

### 1.9 Memory Mosaics and Memory Mosaics at scale
- **Papers:**
  - Zhang, Nolte, Sadhukhan, Chen, Bottou. FAIR (Meta), NYU, CMU. 2024 (ICLR 2025). https://arxiv.org/abs/2405.06394
  - Zhang, Bottou. 2025, NeurIPS 2025 oral. https://arxiv.org/abs/2507.03285 **[abstract only]**
- **Mechanism:** networks of associative memories read by Gaussian kernel regression (attention-like). Keys are leaky averages of past inputs, values "peek" one step ahead, there is no positional encoding, and persistent memories replace FFNs.
- **Headline:**
  - GPT-2-small scale on BabiStories: matches a transformer in-distribution and is better out of distribution after about 50 tokens. Better on RegBench in-context learning.
  - v2 at 10B parameters and 1T tokens: matches transformers on training knowledge, and beats a transformer trained on 8T tokens on new-task in-context learning (abstract).
- **(a) Recall:** strong in-context learning. The memory is kernel attention over past keys, so this is attention-like.
- **(b) Data efficiency:** the 1T-versus-8T claim is a data-efficiency claim for in-context learning only.
- **(c), (d):** n/r.

### 1.10 Hybrid Architectures for Language Models: Systematic Analysis and Design Insights
- **Paper:** Bae, Acun, Lin, Habeeb, Kim, Luo, et al. Meta FAIR / Meta. 2025. https://arxiv.org/abs/2510.04800
- **Mechanism:** a controlled comparison at 100M to 3B parameters on 60B tokens. It compares inter-layer (sequential) and intra-layer (parallel heads) Transformer+Mamba-2 hybrids.
- **Headline (1B, 60B tokens; DCLM loss and few-shot average):**

  | Model | DCLM loss | Few-shot avg |
  |---|---|---|
  | Pure Transformer | 2.750 | 52.0 |
  | Pure Mamba | 2.758 | 52.3 |
  | 1:1 inter-layer hybrid | 2.725 | 54.0 |
  | Intra-layer hybrid | 2.728 | 54.7 |

  - Transformer blocks placed at the front hurt. Middle placement is best.
- **(a) Recall:** pure Mamba and sliding-window attention fail needle-in-a-haystack outside the local window. Hybrids retain retrieval to about 1.5x the training length.
- **(b) Data efficiency:** compute-optimal Transformers favour about 20 tokens per parameter. Mamba favours larger models with less data, and hybrids fall in between. In other words, the recurrent model is the less data-hungry one per parameter at the optimum.
- **(c) Bytes:** n/r.
- **(d) Speed:** Mamba uses about 18% fewer FLOPs per sample at 1B and 8K context. Its cache is about 95% smaller.

### 1.11 Sparse Delta Memory (SDM), 2026
- **Paper:** Cabannes, Mazaré, Auzina, Le Pendeven, Szilvasy, Douze, et al. Meta FAIR (some authors also Inria/ENS, Tübingen). 2026. https://arxiv.org/abs/2607.07386
- **Mechanism:** Gated DeltaNet where the dense k·vᵀ state is replaced by **sparse reads and writes to a large explicit memory, addressed by product keys**.
  - Each head's key is split in two, and the outer sum scores N slots.
  - Top-W=64 slots are written and top-R=64 slots are read, with softmax-normalized weights.
  - Delta-rule updates are applied to the selected slots.
  - Learning the initial memory state turns it into parametric memory as well.
- **Headline (iso-FLOP and iso-parameter versus GDN):**

  | Scale | Val NLL (SDM / GDN / full attention) | RULER (SDM / GDN / full attention) |
  |---|---|---|
  | 1.4B | 2.654 / 2.683 / n/r | 31.4 / 20.1 / 32.6 |
  | 8B | 2.253 / 2.298 / 2.285 | 50.3 / 34.3 / 61.3 |

  - Dense multi-key retrieval stays weak: at 8B, RULER multikey-2 is 14.7 for SDM versus 58.0 for full attention.
- **(a) Recall:** large recall gains over GDN on single-key and simple multi-key retrieval. The largest is RULER multikey-1 at 1.4B: 35.0 versus 13.6.
- **(b) Data efficiency:** the training-loss power law fits with R²=0.999 and beats GDN at every one of 13 levels (257M to 8B).
- **(c) Bytes:** n/r.
- **(d) Speed:** 16% training overhead over GDN at 8B for a state about 4,000x larger. Faster than full attention beyond about 32k tokens in decode.
- **Relevance:** this is the closest published design to our LSH slot memory. The key differences are learned product-key addressing (not fixed random projections), 64 reads and 64 writes (not 16 reads and 1 write), and delta-rule (erase-then-write) slot updates.

### 1.12 Other Meta-lineage memory work
- **Grave, Joulin, Usunier. "Improving Neural Language Models with a Continuous Cache."** FAIR. 2016. https://arxiv.org/abs/1612.04426 **[abstract only]**
  - Stores past hidden states and retrieves them by dot product with the current state, interpolated with the LM (a neural cache model).
  - This is the direct ancestor of our match model plus logit bonus.
- **Khandelwal, Levy, Jurafsky, Zettlemoyer, Lewis. "Generalization through Memorization: Nearest Neighbor Language Models" (kNN-LM).** Facebook AI / Stanford. 2019. https://arxiv.org/abs/1911.00172 **[abstract only]**
  - Interpolates the LM with kNN over a datastore of (context embedding, next token) pairs.
  - WikiText-103 reaches 15.79 ppl, 2.9 better, with no extra training.
  - Most helpful on rare patterns.

---

## Part 2. Other recurrent, state-space and linear-attention models

### 2.1 Mamba
- **Paper:** Gu, Dao. CMU / Princeton. 2023. https://arxiv.org/abs/2312.00752
- **Mechanism:** a selective SSM. The step size and the B and C matrices are input-dependent, computed with a hardware-aware parallel scan. No attention and no MLP.
- **Headline:**
  - The first attention-free model to match Transformer++ in Chinchilla scaling on the Pile (125M to 1.3B). Exact values are in a figure only.
  - Mamba-1.4B averages 59.7 versus 55.2 for Pythia-1.4B (300B tokens).
  - Mamba-2.8B averages 63.3 versus 61.7 for Pythia-6.9B.
- **(a) Recall:**
  - Induction heads: trained at length 256, solved up to 2^20 (about 4000x extrapolation).
  - Selective copying: 99.8%.
  - See Repeat After Me and Zoology for the real-text recall gap.
- **(b) Data efficiency:** n/r.
- **(c) Bytes:** no byte-level text in the paper. See MambaByte.
- **(d) Speed:** 4-5x the inference throughput of Transformers.

### 2.2 Mamba-2 (Transformers are SSMs)
- **Paper:** Dao, Gu. 2024. https://arxiv.org/abs/2405.21060 **[abstract only]**
- **Mechanism:** state space duality, with a scalar-times-identity decay that allows a matmul-friendly chunked algorithm. Larger states.
- **Headline:** a 2-8x faster core layer than Mamba, competitive with Transformers.
- **(a) Recall:** see the NVIDIA 8B study in 2.15.

### 2.3 Mamba-3
- **Paper:** Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, Gu, et al. CMU / Princeton / Together. ICLR 2026. https://arxiv.org/abs/2603.15569 **[abstract only]**
- **Mechanism:** exponential-trapezoidal discretization, a complex-valued state (for state tracking), and MIMO (multi-input multi-output) heads.
- **Headline:** at 1.5B, +0.6 points average downstream over Gated DeltaNet, and +1.8 for the MIMO variant. Matches Mamba-2 perplexity with half the state size.
- **(a) Recall:** gains on retrieval tasks are claimed. Numbers were not read.

### 2.4 RWKV-7 "Goose" (latest RWKV with a paper)
- **Paper:** Peng, Zhang, Goldstein, Alcaide, Du, Hou, et al. RWKV Project / EleutherAI and others. 2025. https://arxiv.org/abs/2503.14456
- **Mechanism:** a generalized delta rule. It has a vector-valued data-dependent decay, a vector "in-context learning rate", separate removal and replacement keys, and a diagonal-plus-rank-1 transition.
- **Headline:**
  - The 2.9B model (5.6T tokens) averages 71.5 on English versus 71.4 for Qwen2.5-3B (18T tokens).
  - The 0.1B model averages 50.5 versus 51.0 for SmolLM2-135M.
- **(a) Recall:** MQAR at a WKV state of 8192 values: 72.93% at 256 key-value pairs, which the paper estimates as about 0.547 bits per state dimension. Above 99% at model dimension 512.
- **(b) Data efficiency:** matches 3B state of the art with about 3x fewer tokens. That is a cross-model comparison, not a controlled one.
- **(c) Bytes:** n/r.
- **(d) Speed:** the kernel takes 7.9 ms forward at 16k, versus 33.9 ms for FlashAttention-3.
- **RWKV-8 / "ROSA" (Rapid/RWKV Online Suffix Automaton):** described only by BlinkDL outside arXiv; I found no primary paper **[unverified]**. Reportedly it is an exact suffix-match retrieval block, which is conceptually the same as our match model.
  - The related verified paper is ROSA-Tuning (Zheng et al., 2026, https://arxiv.org/abs/2602.02499) **[abstract only]**. It adds CPU suffix-automaton retrieval to a windowed-attention Qwen3-1.7B and gets close to global attention on LongBench.

### 2.5 RetNet
- **Paper:** Sun, Dong, Huang, Ma, Xia, Xue, Wang, Wei. Microsoft Research / Tsinghua. 2023. https://arxiv.org/abs/2307.08621
- **Mechanism:** retention, a linear attention with a fixed per-head exponential decay γ, an xPos-like rotation and a swish gate. It has parallel, recurrent and chunkwise forms.
- **Headline:**
  - The authors say it outperforms the Transformer above about 2B (sizes 1.3B, 2.7B and 6.7B, 100B tokens).
  - At 6.7B: zero-shot average 69.51 versus 66.07.
  - At about 200M: in-domain ppl 26.05, versus 30.92 for RWKV, 29.97 for H3, 32.08 for Hyena and 40.24 for a linear transformer.
- **(a) Recall:** n/r. Gated DeltaNet's table later shows RetNet behind Transformer++ (Wiki ppl 19.08 versus 18.53 at 1.3B).
- **(b) Data efficiency:** n/r.
- **(c) Bytes:** n/r.
- **(d) Speed:** 8.4x faster decoding and 70% less memory at 6.7B with 8k context.

### 2.6 xLSTM
- **Paper:** Beck, Pöppel, Spanring, Auer, Prudnikova, Kopp, Klambauer, Brandstetter, Hochreiter. NXAI / JKU Linz. 2024. https://arxiv.org/abs/2405.04517
- **Mechanism:** exponential gating with a normalizer state. sLSTM has scalar memory with memory mixing and is not parallel. mLSTM has a matrix memory with a covariance (outer-product) update and is parallel.
- **Headline (15B SlimPajama tokens, about 400M; validation ppl):**
  - xLSTM[1:0] 13.43, xLSTM[7:1] 13.48.
  - Mamba 13.70, Llama 14.25, GPT-3 14.26, RWKV-6 15.03.
  - Per-size and 300B-token numbers are in figures only **[not read]**.
- **(a) Recall:** "xLSTM[1:1] performs best among all non-Transformer models" on MQAR. Llama remains the gold standard. Exact numbers are in a figure **[not read]**.
- **(b), (c):** n/r.
- **(d) Speed:** sLSTM is less than 2x slower than mLSTM.

### 2.7 Griffin, Hawk and RecurrentGemma
- **Papers:**
  - De, Smith, Fernando, Botev, Cristian-Muraru, Gu, et al. Google DeepMind. 2024. https://arxiv.org/abs/2402.19427
  - Botev et al. Google DeepMind. 2024. https://arxiv.org/abs/2404.07839 **[abstract only]**
- **Mechanism:** the RG-LRU is a diagonal gated linear recurrence whose gates do not depend on the previous state. Hawk is pure RG-LRU. Griffin interleaves RG-LRU with local (sliding-window) MQA attention, window 1024.
- **Headline:**
  - At 300B tokens, Hawk-3B averages 59.5 and the MQA Transformer-3B 59.0. Griffin-7B averages 65.8 versus 65.3 for Llama-2-7B (2T tokens).
  - In scaling (100M to 7B), Hawk's held-out loss is slightly above the Transformer's, and the gap narrows with compute. Griffin is lowest at every budget.
  - RecurrentGemma (2B and 9B) is comparable to Gemma on fewer tokens.
- **(a) Recall:**
  - All three solve selective copying, but **Hawk learns it noticeably more slowly; one local-attention layer (Griffin) nearly matches Transformer learning speed.**
  - Phonebook lookup: Hawk fails as the phonebook grows. Griffin is perfect up to its window.
  - Induction heads: Hawk extrapolates perfectly, and the Transformer does not.
- **(b) Data efficiency:** Griffin matches Llama-2 with about 6-7x fewer tokens. That is cross-model, not controlled.
- **(c) Bytes:** n/r.
- **(d) Speed:** higher maximum decoding throughput than MQA, thanks to the smaller cache.

### 2.8 DeltaNet (parallelized)
- **Paper:** Yang, Wang, Zhang, Shen, Kim. MIT / MIT-IBM. NeurIPS 2024. https://arxiv.org/abs/2406.06484 **[abstract only]**
- **Mechanism:** a linear transformer with the delta rule, S ← S(I − βkkᵀ) + βvkᵀ. It is parallelized with compact Householder (WY) products.
- **Headline:** 1.3B on 100B tokens beats Mamba and GLA in ppl and zero-shot. Hybrids with SWA every other layer, or with 2 global attention layers, beat strong transformers.
- **(a) Recall:** the delta rule is more effective at associative recall than additive linear attention. See the S-NIAH numbers in 2.9.

### 2.9 Gated DeltaNet
- **Paper:** Yang, Kautz, Hatamizadeh. NVIDIA / MIT. ICLR 2025. https://arxiv.org/abs/2412.06464
- **Mechanism:** S_t = α_t·S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ. The gate α gives fast erasure, and the delta rule gives targeted overwrite. This is the core we use.
- **Headline (1.3B, 100B FineWeb-Edu tokens; the paper's table may mix 400M and 1.3B rows):**

  | Model | Wiki ppl | LAMBADA ppl | Avg acc |
  |---|---|---|---|
  | Transformer++ | 18.53 | 18.32 | 52.25 |
  | Mamba2 | 16.56 | 12.56 | 54.89 |
  | DeltaNet | 17.71 | 16.88 | 52.14 |
  | Gated DeltaNet | 16.42 | 12.17 | 55.32 |
  | H1 hybrid (+SWA) | 16.07 | n/r | 56.40 |

- **(a) Recall:**
  - Recall-intensive real tasks (2K truncation): Transformer++ 37.0, Gated DeltaNet 30.6, Mamba2 29.8, DeltaNet 26.2, H1 39.0, H2 40.1.
  - **The pure recurrent model beats the transformer on perplexity but loses about 6 points on recall. A hybrid with SWA recovers it.**
  - S-NIAH-2 at 8K: Gated DeltaNet 29.6.
- **(b) Data efficiency:** n/r.
- **(c) Bytes:** n/r.
- **(d) Speed:** about the same throughput as DeltaNet, 2-3K tok/s below Mamba2.

### 2.10 DeltaProduct, MesaNet and ATLAS (delta-rule successors)
- **DeltaProduct.** Siems, Carstensen, Zela, Hutter, Pontil, Grazzi. 2025. https://arxiv.org/abs/2502.10297 **[abstract only]**
  - Takes n_h delta-rule steps per token, giving a diagonal-plus-rank-n_h transition.
  - Beats DeltaNet in state tracking and language modelling, with better length extrapolation.
- **MesaNet.** von Oswald, Scherrer, Kobayashi, Versari, Yang, et al. Google / ETH. 2025. https://arxiv.org/abs/2506.05233 **[abstract only]**
  - Solves the in-context regression to optimality each step with conjugate gradient.
  - Lower ppl than previous RNNs up to the 1B scale, especially on long-context tasks. Costs more inference FLOPs.
- **ATLAS.** Behrouz et al. Google. 2025. https://arxiv.org/abs/2505.23735 **[abstract only]**
  - Memory optimized over a window of past tokens rather than only the last one.
  - Claims to beat Transformers and linear RNNs on LM and recall tasks, and +80% on BABILong at 10M context.

### 2.11 Titans
- **Paper:** Behrouz, Zhong, Mirrokni. Google Research. 2024/2025. https://arxiv.org/abs/2501.00663
- **Mechanism:** the long-term memory is an MLP trained at test time. "Surprise" is the gradient of ||M(k)−v||², with momentum and a data-dependent weight-decay forget gate. The variants are MAC, MAG and MAL; LMM is memory alone, with no attention.
- **Headline (Wiki ppl / avg acc):**

  | Model | 340M, 15B tokens | 760M, 30B tokens |
  |---|---|---|
  | Transformer++ | 31.52 / 42.92 | 25.21 / 48.69 |
  | Gated DeltaNet | 27.01 / 45.42 | 21.18 / 49.69 |
  | Titans LMM (attention-free) | 26.18 / 46.17 | 20.04 / 51.56 |
  | Titans MAG (hybrid) | 25.07 / 47.54 | 18.61 / n/r |

- **(a) Recall:**
  - S-NIAH pass-key at 16K: Titans LMM 96.2, MAC 98.4, TTT 88.4, DeltaNet 71.4, Mamba2 5.4.
  - **At 340M and 15B tokens, recurrent models already beat Transformer++ on perplexity in this setup.**
- **(b) Data efficiency:** n/r beyond the fixed token budgets.
- **(c) Bytes:** n/r.
- **(d) Speed:** LMM trains slightly slower than Mamba2 and GDN.

### 2.12 TTT layers (Learning to Learn at Test Time)
- **Paper:** Sun, Li, Dalal, Xu, Vikram, Zhang, et al. Stanford / UCSD / UC Berkeley / Meta (some authors). 2024. https://arxiv.org/abs/2407.04620
- **Mechanism:** the hidden state is a model (linear or MLP), updated by a gradient step on a self-supervised reconstruction loss. Mini-batch TTT uses b=16.
- **Headline (125M to 1.3B, Pile):**
  - TTT-Linear is about even with Mamba at 2k context and better at 8k.
  - At 125M, the ablation path goes from linear attention at 15.91 ppl to TTT-Linear at 11.09.
  - Per-size values are in figures only.
- **(a) Recall:** n/r. On Books, ppl keeps falling with context through 32k, while Mamba plateaus after 16k.
- **(b), (c):** n/r.
- **(d) Speed:** 0.27 s per iteration versus 0.30 s for the Transformer at 2k on TPU v5e.

### 2.13 Log-Linear Attention
- **Paper:** Guo, Yang, Goel, Xing, Dao, Kim. MIT / CMU / Princeton. 2025. https://arxiv.org/abs/2506.04761
- **Mechanism:** a Fenwick-tree set of O(log T) recurrent states. Each state covers a power-of-two-sized bucket of the past, and readouts are weighted per level by input-dependent λ. It can be applied to Mamba-2 or Gated DeltaNet. There is no token-level softmax.
- **Headline (about 800M, 50B tokens, 16K sequences; Wiki ppl):**
  - Transformer 21.56.
  - Gated DeltaNet 21.73, log-linear Gated DeltaNet 21.45.
  - Mamba-2 22.44, log-linear Mamba-2 22.11.
- **(a) Recall:**
  - MQAR at dimension 32: GDN 79.0, log-linear GDN 84.4, Transformer ≥99.
  - MK-NIAH-1 at 4K: GDN 23.0, log-linear GDN 49.4.
  - The authors say "a significant gap to Transformers remains".
- **(b), (c):** n/r.
- **(d) Speed:** beats FlashAttention-2 beyond 8K.

### 2.14 GLA, GSA and MoM (linear attention with gates or slots)
- **GLA.** Yang, Wang, Shen, Panda, Kim. 2023. https://arxiv.org/abs/2312.06635 **[abstract only]**
  - Data-dependent gated linear attention with FlashLinearAttention kernels.
  - Competitive with a LLaMA Transformer at moderate scale.
- **Gated Slot Attention.** Zhang, Yang, et al. 2024. https://arxiv.org/abs/2409.07146 **[abstract only]**
  - Bounded memory slots: two GLA passes linked by a softmax over slots.
  - Better in-context recall at a compact state size.
- **MoM: Mixture-of-Memories.** Du, Sun, Lan, Hu, Cheng. 2025. https://arxiv.org/abs/2502.13685 **[abstract only]**
  - A router sends tokens to one of several independent memory states, which reduces interference.
  - Claims recall comparable to Transformers. This is the closest "routed slots" analogue to our hashed-slot write.

### 2.15 Empirical Study of Mamba-based LMs (NVIDIA)
- **Paper:** Waleffe, Byeon, Riach, Norick, Korthikanti, Dao, et al. NVIDIA. 2024. https://arxiv.org/abs/2406.07887 **[abstract only]**
- **Headline:**
  - At 8B and up to 3.5T tokens, pure Mamba and Mamba-2 match or beat Transformers on many tasks but lag on copying and in-context learning (5-shot MMLU, Phonebook).
  - A hybrid of 43% Mamba-2, 7% attention and 50% MLP beats the Transformer on all 12 tasks (+2.65 average), with up to 8x faster generation.

---

## Part 3. The recall gap: diagnosis papers

### 3.1 Zoology: Measuring and Improving Recall in Efficient Language Models
- **Paper:** Arora, Eyuboglu, Timalsina, Johnson, Poli, Zou, Rudra, Ré. Stanford / Buffalo. 2023 (ICLR 2024). https://arxiv.org/abs/2312.04927
- **Setup:** 17 models at 70M, 160M (labelled 125M/150M in places) and 360M, on 10B Pile tokens.
- **Headline:**
  - The gated-convolution gap to attention is +2.14, +0.59 and +0.35 ppl at 70M, 160M and 360M.
  - **82% of the gap comes from "associative recall hits"**: tokens that complete a bigram already seen in context, which are only 6.4% of tokens.
  - On that slice, a 70M attention model scores 2.41 ppl, beating a 1.4B Hyena at 3.43.
  - At 360M on the slice: attention 1.98 versus about 3.8 for Hyena and RWKV.
- **(a) Recall:**
  - Introduces MQAR. Gated convolutions need model dimension at least linear in sequence length to solve it, while attention needs constant dimension.
  - Hybrids with **input-dependent sparse attention** close the gap (97.4% per the abstract).
  - In the body, programmatic selection (attend only to positions whose token appeared earlier) closes about 85% of the AR-slice gap at 360M. Learned top-k selection with k=256 closes about 72%.
  - Three attention layers are enough (6-10% of layers).
- **(b) Data efficiency:** n/r. Synthetic tasks report the best accuracy over learning rates.
- **(c), (d):** n/r.

### 3.2 Based: Simple linear attention language models balance the recall-throughput tradeoff
- **Paper:** Arora, Eyuboglu, Zhang, Timalsina, Alberti, Zinsley, Zou, Rudra, Ré. Stanford. 2024 (ICML 2024). https://arxiv.org/abs/2402.18668 **[abstract only]**
- **Mechanism:** Taylor-feature linear attention plus small sliding-window attention plus short convolutions. State size is a dial on the recall-memory Pareto frontier.
- **Headline:** up to 1.3B, Based matches Mamba ppl and is +6.22 points on recall-intensive tasks. Generation throughput is 24x FlashAttention-2.
- **(a) Recall:** recall is governed by state size. This is the key tradeoff.

### 3.3 Just Read Twice (JRT)
- **Paper:** Arora, Timalsina, Singhal, Spector, Eyuboglu, Zhao, et al. Stanford. 2024. https://arxiv.org/abs/2407.05483 **[abstract only]**
- **Mechanism:** recall difficulty reduces to set disjointness, and data order matters for a recurrent model. JRT-Prompt repeats the context. JRT-RNN uses a non-causal prefix linear attention.
- **Headline:**
  - JRT-Prompt gives +11.0 ± 1.3 points across 16 recurrent LMs.
  - JRT-RNN reaches 99% of Transformer quality at 360M/30B tokens and 96% at 1.3B/50B tokens.
- **Relevance:** applies to prompting and encoders. It is not applicable to causal pretraining loss.

### 3.4 Repeat After Me: Transformers are Better than State Space Models at Copying
- **Paper:** Jelassi, Brandfonbrener, Kakade, Malach. Harvard / Kempner. 2024 (ICML 2024). https://arxiv.org/abs/2402.01032
- **Mechanism (theory):** a 2-layer transformer can copy strings of exponential length. Any fixed-state "generalized SSM" cannot copy strings longer than its state allows.
- **Headline:**
  - With about 160M models, **transformers need about 100x fewer samples than the best GSSM to learn copying** (strings up to 300). Mamba needs about 10x more data at length ≤30.
  - Mamba generalizes from length 50 to longer strings poorly. A transformer with Hard-ALiBi generalizes almost perfectly to 1000.
  - Pretrained: Pythia-410M beats Mamba-2.8B on phonebook lookup with 70 or more entries. Exact values are in figures.
- **(a) Recall:** the trained transformer behaves like a **hash-based n-gram lookup**: find the last occurrence of the current n-gram and output the next token. Its accuracy matches a perfect 5-gram model and drops when 5-grams are duplicated. **This is the mechanism our exact match model implements directly.**
- **(b) Data efficiency:** the 100x sample-efficiency gap for copying is the strongest published learning-curve evidence.
- **(c), (d):** n/r.

### 3.5 RNNs are not Transformers (Yet)
- **Paper:** Wen, Dang, Lyu. Tsinghua / Princeton. 2024. https://arxiv.org/abs/2402.18510 **[abstract only]**
- **Headline (theory):**
  - RNNs cannot perfectly retrieve from context, even with chain of thought.
  - Adding retrieval (RAG) or a **single transformer layer** closes the representational gap.

### 3.6 In-Context Language Learning: Architectures and Algorithms (n-gram heads)
- **Paper:** Akyürek, Wang, Kim, Andreas. MIT. 2024 (ICML 2024). https://arxiv.org/abs/2401.12973
- **Mechanism:** an "n-gram head" is a static, non-learned attention pattern. Position i attends uniformly to every earlier position j whose preceding n tokens exactly match the n tokens before i. The output is a learned linear map of the token's own state plus a learned linear map of the attended states. It can be served from a trie, with no stored prefix and no QK attention.
- **Headline:**
  - 340M on SlimPajama, inserting NGH(1,2,3) at layer 1 and the second-to-last layer:
    - RetNet: 16.55 to 15.86 ppl (−4.2%).
    - GLA: 15.65 to 15.24 (−2.6%).
    - Llama Transformer: 16.96 to 15.82 (−6.7%).
  - Higher n helps more than 1-gram heads alone.
  - On the regular-language in-context task, NGH(1,2) brings RetNet and GLA to Transformer level, and NGH(1,2,3) slightly exceeds it.
- **(a) Recall:** this is the most direct evidence that **exact-match retrieval wired into a recurrent model improves real LM perplexity at small scale**.
- **(b) Data efficiency:** transformers are "significantly more data efficient" on in-context language learning.
- **(c), (d):** n/r.

### 3.7 Understanding the Skill Gap in Recurrent LMs (Gather-and-Aggregate), and Retrieval-Aware Distillation
- **Papers:**
  - Bick, Xing, Gu. CMU / MBZUAI. ICML 2025. https://arxiv.org/abs/2504.18574 **[abstract only]**
  - Bick, Xing, Gu. 2026. https://arxiv.org/abs/2602.11374 **[abstract only]**
- **Headline:**
  - Retrieval runs through a few "Gather" and "Aggregate" heads in both Transformers and SSMs. SSM versions give smooth rather than sharp patterns.
  - Swapping one SSM head for attention boosts retrieval.
  - **Keeping only 2% of attention heads (10 in a 1B model) recovers over 95% of teacher retrieval**, and the SSM state can then shrink 8x.

### 3.8 Beyond State Capacity: Why Retrieval Breaks in Mamba
- **Paper:** Yarden, Ben-Artzy, Schwartz. Hebrew University. 2026. https://arxiv.org/abs/2610.19709 **[abstract only]**
- **Headline:** Mamba fails even when the query comes before the context. The relevance signal reaches the gates only several layers deeper than the retrieval-critical layers, so the problem is not only state capacity.

### 3.9 Stuffed Mamba
- **Paper:** Chen, Zhang, Hu, Han, Liu, Sun. Tsinghua. 2024. https://arxiv.org/abs/2410.07145 **[abstract only]**
- **Headline:** if training contexts are too short for the state size, the model never learns to forget. The minimum training length scales linearly with state size.

### 3.10 Mechanistic Design and Scaling of Hybrid Architectures (MAD)
- **Paper:** Poli, Thomas, Nguyen, Ponnusamy, Deiseroth, Kersting, et al. Together / Stanford / Aleph Alpha. 2024. https://arxiv.org/abs/2403.17844 **[abstract only]**
- **Headline:** over 500 models from 70M to 7B. Small synthetic tasks (recall, compression) predict compute-optimal perplexity. Striped hybrids beat Transformer++, Hyena and Mamba.

---

## Part 4. Recall mechanisms added to recurrent models (2025-2026)

These are the most design-relevant newer papers. All are abstract-level unless marked.

- **HOLA: A Hippocampus for Linear Attention.** Cui. 2026. https://arxiv.org/abs/2607.02303 (full text read)
  - Keeps a GDN state plus a bounded exact KV cache: 64 entries kept by largest delta-rule residual β‖e‖, plus the current 256-token chunk.
  - At 340M, 15B SlimPajama tokens: Wiki ppl 22.92 versus 27.32 for GDN and 26.88 for Transformer++.
  - SWDE 35.9 versus 29.0 for GDN. FDA 20.1 versus 46.1 for Transformer++, so exact extraction is still far behind.
  - Single seed.
  - **Attention-like:** softmax over about 321 cached tokens.
- **Fast-weight Product Key Memory (FwPKM).** Zhao, Jones. Sakana AI. 2026. https://arxiv.org/abs/2601.00671 (full text read)
  - Mechanism:
    - A PKM with 512² slots, top-8 read.
    - Values and keys are updated by chunk-level gradient steps on a gated MSE "rewrite" loss, at training and test time.
    - The value target is the next token's value (lookahead).
    - **Inverse-distance scoring replaced dot products, which caused collapse.** An addressing-entropy loss balances slot usage.
  - Setting: a 112M GDN/attention backbone. FwPKM significantly lowers ppl on long-context data (bar charts only). NIAH generalizes from 4K training to 128K.
  - It slows training 2.8x without custom kernels (54 versus 19 samples/s).
  - **Attention-free option:** PKM read is a top-k softmax over slots, not over tokens.
- **Raven: sparse memory routing.** Afzal, Bick, Xing, Cevher, Gu. 2026. https://arxiv.org/abs/2607.25357
  - Fixed memory slots. Each step decays and updates only a routed subset.
  - Beats SSMs and SWA on long-context recall, and extrapolates 16x.
- **RAM-Net.** Xiao, Li, Dong, Xing. 2026. https://arxiv.org/abs/2602.11958
  - The state is an array of slots, and an address decoder maps keys and queries to sparse slot addresses.
  - Lowest ppl among recurrent baselines, while touching 8x fewer state elements than Mamba2.
- **Memory Caching.** Behrouz, Li, Deng, Zhong, Razaviyayn, Mirrokni. Google. 2026. https://arxiv.org/abs/2602.24281
  - Caches checkpoints of the RNN state so memory grows with length.
  - Narrows the recall gap, but Transformers stay best.
- **DART.** Qian et al. 2026. https://arxiv.org/abs/2608.02032
  - Attention over Mamba-2 chunk-state memories.
  - Much better associative recall than Mamba-2, with a 75% cache saving versus attention.
- **Canon layers (Physics of LMs 4.1).** Allen-Zhu. Meta FAIR at the time [affiliation not re-verified]. NeurIPS 2025. https://arxiv.org/abs/2512.17351
  - Short learned weighted sums over neighbouring tokens (a causal short convolution) inserted throughout the network.
  - Lifts linear attention to rival Mamba2 and GDN, and doubles reasoning depth in synthetic tasks.
  - **Cheap and attention-free.**
- **A Systematic Analysis of Hybrid Linear Attention.** Wang, Zhu, et al. 2025. https://arxiv.org/abs/2507.06457
  - 72 models at 340M (20B tokens) and 1.3B (100B tokens).
  - Language modelling is flat across linear:full ratios, but recall improves sharply below 3:1.
  - Recommends GDN or HGRN-2 at 3:1 to 6:1.
- **Kimi Linear.** Kimi Team. 2025. https://arxiv.org/abs/2510.26692
  - KDA (Gated DeltaNet with channel-wise gates) in a 3:1 hybrid with MLA, 48B total / 3B active parameters.
  - Beats full MLA with the same recipe, with 75% less KV cache and 6x decoding throughput at 1M.
- **Hymba.** NVIDIA. 2024. https://arxiv.org/abs/2411.13676
  - Attention and SSM heads in parallel, plus meta tokens.
  - The 1.5B model beats Llama-3.2-3B by +1.32 average.
- **Parametric sparse memory relatives:** UltraMem (https://arxiv.org/abs/2411.12364), PEER, the "Mixture of a Million Experts" with product-key experts (https://arxiv.org/abs/2407.04153), Memorizing Transformers (approximate kNN over past KV, https://arxiv.org/abs/2203.08913), Sparse Access Memory (Rae et al. 2016, sparse reads and writes with approximate NN, https://arxiv.org/abs/1610.09027), and Reformer (LSH attention, https://arxiv.org/abs/2001.04451). All **[abstract only]**.
- **Kiruluta, Raju, Burity. "Breaking Quadratic Barriers: A Non-Attention LLM for Ultra-Long Context Horizons."** UC Berkeley School of Information. 2025. https://arxiv.org/abs/2506.01963 (full text read)
  - Mechanism: S4-style SSM blocks, multi-resolution dilated convolutions, a GRU "recurrent supervisor" across chunks, and a retrieval external memory. The memory stores one mean-pooled embedding per chunk, retrieves top-k by approximate NN ("such as FAISS"), averages the hits and fuses them through a tanh gate.
  - Claimed results (about 120M): WikiText-103 18.7 ppl and enwik8 1.04 bpc, versus GPT-2 Small at 20.5 ppl and 1.10 bpc.
  - **Weak evidence:** training tokens are never stated. The paper does not say which baselines were trained and which were quoted from the literature. Several baseline ranges look like quoted literature values, and ablations, seeds and long-context results have no numbers.
  - Relevance: chunk-level ANN memory is a coarser cousin of our slot memory. I would not rely on its numbers.

---

## Part 5. Byte-level modelling

### 5.1 MambaByte
- **Paper:** Wang, Gangavarapu, Yan, Rush. Cornell. 2024 (COLM 2024). https://arxiv.org/abs/2401.13660
- **Mechanism:** a plain Mamba on raw bytes with no patching. Speculative decoding uses subword drafting and byte-level verification.
- **Headline (bpb at matched compute):**

  | Model | PG19 | Stories | Books | ArXiv | Code |
  |---|---|---|---|---|---|
  | MambaByte-353M (30B bytes) | 0.930 | 0.908 | 0.966 | 0.663 | 0.396 |
  | MegaByte-758M+262M (80B bytes) | 1.000 | 0.978 | 1.007 | 0.678 | 0.411 |
  | Byte Transformer-320M | 1.057 | 1.064 | 1.097 | 0.816 | 0.575 |

  - MambaByte-972M (150B bytes) reaches 33.0 word ppl on PG19, versus 33.9 for subword Mamba-1.03B and 36.4 for MegaByte-1.3B (400B bytes).
- **(a) Recall:** no systematic test.
- **(b) Data efficiency:**
  - At a fixed parameter budget, it reaches the byte Transformer's loss with under 1/3 of the compute.
  - **Subword Mamba reaches near-optimal performance about 2.2x faster than MambaByte.** Bytes cost data efficiency.
- **(c) Bytes:** a pure recurrent model on bytes beats patched byte transformers.
- **(d) Speed:** 29 s versus 93-265 s for MegaByte to generate 8192 bytes. Speculative decoding gives 2.6x more.

### 5.2 SpaceByte
- **Paper:** Slagle. Rice University. 2024 (NeurIPS 2024). https://arxiv.org/abs/2404.14408
- **Mechanism:** a byte transformer with local (windowed) blocks. Large global blocks run only after "spacelike" bytes (not a letter, digit or UTF-8 continuation byte). These are word-boundary patches, as in our design.
- **Headline (bpb at 10^19 FLOPs):**

  | Model | PG-19 | arXiv | GitHub |
  |---|---|---|---|
  | SpaceByte | 1.009 | 0.748 | 0.500 |
  | Subword Transformer (SentencePiece) | 0.989 | 0.768 | 0.508 |
  | Subword Transformer (GPT-2 BPE) | 1.013 | 0.796 | 0.554 |
  | MegaByte | 1.083 | 0.822 | 0.570 |
  | Byte Transformer | 1.138 | 0.909 | 0.655 |
  | SpaceByte, fixed patches | 1.112 | 0.804 | 0.552 |

- **(a) Recall:** n/r.
- **(b) Data efficiency:** suggests SpaceByte improves faster than subword models as compute grows.
- **(c) Bytes:** **word-boundary patching roughly matches a GPT-2-BPE transformer at matched compute.** A plain byte transformer is about 0.12 bpb worse than BPE on PG-19. Fails on Chinese.
- **(d) Speed:** variable patch spacing complicates batched sampling.

### 5.3 H-Net: Dynamic Chunking for End-to-End Hierarchical Sequence Modeling
- **Paper:** Hwang, Wang, Gu. CMU / Cartesia. 2025. https://arxiv.org/abs/2507.07955
- **Mechanism:**
  - Byte encoder and decoder of about 4 Mamba-2 layers each.
  - A routing module puts a boundary where the cosine similarity of adjacent states is low.
  - EMA smoothing, a ratio loss (target about 6 bytes per chunk) and a transformer main network.
- **Headline (FineWeb-Edu, FLOP-matched to GPT-3 XL; bpb / downstream average):**
  - BPE Transformer: 0.730 / 55.5.
  - H-Net 1-stage: 0.728 / 56.2.
  - H-Net 2-stage: 0.715 / 58.2.
  - **H-Net with space-based chunking: 0.726 / 57.1.**
  - SpaceByte++: 0.733 / 56.1.
- **(a) Recall:** n/r.
- **(b) Data efficiency:**
  - **At XL, the byte models cross the BPE Transformer only after about 200B bytes (space chunking), 100B (1-stage) and 30B (2-stage).** Before that they are behind.
  - DNA: 3.6x data efficiency.
- **(c) Bytes:**
  - **Encoder and decoder ablation: performance improves monotonically with more Mamba layers (M4-M4 best, pure transformer T2-T2 worst).** Recurrent byte encoders and decoders are the right choice.
  - The learned 1-stage chunker mostly lands on whitespace anyway.
- **(d) Speed:** n/r here.
- **Robustness:** perturbed-HellaSwag score 42.8 versus 22.2 for the Transformer at XL.

### 5.4 Training LLMs over Neurally Compressed Text
- **Paper:** Lester, Lee, Alemi, Pennington, Roberts, Sohl-Dickstein, Constant. Google DeepMind / Anthropic. 2024. https://arxiv.org/abs/2404.03626
- **Mechanism:** compress C4 with a 33M byte LM (M1) plus arithmetic coding, then train an LM (M2) on the compressed tokens. Equal-Info Windows reset the coder every fixed number of bits (16 bits, giving a 65k vocabulary).
- **Headline:**
  - **Plain AC-compressed text is unlearnable**: M2 predicts uniformly at every scale (25M to about 2B). A bit-level model gets a cross-entropy of 0.693, which is chance.
  - **GZip text is learnable but poor**: worse bpb than even the 33M M1.
  - EqualInfoAC[16 bits, v=65k] beats the byte baseline at all sizes. At the largest size it reaches 0.94 bpb versus 0.87 for SentencePiece, with 23% fewer FLOPs per byte.
  - At 25M: 1.287 bpb (byte-matched).
- **Why learning fails:** the model would have to simulate M1 plus high-precision coder state, and the same bits mean different text in different places.
- **Relevance:** heavy pre-compression destroys learnability. Keep raw bytes or a stable segmentation. This does not argue against hashed n-gram features, which are local and stable.

### 5.5 Other byte-level papers, 2025-2026
- **HAT / "T-Free".** Aleph Alpha. 2026. https://arxiv.org/abs/2603.15953 **[abstract only]**
  - A byte encoder pools into word embeddings for a transformer backbone, and the decoder cross-attends back to bytes. Scaled to 70B.
- **ByteFlow Net.** Deng et al. 2026. https://arxiv.org/abs/2603.03583 **[abstract only]**
  - Compression-rate-driven learned segmentation. Claims to beat BPE and earlier byte models.
- **The Efficiency Gap in Byte Modeling.** Lee et al. 2026. https://arxiv.org/abs/2605.12928 **[abstract only]**
  - Compute-matched scaling. The byte penalty is moderate for autoregressive models and larger for masked diffusion.
- **Decoupling the Benefits of Subword Tokenization via Byte-level Simulation.** Gigant, Peng, Quesnelle. Nous Research. 2026. https://arxiv.org/abs/2604.27263 **[abstract only]**
  - The subword advantage comes mainly from training throughput (more text per step) and from **subword boundaries as a prior**.

---

## Part 6. Hybrids (for the trade-off column)

- **Jamba.** Lieber et al. AI21. 2024. https://arxiv.org/abs/2403.19887 (full text read)
  - Attention:Mamba 1:7 plus MoE.
  - At 1.3B/250B tokens, **pure Mamba fails the in-context format**: IMDB 48.8 versus 84.1 for attention and 90.9 for the hybrid.
  - Induction heads appear in the hybrid's few attention layers. No positional encoding is needed.
  - 3x the throughput of Mixtral at 128K.
- **Samba.** Ren, Liu, Lu, Shen, Liang, Chen. Microsoft. 2024. https://arxiv.org/abs/2406.07522 **[abstract only]**
  - Layer-wise Mamba plus SWA, at 3.8B and 3.2T tokens.
  - Perfect passkey retrieval to 256K after 4K finetuning. 3.73x throughput at 128K prompts.
- Also see Griffin (2.7), Gated DeltaNet-H1/H2 (2.9), the Meta hybrid study (1.10), Zoology (3.1), Based (3.2), HOLA (Part 4) and retrieval-aware distillation (3.7).

---

## Part 7. Synthesis

### What the evidence says about our curve
1. **A constant residual gap after early training matches the recall literature.**
   - Zoology attributes about 82% of the attention-versus-recurrent perplexity gap at 70M-360M to the 6.4% of tokens that repeat an in-context bigram.
   - Repeat After Me and the in-context language learning paper show transformers learn copying and in-context lookup with 10-100x fewer samples.
   - Fixed-state models also have a capacity ceiling: dimension must scale with sequence length (Zoology), and minimum training length scales with state size (Stuffed Mamba). Extra data does not remove that ceiling, so a plateaued gap is the expected signature.
   - **Action:** split our validation bpb gap into "in-context repeat" bytes (the next byte is predicted by an earlier exact match of the last n bytes) and other bytes, as Zoology does. If most of the 0.2 bpb sits in the repeat slice, the match model and slot memory are the right lever. If not, look at the byte pipeline.
2. **Part of our gap is probably byte-versus-BPE, not recurrence.**
   - At 340M-1.3B, token-level recurrent cores (GDN, Titans LMM, Mamba2) beat Transformer++ on perplexity in the same papers: Titans at 340M/15B, GDN at 1.3B/100B.
   - Byte models start behind BPE and cross over late. In H-Net at 1.3B, the crossover comes after 30-200B bytes. MambaByte says subword Mamba converges about 2.2x faster.
   - Our 0.5B GPT-2 tokens is roughly 2B bytes (assuming about 4-4.5 bytes per token; not measured here), deep in the early regime where byte models trail.
   - **Action:** add a control arm: the same Grove-Delta core on GPT-2 BPE, or GPT-2 on bytes with the same patches. That separates the core effect from the byte/patch effect.

### Mechanisms ranked by small-scale evidence (10M-200M if available, otherwise the nearest)

| # | Mechanism | Best small-scale evidence | Attention-free? | Trade-off |
|---|---|---|---|---|
| 1 | **Exact n-gram match / n-gram heads** (our match model) | NGH: −2.6% (GLA), −4.2% (RetNet), −6.7% (Llama) ppl at 340M. Copying in trained transformers behaves like 5-gram lookup. Zoology's programmatic selection of repeated tokens closes about 85% of the recall-slice gap at 360M | **Yes.** Static exact matching, no learned QK. Served by a hash table, trie or suffix automaton | Unbounded index, growing with context, but O(1) lookup. Only exact repeats, no fuzzy matches. Benefits shrink when the match is ambiguous: use several orders plus the match length as features |
| 2 | **Gated delta rule core** (we already have it) | 340M/15B: GDN 27.0 versus Transformer++ 31.5 Wiki ppl. Recall tasks −6 points versus Transformer++ at 1.3B | Yes | Fixed state, so a recall ceiling |
| 3 | **Sparse slot memory with learned addressing** (our LSH slots) | SDM (Meta 2026): beats GDN iso-FLOP from 257M to 8B; RULER +11 at 1.4B. RAM-Net, Raven and MoM (slot routing) beat recurrent baselines. FwPKM helps from 112M | **Yes.** Softmax over k slots, not tokens | Learned product keys beat fixed random hashing in all published versions. Needs slot-balance losses (FwPKM entropy loss) and non-dot-product scoring to avoid collapse. Sparse kernels are needed for speed (FwPKM 2.8x slower without them; SDM 16% overhead with them) |
| 4 | **Hashed n-gram input embeddings** (we have them) | BLT: 0.850 to 0.826 bpb at 1B/100B bytes. Small n matters most. About 300-500K entries per n | Yes | Memory only |
| 5 | **Recurrent (Mamba-type) byte encoder and decoder + word-boundary patches** | H-Net: more Mamba layers in the encoder and decoder is monotonically better. Space chunking is within 0.01 bpb of learned chunking. SpaceByte and AU-Net match BPE at matched compute | Yes for encoder and decoder | Space patching costs a little versus entropy or learned chunking (BLT 8B: 58.0 versus 61.1 average) |
| 6 | **Short convolutions (Canon layers)** | 1.3B/100B tokens plus synthetics: lifts linear attention to Mamba2/GDN level | Yes | Almost free |
| 7 | **Multi-scale states (log-linear)** | 800M/50B tokens: GDN MQAR 79 to 84, MK-NIAH 23 to 49 | Yes (no token softmax) | O(log T) states. Bespoke kernels |
| 8 | **Test-time-trained deep memory (Titans LMM, TTT, ATLAS, MesaNet)** | 340M: Titans LMM 26.2 versus GDN 27.0 Wiki ppl. S-NIAH 96% at 16K | Yes | Slower training. Gains over GDN are modest at small scale |
| 9 | **Bounded exact cache (HOLA)** | 340M: 22.9 versus 27.3 (GDN) and 26.9 (Transformer++) Wiki ppl | **No, attention-like.** Softmax over about 321 tokens | Small fixed cache (64 entries plus a chunk) chosen by delta residual. Very cheap, but it is attention |
| 10 | **Sliding-window or sparse attention hybrids** (Griffin, Based, GDN-H1, Samba) | GDN-H1 beats Transformer++ on recall at 1.3B. Griffin's one local-attention layer makes copying learn as fast as a transformer | **No.** Attention-like | Window bounds the cache. Recall is exact only inside the window |
| 11 | **A few global attention heads** (Jamba 1:7, Zoology 3 layers, 2% of heads) | Recovers over 95% of retrieval | **No** | KV cache grows with context. Violates our no-transformer-core rule unless kept as an optional outer module |

### Bottom line for an attention-free design
- The strongest attention-free evidence for closing the in-context recall gap at small scale is **(1) exact n-gram matching wired into the network**, which is what we added. The second strongest is **(3) sparse, content-addressed slot memory with learned addressing and delta-rule slot writes**. SDM from Meta FAIR, July 2026, is the closest published design to ours.
- Neither mechanism has published evidence of fully matching attention on dense multi-key extraction: SDM multikey-2 is 14.7 versus 58.0, and HOLA's FDA is 20.1 versus 46.1.
- Everything that fully closes the gap at small scale (Zoology sparse attention, GDN-H1, HOLA, Griffin) keeps some token-level softmax over a bounded or input-selected set. That is the trade-off to state explicitly if we ever relax the attention-free rule.

---

## References

Meta (FAIR / AI at Meta) and Meta-affiliated
1. Ma et al. Mega: Moving Average Equipped Gated Attention. 2022. arXiv:2209.10655
2. Ma et al. Megalodon: Efficient LLM Pretraining and Inference with Unlimited Context Length. 2024. arXiv:2404.08801
3. Lample et al. Large Memory Layers with Product Keys. NeurIPS 2019. arXiv:1907.05242
4. Berges et al. Memory Layers at Scale. 2024. arXiv:2412.09764
5. Lin et al. Continual Learning via Sparse Memory Finetuning. 2025. arXiv:2510.15103
6. Pagnoni et al. Byte Latent Transformer: Patches Scale Better Than Tokens. 2024. arXiv:2412.09871
7. Yu et al. MEGABYTE. 2023. arXiv:2305.07185
8. Videau et al. From Bytes to Ideas: Language Modeling with Autoregressive U-Nets. 2025. arXiv:2506.14761
9. Zhang et al. Memory Mosaics. 2024. arXiv:2405.06394
10. Zhang, Bottou. Memory Mosaics at scale. 2025. arXiv:2507.03285
11. Bae et al. Hybrid Architectures for Language Models: Systematic Analysis and Design Insights. 2025. arXiv:2510.04800
12. Cabannes et al. Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity. 2026. arXiv:2607.07386
13. Grave, Joulin, Usunier. Improving Neural Language Models with a Continuous Cache. 2016. arXiv:1612.04426
14. Khandelwal et al. Generalization through Memorization: Nearest Neighbor Language Models. 2019. arXiv:1911.00172
15. Allen-Zhu. Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers. 2025. arXiv:2512.17351

Recurrent, SSM and linear attention
16. Gu, Dao. Mamba. 2023. arXiv:2312.00752
17. Dao, Gu. Transformers are SSMs (Mamba-2). 2024. arXiv:2405.21060
18. Lahoti et al. Mamba-3. 2026. arXiv:2603.15569
19. Peng et al. RWKV-7 "Goose". 2025. arXiv:2503.14456
20. Zheng et al. ROSA-Tuning: Enhancing Long-Context Modeling via Suffix Matching. 2026. arXiv:2602.02499
21. Sun et al. Retentive Network. 2023. arXiv:2307.08621
22. Beck et al. xLSTM. 2024. arXiv:2405.04517
23. De et al. Griffin. 2024. arXiv:2402.19427
24. Botev et al. RecurrentGemma. 2024. arXiv:2404.07839
25. Yang et al. Parallelizing Linear Transformers with the Delta Rule over Sequence Length (DeltaNet). 2024. arXiv:2406.06484
26. Yang, Kautz, Hatamizadeh. Gated Delta Networks. 2024. arXiv:2412.06464
27. Siems et al. DeltaProduct. 2025. arXiv:2502.10297
28. von Oswald et al. MesaNet. 2025. arXiv:2506.05233
29. Behrouz et al. ATLAS. 2025. arXiv:2505.23735
30. Behrouz, Zhong, Mirrokni. Titans: Learning to Memorize at Test Time. 2024. arXiv:2501.00663
31. Sun et al. Learning to (Learn at Test Time): RNNs with Expressive Hidden States. 2024. arXiv:2407.04620
32. Guo et al. Log-Linear Attention. 2025. arXiv:2506.04761
33. Yang et al. Gated Linear Attention Transformers. 2023. arXiv:2312.06635
34. Zhang et al. Gated Slot Attention. 2024. arXiv:2409.07146
35. Du et al. MoM: Linear Sequence Modeling with Mixture-of-Memories. 2025. arXiv:2502.13685
36. Waleffe et al. An Empirical Study of Mamba-based Language Models. 2024. arXiv:2406.07887
37. Kimi Team. Kimi Linear. 2025. arXiv:2510.26692

Recall diagnosis
38. Arora et al. Zoology. 2023. arXiv:2312.04927
39. Arora et al. Simple linear attention language models balance the recall-throughput tradeoff (Based). 2024. arXiv:2402.18668
40. Arora et al. Just read twice. 2024. arXiv:2407.05483
41. Jelassi et al. Repeat After Me: Transformers are Better than State Space Models at Copying. 2024. arXiv:2402.01032
42. Wen, Dang, Lyu. RNNs are not Transformers (Yet). 2024. arXiv:2402.18510
43. Akyürek et al. In-Context Language Learning: Architectures and Algorithms. 2024. arXiv:2401.12973
44. Bick, Xing, Gu. Understanding the Skill Gap in Recurrent Language Models (Gather-and-Aggregate). 2025. arXiv:2504.18574
45. Bick, Xing, Gu. Retrieval-Aware Distillation for Transformer-SSM Hybrids. 2026. arXiv:2602.11374
46. Yarden et al. Beyond State Capacity: Why Retrieval Breaks in Mamba. 2026. arXiv:2610.19709
47. Chen et al. Stuffed Mamba. 2024. arXiv:2410.07145
48. Poli et al. Mechanistic Design and Scaling of Hybrid Architectures. 2024. arXiv:2403.17844

Recall add-ons (2025-2026)
49. Cui. A Hippocampus for Linear Attention (HOLA). 2026. arXiv:2607.02303
50. Zhao, Jones. Fast-weight Product Key Memory. 2026. arXiv:2601.00671
51. Afzal et al. Raven: High-Recall Sequence Modeling with Sparse Memory Routing. 2026. arXiv:2607.25357
52. Xiao et al. RAM-Net. 2026. arXiv:2602.11958
53. Behrouz et al. Memory Caching: RNNs with Growing Memory. 2026. arXiv:2602.24281
54. Qian et al. DART. 2026. arXiv:2608.02032
55. Wang et al. A Systematic Analysis of Hybrid Linear Attention. 2025. arXiv:2507.06457
56. Dong et al. Hymba. 2024. arXiv:2411.13676
57. Kiruluta, Raju, Burity. Breaking Quadratic Barriers: A Non-Attention LLM for Ultra-Long Context Horizons. 2025. arXiv:2506.01963
58. Huang et al. Ultra-Sparse Memory Network. 2024. arXiv:2411.12364
59. He. Mixture of A Million Experts. 2024. arXiv:2407.04153
60. Wu et al. Memorizing Transformers. 2022. arXiv:2203.08913
61. Rae et al. Scaling Memory-Augmented Neural Networks with Sparse Reads and Writes. 2016. arXiv:1610.09027
62. Kitaev et al. Reformer. 2020. arXiv:2001.04451

Byte-level and hybrids
63. Wang et al. MambaByte. 2024. arXiv:2401.13660
64. Slagle. SpaceByte. 2024. arXiv:2404.14408
65. Hwang, Wang, Gu. Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (H-Net). 2025. arXiv:2507.07955
66. Lester et al. Training LLMs over Neurally Compressed Text. 2024. arXiv:2404.03626
67. Aleph Alpha. A Family of LLMs Liberated from Static Vocabularies (HAT). 2026. arXiv:2603.15953
68. Deng et al. ByteFlow. 2026. arXiv:2603.03583
69. Lee et al. The Efficiency Gap in Byte Modeling. 2026. arXiv:2605.12928
70. Gigant, Peng, Quesnelle. Decoupling the Benefits of Subword Tokenization via Byte-level Simulation. 2026. arXiv:2604.27263
71. Lieber et al. Jamba. 2024. arXiv:2403.19887
72. Ren et al. Samba. 2024. arXiv:2406.07522
