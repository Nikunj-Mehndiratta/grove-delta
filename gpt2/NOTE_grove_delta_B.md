# Technical note: Grove-Delta, arm B (and how Grove-CM fits in)

Source: `gdelta/gdelta/model.py` (class `GroveDelta`, `counters=False`), sizes in `gdelta/gpt2/models.py`.

## 1. What it is

Grove-Delta B is an **attention-free, byte-level** language model. It predicts the next byte (256 classes) and runs in time linear in the input length. It has three stages:

1. a **byte encoder** that runs once per byte;
2. a **patch core**, a gated delta-rule recurrence that runs once per word-like patch;
3. a **byte decoder** that runs once per byte.

The design follows hierarchical byte models (SpaceByte, Meta's BLT), but with every attention block replaced by recurrences.

```
bytes x_1..x_T
  │  embedding(256 x d)  +  hashed byte n-grams (orders 3-6)          per byte
  ▼
  minGRU encoder (1 layer, residual)                                  per byte
  │  patch ends: space / newline, or 8 bytes since the last end
  ▼  take the encoder state at each patch's last byte  ──►  P patch vectors (P ≈ T/5)
  gated delta-rule core: L blocks of [Gated DeltaNet mixer + SwiGLU]  per patch
  ▼  each byte receives the state of the last patch that ended at or before it
  byte embedding + projected patch state  →  2 minGRU decoder layers  per byte
  ▼
  RMSNorm → Linear(d, 256) → next-byte distribution
```

## 2. Components

**Byte input.**
- `e_t = Emb(x_t) + HashNgram(x_{≤t})`, where Emb is 256 × d.
- `HashNgram` (BLT-style) has 4 tables, one each for orders n = 3, 4, 5, 6. Each table has 65,536 rows of 64 numbers.
- For each order, a rolling hash of the last n bytes picks a row. The four rows are summed and projected 64 → d.
- This gives the model cheap local spelling context before any recurrence.

**Encoder.** `enc_t = e_t + W·minGRU(e)_t`, where minGRU (Feng et al. 2024) is:
- `h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ g(h̃_t)`;
- `z_t = σ(k_t)`, with `[k_t, h̃_t] = W_in e_t` and `g(x) = x + 0.5` for x ≥ 0, `σ(x)` otherwise;
- computed as a parallel log-space scan, or on the GPU by flash-linear-attention's fused HGRN kernel.

**Patching.**
- A patch ends at a space or newline byte, or after 8 bytes without one, so roughly one patch per word (about 5 bytes on web text).
- The patch vector is the encoder state at the patch's last byte. Because that state has seen all earlier bytes, pooling is causal.

**Patch core: L Gated DeltaNet blocks** (Yang et al., ICLR 2025). Per block, with pre-RMSNorm `u = RMSNorm(h)`:
- `q, k, v = SiLU(ShortConv_4(W_qkv u))`: a causal depthwise convolution with kernel 4 on each path.
- q and k are split into H heads of size d_h = d/H and L2-normalised (q is also scaled by d_h^−1/2).
- Per head and step, a log-decay `g_t = −exp(A) · softplus(a_t + b_dt) ≤ 0` and a write strength `β_t = σ(b_t)`. Both a and b come from a small linear projection of u.
- **The gated delta rule.** Each head keeps a matrix state `S ∈ R^{d_h × d_h}`:

  ```
  S ← exp(g_t) · S                              (forget)
  S ← S + k_t (β_t (v_t − Sᵀk_t))ᵀ               (delta-rule write: replace the value stored under key k_t)
  o_t = Sᵀ q_t                                   (read)
  ```

  This is a fast-weight associative memory. The write corrects the value stored under k_t instead of piling a new one on top, which is what separates it from linear attention.
- Output: `h ← h + W_o( RMSNorm_head(o) ⊙ SiLU(W_gate u) )`, then `h ← h + SwiGLU(RMSNorm(h))`, with hidden width about 8d/3.
- On the GPU the recurrence runs as flash-linear-attention's chunked kernel, checked against the plain recurrence at startup (forward error about 7e-4, gradient error about 1e-3 on a T4).

**Byte decoder.**
- Byte t receives `c_t`, the core output of the last patch that ended at or before t. A patch's state depends only on bytes up to its end, so nothing leaks from the future.
- `z_t = e_t + W_ctx c_t`, then 2 residual pre-norm minGRU layers, then `RMSNorm → Linear(d, 256)`.

**Loss.** Cross-entropy on the next byte, reported in bits per byte.

## 3. Sizes used in the GPT-2 ladder

| Rung | d | Core layers | Heads (d_h) | Dense params | Hashed table entries | GPT-2 arm (total) |
|---|---|---|---|---|---|---|
| 16m | 256 | 17 | 2 (128) | 15.53M | 16.8M | 16.29M |
| 30m | 384 | 15 | 3 (128) | 30.29M | 16.8M | 30.33M |
| 124m | 768 | 15 | 6 (128) | 120.52M | 16.8M | 124.37M |

**Accounting caveat.** The ladder matched dense parameters only. GPT-2's count includes its token table; Grove's excludes its 16.8M hashed-table entries, so at 30M Grove had about 47M parameters in total against GPT-2's 30M. This favours Grove. Future runs match on totals (the CPU sim already does).

**Compute.**
- Forward FLOPs per text byte at 124M: 57.0M for Grove-Delta, 56.3M for GPT-2.
- Despite that near-equality, Grove-Delta trains about 4–7× slower on a T4. That's kernel efficiency (many small recurrent kernels vs dense matrix products), not arithmetic.
- The cost is linear in sequence length: the core runs P ≈ T/5 steps, and the byte parts run T steps.

## 4. Training (identical protocol for every arm)

- **Data:** the same 0.5B GPT-2 tokens of OpenWebText, in the same seeded order. Byte arms read the exact bytes of GPT-2's 1,024-token windows (about 4.4 KB) and are scored only on the bytes of GPT-2's target tokens.
- **Optimiser:** AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices only, gradient clip 1.0.
- **Learning rate:** peak 6e-4, warmup min(700, steps/10), cosine decay to 6e-5 (the nanoGPT recipe).
- **Batch:** 480 windows per step (about 491K tokens), 1,017 steps.
- **Precision:** fp16 with a GradScaler on T4s for every arm.
- **Equivalence checks:** speed paths (fused minGRU scan, sort-free pooling, shape bucketing) are verified on the GPU to give the same model (bits 8.28811 vs 8.28812).

## 5. Results and what they say

- **8M, TinyStories:** held-out bpb 0.601 against the transformer's 0.533. At equal data, Grove roughly caught up on this easy text.
- **30M, OpenWebText:** val bpb **1.744**, about 0.2 bpb behind a same-size GPT-2. GPT-2 at 16M (1.655) already beats it.
- **Paired curve:** the gap closes from 1.31 to 0.20 in the first quarter of training, then stays flat (0.18–0.21).
- **Reading.** The flat gap fits a **fixed-state recall limit**. Each head's d_h × d_h state compresses the whole past, while attention keeps every token and can copy any of them exactly. Zoology found the same pattern, with most of the attention-free vs attention gap coming from tokens that repeat earlier context.
- **The fix under test:** arm K (`recall.py`) adds an exact in-context match model at the byte decoder, and arm P (`slots.py`) adds a sparse slot memory in the core.

## 6. Where Grove-CM comes in (arm C)

Grove-CM is a separate, weight-free context-mixing compressor in the PAQ/lpaq family:
- 13 hashed contexts (byte orders 0–6 and 8, word 2- and 3-grams, column);
- a match model;
- StateMaps, mixed bit by bit and updated online.

**Arm C** = B + Grove-CM:
- **Inputs:** for every byte, 10 features from Grove-CM's dump enter as an extra embedding: how well the counters predicted each bit of the current byte, their surprisal, and their probability for the next byte's first bit.
- **Output:** a learned bitwise mixer combines the network's 8 conditional bit logits with Grove-CM's bit probabilities. There are 32 weight sets (8 bit positions × 4 confidence buckets), like Grove-CM's own mixer.
- **Result at 8M:** C reached 0.620 bpb against B's 0.601. The counters did not help the network on in-distribution text (rule K1), so the ladder uses B. Grove-CM's strength is online adaptation to unfamiliar text: on shifted-domain text it was far better than any frozen network (1.91 vs 6.24 bpb learning while reading).
