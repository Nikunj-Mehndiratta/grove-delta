# gdelta/gpt2: GPT-2 small vs Grove-Delta, same data

This is the second rung of the comparison ladder. Rung 1 is 8M parameters on TinyStories (`gdelta/`). Rung 2 here is GPT-2 small (124M) against Grove-Delta at about the same dense size, both trained on the same OpenWebText text. Rung 3 will be Pythia at matched tokens.

Status: **built, not launched.** Rule K1 fired at 8M: with counters (C) scored 0.620 held-out bpb against 0.601 without (B), 3.2% worse (`gdelta/results/analysis.md`). So the Grove-Delta arm here is **B, no counters**. The counters arm C is still available behind `--grove C`, off by default. Nothing in `gdelta/` outside this folder was changed.

**Chosen route (2026-11-29): free, on Kaggle, 0.5B tokens per arm.** See [Free route: Kaggle](#free-route-kaggle). The Modal route below is kept but not used.

## The arms

| | Arm A: GPT-2 small | Arm B: Grove-Delta (default) |
|---|---|---|
| Model | nanoGPT's GPT: 12 layers, 12 heads, n_embd 768, block 1024, vocab 50304, no biases, GELU MLP, tied embeddings | `GroveDelta(counters=False)` from `gdelta/gdelta/model.py`, imported unchanged; d 768, 15 layers, 6 heads (head size 128) |
| Dense parameters | 124,373,760 (nanoGPT prints 123.59M, leaving out position embeddings) | 120,522,472 (`dense_params()`). The 16.8M hashed n-gram rows are sparse and not counted, as in the 8M run. 16 layers would give about 128.2M, 3% above A, so 15 layers was chosen: B never has more weights than A. |
| Input | GPT-2 BPE via `tiktoken` | Raw bytes of the same text |
| Optimiser and schedule | Shared by both arms (see the next table) | Same as A, not tuned for B |
| Precision | bfloat16 autocast with `torch.compile` (nanoGPT's defaults) | bfloat16 autocast; the delta rule uses flash-linear-attention's chunk kernel if the kernel check passes on the A100, otherwise the plain recurrence |

Optional rows:
- **C** (`--grove C`) is `GroveDelta(counters=True)`: the same size (120,531,016 dense) plus Grove-CM's per-bit predictions as input and a trained bitwise mixer. It needs the Grove-CM dumps, which add an 8–9 hour CPU step.
- **D** is Grove-CM alone. It is scored only when C runs, because only C produces the dumps.
- **R** is OpenAI's own GPT-2 small weights (`openai-community/gpt2`, MIT licence). It is always scored, by exactly the same evaluation code, which calibrates our numbers against the published ones.

### Hyperparameters and their sources

nanoGPT is https://github.com/karpathy/nanoGPT and llm.c is https://github.com/karpathy/llm.c.

| Setting | Value | Source |
|---|---|---|
| Layers, heads, n_embd, block | 12, 12, 768, 1024 | nanoGPT `train.py` defaults |
| Vocabulary | 50304 (50257 padded to a multiple of 64) | nanoGPT `model.py` `GPTConfig` |
| Bias, dropout | False, 0.0 | nanoGPT `train.py` |
| Initialisation | N(0, 0.02); `c_proj` weights N(0, 0.02/√(2·12)) | nanoGPT `model.py` `_init_weights` |
| Weight tying | `wte.weight = lm_head.weight` | nanoGPT `model.py` |
| Optimiser | AdamW, β 0.9/0.95, weight decay 0.1 on every parameter with dim ≥ 2, fused | nanoGPT `train.py`, `configure_optimizers` |
| Learning rate | 6e-4 peak, cosine to 6e-5 at the end of the run | nanoGPT `train.py` (`learning_rate`, `min_lr`, `get_lr`) |
| Warmup | 700 steps, but at most a tenth of the run | llm.c discussion #481 (`-u 700`, a 19,073-step run). nanoGPT's 2000 is for a 600,000-step run. Here the run is 1,017 steps at 0.5B tokens (warmup 101), 3,459 at 1.7B (345) and 5,086 at 2.5B (508). |
| Tokens per step | 491,520 (micro-batch 12 × 40 accumulation steps × 1024) | nanoGPT `config/train_gpt2.py` (12 × 1024 × 5 × 8 GPUs). One GPU accumulates 40 steps instead. |
| Gradient clip | 1.0 | nanoGPT `train.py` |
| Run length | `--tokens` per arm (0.5B on Kaggle; 1.7–2.5B on Modal); `lr_decay_iters` is the run length | The budget. nanoGPT trains 300B tokens over 600,000 steps. |
| Precision | bfloat16 on an A100; float16 with a GradScaler on a T4 | nanoGPT `train.py`: bfloat16 if supported, else float16 with `GradScaler` |

## Data: the same text for both arms

**OpenWebText** comes from `Skylion007/openwebtext` on Hugging Face. It is an open recreation of OpenAI's WebText: 8,013,769 web pages linked from Reddit, about 38 GB of text, stored as 80 parquet files (24.2 GB).
- The card's licence field is **CC0-1.0**, but that covers only the packaging. The card says the maintainers do not own the text, so each page keeps its original copyright.
- Treat it as research use only. Don't redistribute the text.

The split is nanoGPT's `prepare.py` procedure: `train_test_split(test_size=0.0005, seed=2357, shuffle=True)`, which gives about 4,000 validation documents. Caveat: the parquet copy's row order may differ from the old loading script, so these validation documents may not be exactly nanoGPT's.

How the training text is built:
1. Shuffled training documents are tokenised with `encode_ordinary` and an end-of-text token is appended to each (as `prepare.py` does), until there are steps × 480 × 1024 + 1 tokens.
2. The byte stream is the identical text. The end-of-text token is a single byte, 0x00. A check asserts that each document's token bytes rebuild its UTF-8 exactly, and any document that fails is skipped.
3. The token stream is cut into chunks of 1025 tokens, each sharing its last token with the next chunk (nanoGPT's x/y windows).
4. Arm A trains on a chunk's tokens. Arm B trains on the same chunk's bytes, and its loss counts exactly the bytes of A's 1024 target tokens.
5. Both arms visit the chunks in one shared shuffled order (one pass, no repeats), 480 chunks per step. After every step, both arms have been trained on the same text.
6. The training log and the checkpoint record the target bytes trained. Byte windows are capped at 16 KB, and any bytes cut off by that cap are counted and reported. None were cut in the smoke test, and at about 4.4 KB per chunk this should be rare.

This replaces nanoGPT's random offsets drawn with replacement, which could not give two arms the same text.

**Grove-CM** (only with `--grove C`) follows the 8M run's `prep`:
1. Warm up on 100 MB of later training documents that no arm trains on. `prep-data` always writes this text; it is small.
2. Run one learner, learning on, over the whole training text in corpus order. It is dumped in 512 MB pieces chained through `--save`/`--model`. The smoke test checks that the chained pieces are bit-exact against one long dump, so a crash loses at most one piece.
3. Score the evaluation text with a frozen model.

`--shards N` (2–8) runs N learners in parallel. That is faster but a deviation, because each learner sees only its own part of the text.

## Evaluation (every arm, same windows, scored in bits)

| Benchmark | What is scored | Source and licence |
|---|---|---|
| OpenWebText validation | **Bits per byte. This is the headline number.** Each chunk is scored cold (≤1024 tokens of context), and every arm scores the same windows. | As above |
| WikiText-103 (raw) test | Bits per byte, and word perplexity derived from it. The derived perplexity does not use the GPT-2 paper's protocol. | `Salesforce/wikitext` `wikitext-103-raw-v1`, CC BY-SA (card: 3.0 in YAML, 4.0 in text) plus GFDL |
| HellaSwag validation (10,042 items) | llm.c's completion style: context plus `" " + ending`, no prefix. The pick is the lowest total bits (`acc`), or the lowest bits per byte (`acc_norm_bytes`, comparable across byte and token models). A and R also report llm.c's per-token `acc_norm`. | `Rowan/hellaswag` parquet. The HF card states no licence, and the original GitHub repository returned HTTP 451, so the licence is unverified. |
| LAMBADA, OpenAI version (5,153 items) | `" " + last word` given the passage: bits per byte of the target, and greedy accuracy (teacher-forced argmax at every target token, or at every byte for B, C and D). | openaipublic `gpt-2/data/lambada_test.jsonl`, falling back to `EleutherAI/lambada_openai`. Card: MIT. |

Further details of the scoring:
- If an item is longer than 1024 tokens, every arm drops the same leading bytes.
- Arm B scores its bytes with the network alone.
- For arm C, Grove-CM's numbers for HellaSwag and LAMBADA come from the engine's unchanged `serve` loop, fed a script: each item starts from the same frozen state (`R`), so no item sees another's text. The endings reach the post-context state through `B` (byte feed), which the smoke test checks against feeding bit by bit. For LAMBADA, `D` supplies the full next-byte distributions, mixed with the network's through C's trained mixer.

### Published reference points

| Number | Value | Source |
|---|---|---|
| OpenAI GPT-2 124M on OWT validation | loss 3.12 (train 3.11) | nanoGPT README, "baselines" |
| nanoGPT's reproduction after about 300B tokens | loss ~2.85 | nanoGPT README, "reproducing GPT-2" |
| HellaSwag, OpenAI GPT-2 124M, completion style | acc 0.2859, acc_norm 0.2955 | llm.c `dev/data/hellaswag.py` docstring |
| HellaSwag, Eleuther harness, multiple-choice style | acc 28.92%, acc_norm 31.14% | Same docstring. Not comparable to the numbers here. |
| llm.c's 10B-token FineWeb reproduction | HellaSwag 29.9, "surpasses GPT-2 (124M) at 29.4" | llm.c discussion #481 |
| LAMBADA and WikiText-103 | — | Neither repository publishes these, so row R is the reference |

`summary` converts the losses to bits per byte using this validation set's bytes per token.

## Free route: Kaggle

`kaggle_gpt2.ipynb` (built by `python gdelta/gpt2/build_kaggle.py`; `kaggle_gpt2_onecell.py` is the same code as one cell) runs the comparison for free on Kaggle's two T4 GPUs: A on GPU 0, B on GPU 1, both on the same **0.5B GPT-2 tokens** (about 2.2 GB of text, 1,017 optimiser steps). The code is embedded in the notebook.

1. Upload the notebook to Kaggle. Set Accelerator = **GPU T4 x2** and Internet = **On**.
2. **Save Version → Save & Run All (Commit).** It runs in the background for up to 12 hours.
3. If it ends with "NOT FINISHED": open the notebook, **Add Input → Your Work → this notebook** (the latest version's output), then Save Version again. It copies the previous output into `/kaggle/working/w` and resumes. Repeat until it finishes.
4. Download `gpt2_results.zip` from the final version's output.

What the notebook does in each session:
- **Data.** Prepares the data once, reading OpenWebText's parquet files one at a time instead of downloading all 24 GB.
- **Kernel check.** Checks flash-linear-attention's kernel against the plain recurrence. Without the fast kernel it stops rather than train B for days.
- **Batch sizes.** Picks the largest batch for A (12, 8, 6, 4 or 2 sequences) and the largest bytes per pass for B that fit 16 GB with 15% headroom, from short timing runs. It prints each model's projected hours and the number of sessions.
- **Training.** Trains both arms. Each pauses with a checkpoint at 10.75 hours, so the session always ends cleanly and its output is saved.
- **Evaluation and summary.** Evaluates A, OpenAI's weights (R) and B once each finishes, then writes the summary and the zip.

Rough time, to be replaced by the notebook's measurement: A about 6 hours, B about 9–20 hours. So expect **two sessions** (about 24 of Kaggle's roughly 30 weekly GPU hours), or three if B is slow.

T4-specific behaviour:
- Float16 with a GradScaler, because T4s have no native bfloat16.
- B's windows are sorted by length and packed into a byte budget per pass.
- A step that runs out of memory is retried with the micro-batches split in half. The loss is the sum over the step's targets divided by their number, so the split is exact.
- If `torch.compile` fails, A trains without it.

## Size ladder: is it a scaling trend?

One size cannot show that either model scales better; that needs a curve. `kaggle_gpt2_ladder.ipynb` trains both arms at two smaller sizes. Only the model size changes:
- the same 0.5B tokens of OpenWebText, in the same order;
- the same recipe, steps and learning rate;
- the same evaluation.

With the 124M run, that gives three points per arm. `GPT2_SIZE` selects the size in the pipeline. Other sizes' files get a suffix (`ckpt_A_30m.pt`, `eval_B_16m.json`), and `summary` adds a scaling table when more than one size is present.

| Size | A (GPT-2 shape, head size 64) | B (Grove-Delta, head size 128) |
|---|---|---|
| 16m | d 256, 4 layers: 16.29M dense, 3.15M non-embedding | d 256, 17 layers: 15.53M dense |
| 30m | d 384, 6 layers: 30.33M dense, 10.62M non-embedding | d 384, 15 layers: 30.29M dense |
| 51m (optional) | d 512, 8 layers: 51.45M dense, 25.17M non-embedding | d 512, 14 layers: 51.21M dense |
| 124m | d 768, 12 layers: 124.37M dense, 84.95M non-embedding | d 768, 15 layers: 120.52M dense |

Design choices and what they cost:
- **Matched on total dense parameters,** as at 124M: B takes the most layers that stay at or below A's total.
- **GPT-2's token table dominates its small sizes.** It is 50,304 × d, about 79% of A at 16M. So at small sizes B has far more non-embedding weights than A: about 5× at 16M, 3× at 30M, 1.4× at 124M. That favours B most at the smallest size, so a gap that shrinks with size would be expected even if both architectures scaled alike.
- **Read the curve on more than one axis.** Plot each arm against non-embedding parameters and against measured T4 hours, not only by matched rung. A rung below 16M isn't possible: a GPT-2 there would be almost all token table.
- **Fixed data, not fixed tokens per parameter.** Every size reads the same 0.5B tokens, from 31 tokens per parameter at 16M to 4 at 124M. Scaling tokens with size would leave the small models only tens of optimiser steps at nanoGPT's batch size, so the recipe would have to change between sizes. This is a model-size curve at a fixed data budget.
- **One recipe for every size.** Learning rate 6e-4 throughout; small models usually like a higher one. One seed per point.

Running it:
- The data is prepared again in the ladder notebook. It's deterministic, so the text is identical to the 124M run's, and that takes about 4 minutes.
- The four jobs (A and B at 16M and 30M) share the two T4s, longest first. Expect one session of roughly 4–7 hours.
- That's on top of the 124M run's roughly 24 hours, which together pass Kaggle's roughly 30 weekly GPU hours. Start the ladder after the 124M run, or the next week.
- To add 51M, set `SIZES = ['16m', '30m', '51m']` in its first cell. That's probably a second session.

## Arms M and G: B plus a vector memory, with a journal

`memory.py` adds two arms. Both are Grove-Delta B with a memory that B fills as it reads; they differ only in how the memory is laid out.

| Arm | Memory | Lookup | Size at 124M |
|---|---|---|---|
| **M** | Anchor map: 4,096 points in a 128-dimensional key space, which move to where the text is (online k-means) | Search all points, read the 4 nearest | 120.7M dense + 1.05M memory numbers |
| **G** | 3D grid: 4 heads, each a 24×24×24 cube (55,296 cells). A learned projection places each patch at 3 coordinates per head | Read the 8 surrounding cells, blended by distance. Costs the same however many cells there are | 120.6M dense + 7.1M memory numbers |

**Between the memory and the model:**
- **On the way in,** the core's output is translated into a compact 128-number value by a fixed random projection. The memory gets no gradient, so this side can't learn.
- **On the way out,** the value is normalised and translated back by a learned projection that starts at zero, then scaled by a **confidence gate**. The gate is a small learned layer that looks at match quality: similarity, and how full the cells are. It shuts poor matches out.
- **So an empty memory gives exactly B,** and the memory gets a say only as fast as training finds it lowers the loss.

**The journal** (the "improvement memory"):
- **When it checks:** every 50 steps (`GPT2_MEM_JOURNAL_EVERY`), before training on the next batch.
- **What it compares:** three branches, scored on part of that batch, which hasn't been trained on yet:
  - **keep** the memory as it is;
  - **revert** to the last accepted version;
  - **blend** the two.
- **What it does:**
  - keep or blend becomes a new accepted version, saved under `memjournal_<arm>/` with its parent, so the versions form a tree;
  - revert rolls a harmful change back automatically;
  - every decision is logged in `journal.json`.
- **Reverting by hand:**
  ```
  python -m gpt2.pipeline memory-log    --work W --arm M     # versions and every check
  python -m gpt2.pipeline memory-revert --work W --arm M --to 3
  ```
  `memory-revert` puts version 3 back into the checkpoint and keeps the old checkpoint as `ckpt_M.pre-revert.pt`. Training resumes from the reverted memory; a finished arm needs `evaluate` again. The newest 10 versions stay on disk.

**Rules both memories follow** (`test_memory.py` checks each memory and the journal):
- **No leakage.** A window's reads all happen before its own writes, and future bytes never change earlier predictions.
- **Frozen for headline scores.** Writes happen during training only. Headline scores use the memory frozen after training. `evaluate` also reports `val_online_memory`, the score with the memory still filing.
- **Not counted as dense parameters.** The memory is non-gradient state saved in the checkpoint, reported separately like the hashed n-gram rows.

**Speed.** The memory adds some work per patch. A forward-pass profile at smoke size put the anchor map at about 7%; the grid's lookup doesn't grow with its size. It speeds training up only if it lets the model drop core layers (`GPT2_MEM_LAYERS`) or reach the same loss on fewer tokens. The ladder notebook's `profile` cell measures on the T4 where B's time actually goes.

**Where it runs:** the ladder notebook trains A, B, M and G at 16M and 30M (8 jobs, roughly 8–13 hours). G gets 85% of B's byte budget per pass, because its lookups use a little more memory.

## Arm S: SpaceByte, the closest published baseline

`spacebyte.py` re-implements SpaceByte (Slagle, NeurIPS 2024 main track, arXiv:2404.14408), following the paper and the reference implementation's description:
- **Patch starts:** the first byte of every run of "spacelike" bytes (not a letter, digit or UTF-8 continuation byte).
- **Local blocks:** at half width, half of them before and half after the global blocks, with causal sliding-window attention as wide as the local width.
- **Global blocks:** at full width, over the patch starts. Inputs are zero-padded from the local width; the last local-width channels of the output are added back.
- **Block details:** pre-LayerNorm without biases, RoPE, QK-layernorm, a 4× MLP and an untied byte head. Local and global layer counts are equal.

**Deviations, stated in the file:**
- No cap on global positions, so S trains on exactly the same bytes as every other arm.
- RoPE only: no learned absolute positions, because our windows vary in length.
- GELU in the MLP, and head size 64. The paper names neither.
- Sized like the other arms, not FLOP-matched.

**Sizes** (dense parameters, at or below GPT-2's):

| Size | Layers (local + global) | Dense parameters |
|---|---|---|
| 124M | 14 + 14 | 124.10M |
| 51M | 13 + 13 | 51.27M |
| 30M | 13 + 13 | 28.87M |
| 16M | 16 + 16 | 15.81M |

`test_spacebyte.py` checks the patch rule, that the blocked window attention equals masked attention, causality and padding.

**Why it matters for the paper:** B and SpaceByte share the patch-at-spaces idea. What separates Grove-Delta is that it uses **no attention anywhere**: per-patch state is constant-size, there's no growing cache, and time grows linearly with length. The memory arms are a second difference. Beating or matching SpaceByte at equal data and at equal compute is the comparison reviewers will look for.

## Calibration and compute (every arm)

`evaluate` now also reports two blocks for every arm.

**`calibration`:**
- Expected calibration error (15 confidence bins), bits per unit and top-1 accuracy, before and after temperature scaling.
- The temperature is fitted on the first 64 validation windows (grid 0.5–2.0) and scored on the next 512.
- Units are tokens for A and R, and bytes for the byte arms, so ECE is comparable within each kind.
- Headline scores keep temperature 1.

**`compute`:**
- Forward FLOPs per text byte, counted by `torch.utils.flop_counter` on one window.
- Training FLOPs, about 3× forward times the trained bytes.

`summary` adds a calibration table and a compute table, so the results can be read at equal data and at equal compute.

**Counted at 124M** (forward MFLOPs per byte):

| GPT-2 (A) | Grove-Delta B | SpaceByte (S) |
|---|---|---|
| 56.3 | 57.0 | 96.4 |

So B does the same arithmetic per byte as GPT-2: its 4.1× slowdown on a T4 is implementation efficiency, not FLOPs. SpaceByte, at matched parameters, costs 1.7× more FLOPs per byte.

## The evolving memory tree (arms M and G)

The journal is now an evolving tree:
- **Branches.** Beside the lead memory, two branches learn from the same patches. Each is a copy with mutated settings: write decay, and for the anchor map also the read sharpness tau.
- **The contest.** Every 50 steps, five candidates are scored on part of the next batch, which hasn't been trained on yet:
  - **keep** the lead as it is;
  - **revert** to the last accepted version;
  - **blend** the two;
  - **branch 1** and **branch 2**.
- **What happens next:**
  - the winner becomes the lead;
  - keep, blend or a branch becomes a new accepted version linked to its parent, while revert rolls the change back;
  - two children of the winner are spawned with nudged settings.

Every node is in `memjournal_<arm>/journal.json`, with each candidate's settings, its score and the children spawned. Branches are saved in the checkpoint. `memory-revert --to N` restores any saved version and clears the branches, which respawn at the next check. `GPT2_MEM_BRANCHES` sets the number of branches (default 2).

## Arm K: B plus a recall layer (attention-free in-context copying)

Ladder session 2 (`results_ladder_session2.md`): at 30M, B ends 0.2 bpb behind GPT-2. The gap closes from 1.31 to 0.20 in the first quarter of training, then stays at 0.18-0.21. B's delta-rule state is fixed-size, while attention can copy anything in its context.

**K** (`recall.py`) is B plus Grove-CM's match model, read by learned gates:

- **Match.** For every byte and each order n in 4, 6, 8, 12, 16 and 32, it finds the most recent earlier occurrence of the last n bytes in the window and the byte that followed it. A rolling hash and a sort per order find it; the first and last bytes are checked against hash collisions. There are no learned parts and no access to future bytes.
- **Read, input side.** `gate_in[n] * emb(prediction_n)` is added before the byte decoder, using B's own byte table.
- **Read, output side.** A learned per-order score is added to the logit of the proposed byte.
- **Start and size.** Both paths start at zero, so an untrained K is exactly B. K has 2 x 6 x d + 6 extra parameters (3,078 at 16M) and stays below GPT-2 at every size.

There are no query-key products and no softmax over past positions. `GPT2_RECALL_ORDERS` changes the orders.

**`breakdown` command.** It scores each arm per GPT-2 token on the same validation windows (a byte arm's bits are summed over the token's bytes) and splits tokens into classes:

- copy: an 8+ byte context repeat predicts the token's first byte;
- seen: the token occurs earlier in the window;
- new: neither;
- word start or inside.

For each class it reports the share of the gap to A. `test_recall.py` covers matches vs brute force, causality, untrained K == B and the fast paths. On context-repeating text, K learns 0.074 bits/byte lower than B.

**Notebook.** `kaggle_gpt2_recall.ipynb` trains A, B and K at 16M on the same 0.1B tokens (about 3-4 h on two T4s), then runs the breakdown. If K clearly beats B, K goes to the 0.5B ladder next.

## Plan for the next run: model, fine-tuning, calibration

**Model.**
1. **Speed first.** B matches GPT-2's FLOPs but runs 4.1× slower. Fix whatever the ladder's `profile` cell shows. Likely candidates:
   - the byte-level minGRU scans, which run in float32 with `logcumsumexp`, could use 16-bit or a fused scan;
   - `torch.compile` on the fixed-shape byte-level modules;
   - the patch gather and sort.
2. **A clear difference from SpaceByte.** Both cut patches at spaces, so the differences to show are:
   - **Long context at constant memory:** carry B's recurrent state across windows and report bits per byte against context length, which attention models can't do cheaply.
   - **Learned patching** in place of the space rule (as in H-Net, ICLR 2026).
3. **If M or G help:** test letting the memory replace core layers (`GPT2_MEM_LAYERS`) for a speed and accuracy trade.
4. **FLOP-matched sizing:** use the FLOP counter to size arms at equal forward FLOPs per byte, the field's norm, beside the parameter-matched ladder.

**Fine-tuning** (not built yet):
- A short, identical fine-tune of every arm on held-out-domain text (for example WikiText-103 train, or code), with bits per byte after N steps, to measure adaptation efficiency.
- For M and G, also gradient-free adaptation: the online memory filling on the new domain with weights frozen. That's a distinctive angle.

**Calibration** (built):
- ECE and temperature scaling for every arm.
- Next: use the fitted temperature in HellaSwag and LAMBADA scoring, and compare calibration across sizes.

## Cost and time (Modal route, not used)

Prices are from https://modal.com/pricing, read 2026-11-24:
- A100-40GB $0.000583/s
- CPU $0.0000131 per core per second
- memory $0.00000222 per GiB per second
- Volumes free up to 1 TiB a month
- The Starter plan includes $30 a month of free credit.

The big unknown is how much slower B is than A on the same text. At 8M on a Kaggle T4, with fla's kernel, B read 105 KB/s against A's 362 KB/s, 3.45× slower. At 124M the matmuls take a larger share of the work, and a hand count puts both arms near 250 GFLOP per 1024-token chunk, so the gap should shrink. The table therefore assumes B takes 1.5×, 2.5× or 3.5× A's time. `python gdelta/gpt2/costs.py` prints:

| Tokens per arm | Scenario | Arm A | Arm B | Total | Wall clock |
|---|---|---|---|---|---|
| 1.7B (7.3 GB) | Fast (A 170k tokens/s, B 1.5× A) | 3.1 h | 4.6 h | ~$21 | ~6 h |
| 1.7B | Middle (A 140k, B 2.5× A) | 3.7 h | 8.8 h | ~$33 | ~10 h |
| 1.7B | Slow (A 108k from nanoGPT's "4 days on 8×A100-40GB", B 3.5× A as at 8M) | 4.7 h | 15.7 h | ~$53 | ~17 h |
| 2.5B (10.8 GB) | Fast | 4.4 h | 6.5 h | ~$29 | ~8 h |
| 2.5B | Middle | 5.3 h | 12.8 h | ~$47 | ~14 h |
| 2.5B | Slow | 6.8 h | 22.9 h | ~$77 | ~24 h |

- $25 fits about 2.1B / 1.25B / 0.75B tokens per arm (fast / middle / slow); $30 fits 2.6B / 1.5B / 0.9B.
- Dropping C removes the Grove-CM dump (8–9 hours of CPU), so the wall clock is now set by B alone.
- `check` measures both arms' real speed. After it, `launch` prints the token count that fits the budget and refuses `--confirm` if the measured projection is above `--max-usd`.
- Every arm also has a budget guard: after 25 steps it projects the arm's whole cost and stops, keeping its checkpoint and without retrying, if that projection passes the arm's cap.

## Commands

From the project root. The first two steps need the user, because `modal` is not installed yet:

```
pip install modal
modal token new
```

Short paid check, about 10 minutes on one A100 (roughly $0.50). It runs the whole pipeline at smoke size (A, B and R) with the real tokeniser and the real OpenAI weights, runs the fla kernel check, and times full-size A and B steps. Add `--with-c` to also test arm C, the native Grove-CM engine and `serve`:

```
modal run gdelta/gpt2/modal_gpt2.py::check
```

Deploy the app. This is free and makes the functions callable by name:

```
modal deploy gdelta/gpt2/modal_gpt2.py
```

Print the estimate. With `check` results on the volume, it uses the measured speeds and says how many tokens fit the budget:

```
python gdelta/gpt2/modal_gpt2.py launch --tokens 1.7e9 --max-usd 25
```

The paid run, with the token budget the user picks:

```
python gdelta/gpt2/modal_gpt2.py launch --tokens 1.7e9 --max-usd 25 --confirm
```

Add `--grove C` to run the counters arm instead of B.

Download the results afterwards:

```
modal volume get gdelta-gpt2 w/gpt2_results.zip gdelta/gpt2/results.zip
```

The local CPU smoke test needs no Modal, tiktoken or downloads. Without `--wasm` it runs A, B and R. It also checks pausing at a deadline and resuming, the out-of-memory retry, and the Kaggle parquet reader on 80 tiny local files. With `--wasm` it also runs C and D, using the engine built to WebAssembly, because Smart App Control blocks new native executables on this laptop:

```
python gdelta/gpt2/smoke.py --work <scratch>/smoke/w_b
python -m ziglang c++ -target wasm32-wasi -O2 -std=c++17 -fno-exceptions -w gdelta/engine/gcm_dump.cpp -o <scratch>/gcm_dump.wasm
python gdelta/gpt2/smoke.py --wasm <scratch>/gcm_dump.wasm --work <scratch>/smoke/w
```

## Files

| File | What it is |
|---|---|
| `models.py` | Arm A (nanoGPT's GPT), arms B and C (`GroveDelta` from `gdelta/gdelta/model.py`), their masked byte loss, the bfloat16 fla hook, the kernel check (forward and gradients), and the OpenAI safetensors loader |
| `pipeline.py` | `prep-data`, `prep-cm` (C only), `kernel-check`, `bench`, `train`, `evaluate`, `summary`. It reuses `Engine`, `find_ckpt` and `save_ckpt` from `gdelta/gdelta/run.py`. |
| `modal_gpt2.py` | The Modal app: `check`, a deployed chain (`prep_data` → `train_arm("A")` and `train_arm("B")` → `finish`; with `--grove C`, `prep_cm` → `train_arm("C")`), and `launch` |
| `costs.py` | Prices, assumptions and the estimate table. It does not need torch. |
| `smoke.py` | The local CPU end-to-end test, with seven checks (two of them only with `--wasm`) |
| `memory.py` | Arms M and G: the anchor map and the 3D grid memory, the translation and confidence gate, `GroveDeltaMem`, and the memory journal |
| `test_memory.py` | Six checks for each memory (equals B when empty, no leakage, causal, writes only in training, saved in checkpoints, gate learns), and the journal's keep, rollback and manual revert |
| `spacebyte.py` | Arm S: SpaceByte re-implemented (patch rule, local/global blocks), the closest published baseline |
| `test_spacebyte.py` | Patch rule, window attention == masked attention, causality, padding |
| `build_kaggle.py` | Writes `kaggle_gpt2.ipynb` (124M) and `kaggle_gpt2_ladder.ipynb` (16M and 30M), the free Kaggle versions with the code embedded, plus a one-cell copy of each |

## Known deviations and limits

- **Single GPU instead of 8.** A uses 40 accumulation steps instead of 8 GPUs × 5; tokens per step are the same.
- **Shorter run.** 0.5B tokens on Kaggle (1.7–2.5B on Modal) instead of 300B, with warmup at most 700 steps and at most a tenth of the run, instead of 2000.
- **Kaggle split.** On Kaggle, the validation set is 4,000 documents from one parquet file that training never reads, and training reads the other files in a seeded order with documents shuffled within each file. nanoGPT splits the whole corpus at random.
- **Float16 on T4s** instead of bfloat16, with nanoGPT's GradScaler.
- **Size ladder.** See [Size ladder](#size-ladder-is-it-a-scaling-trend): total-dense matching favours B at small sizes, all sizes read the same 0.5B tokens, and every size uses one recipe and one seed.
- **Data order.** One shuffled pass instead of random offsets drawn with replacement.
- **Not tuned for B.** Arm B uses A's learning rate and schedule without tuning, and each arm has one seed.
- **No `torch.compile` for B or C.** Their patch count changes with every batch.
- **Extra text for Grove-CM (C only).** Inside arm C, Grove-CM has also seen the 100 MB warm-up text, which A never sees. This matches the 8M run's design.
- **Cold windows.** Evaluation uses cold windows of one chunk each, not sliding windows.
- **Not tested on a GPU yet.** The fla kernel, `torch.compile`, bfloat16 on an A100, OpenWebText loading at full scale and the real OpenAI weights have all been written but not run. `check` covers all of them except the full-scale load.
