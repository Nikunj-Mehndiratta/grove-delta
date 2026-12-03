# gdelta: the Grove-Delta falsification run

This is the smallest experiment that can sink the Grove-Delta design in `reports/Grove native sequence model.md`. Four arms on TinyStories, about 7.5M dense parameters each:
- **A:** a BPE transformer.
- **B:** Grove-Delta without counters.
- **C:** full Grove-Delta.
- **D:** Grove-CM alone.

Kill rules:
- **K1:** C must beat the better of B and D by at least 3% bits per byte.
- **K2:** fires if C is more than 3% worse than A on bpb **and** more than 0.5 worse on judged consistency.
- **K3:** fires if C's consistency is below 5/10 while A's is at least 5/10.
- **K4:** the online mixer and counters must gain at least 3% on a shifted domain.

## Run it (split: Kaggle runs A, B, D; Modal runs C and D)

1. `python gdelta/build_notebook.py` writes `gdelta/kaggle_gdelta.ipynb` (and `kaggle_gdelta_onecell.py` for pasting into one cell).
2. **Kaggle:** create a new notebook, import or paste it, set `ARMS_HERE = 'ABD'` in the first code cell (the default `'ABCD'` runs all four arms on Kaggle in about 4.5 hours instead), set Accelerator to **GPU T4 x2** and Internet to **On**, then use Save Version → Save & Run All. It takes about 2.5 hours. Download `gdelta_results.zip` and unzip it to `gdelta/results_kaggle/`.
3. **Modal**, at the same time: `pip install modal`, `modal token new` (once), then `modal run --detach gdelta/modal_app.py`. This uses one T4 for about 2.5 hours, roughly $2–4 of the $30 free monthly credit. When it finishes, run `modal volume get gdelta-work w/modal_results.zip gdelta/results_modal.zip` and unzip to `gdelta/results_modal/`.
4. `python gdelta/merge_results.py gdelta/results_kaggle gdelta/results_modal gdelta/results` writes the combined summary. It also checks that both halves' Grove-CM totals are identical.
5. `python gdelta/judge_results.py gdelta/results --per-prompt 2` runs the blind judge, about 400 Groq calls.

On Kaggle, if a session stops early, save a version, attach its output as an input to a new session, and Run All. On Modal, a failed attempt is retried and resumes from the checkpoint on the volume.

## Files

| File | What it is |
|---|---|
| `engine/gcm_dump.cpp` | Adds `dump` (per-bit probabilities) and `serve` (frozen stream for sampling) to the **unchanged** `gcm/engine/gcm_cm.cpp`. Compiled natively on Kaggle. Locally it was checked as WebAssembly: the dumped bits equal `score`'s total exactly, and mark/reset restores the stream exactly. |
| `gdelta/model.py` | Gated delta-rule blocks (checkpointed recurrence, or flash-linear-attention if the kernel check passes), minGRU, hashed n-gram tables, arms A, B and C, and the trainable bitwise mixer |
| `modal_app.py`, `merge_results.py` | The Modal half (arm C), and combining both halves |
| `gdelta/run.py` | `prep`, `kernel-check`, `train` (time budget, checkpoints every 30 min, resume), `evaluate`, `generate`, `summary` |
| `tests/test_model.py` | 8 CPU tests: scans match references, bit maths, causality, mixer distribution |

## Known deviations from the report's design

- Patches end at a space or newline, or after 8 bytes, for both B and C. Surprisal-based patching is not used.
- The hashed tables use their own hash, not Grove-CM's slots: 4 orders × 64K rows × 64 dimensions.
- Counter features cover the path p's, the surprisal and the next first-bit p. Match length and which orders hit are not exported.
- Each arm has one learning rate and one seed; the report asked for a sweep and two seeds.
- Byte arms evaluate in cold 2048-byte windows, and A in cold 512-token windows. Grove-CM (D, and inside C) keeps its full history, which is how it works.
- The serve protocol could not be tested interactively here: Node's WASI cannot read a live pipe. The notebook checks it natively before generating.
