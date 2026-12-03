"""
smoke.py - tiny CPU run of the whole GPT-2-vs-Grove-Delta pipeline on this laptop (GDELTA_SMOKE=1 sizes).

    python gdelta/gpt2/smoke.py [--wasm PATH/gcm_dump.wasm] [--work DIR]

Arms A (GPT-2), B (Grove-Delta, no counters) and R always run. With --wasm the optional counters arm C and
Grove-CM alone (D) run too.

Grove-CM's engine runs as WebAssembly under Node (Smart App Control blocks new native builds here); build it with
    python -m ziglang c++ -target wasm32-wasi -O2 -std=c++17 -fno-exceptions -w gdelta/engine/gcm_dump.cpp -o gcm_dump.wasm
Text: the first ~1.5 MB of TinyStories' validation file (already on disk). Without tiktoken the tokeniser is a byte
stand-in, so this checks the plumbing and the same-data bookkeeping, not GPT-2's BPE.

Checks, beyond "every step runs":
  1. the byte stream is exactly the tokens' bytes, and chunk spans line up;
  2. (--wasm) dumping in resumable pieces (save, load, continue) gives the same p's as one long dump;
  3. (--wasm) serve's per-bit p's after a reset equal the frozen dump's, and a fast byte feed (B) reaches the same state as
     feeding bit by bit, which the HellaSwag scoring relies on;
  4. every arm trains, a stopped run resumes, all report the same trained target bytes;
  4a. a session deadline pauses training and it resumes; byte-budget packing; an out-of-memory error is retried;
  5. evaluation of A, B (C, D) and R (a fake OpenAI-format checkpoint) and the summary;
  7. a second size (GPT2_SIZE=16m) beside the first, and the summary's scaling table;
  8. the memory journal records its checks, and memory-revert puts an earlier memory version back;
  6. prep-data's Kaggle mode, reading OpenWebText parquet files one at a time (80 tiny local stand-ins).
"""
from __future__ import annotations

import argparse, json, os, shutil, struct, subprocess, sys
from pathlib import Path

import numpy as np

GD = Path(__file__).resolve().parents[1]                 # gdelta/
ROOT = GD.parent
TS_VALID = ROOT / "gcm" / "data" / "tinystories" / "TinyStoriesV2-GPT4-valid.txt"


def run(work, *args, check=True, **extra):
    env = {**os.environ, "PYTHONPATH": str(GD), "GDELTA_SMOKE": "1", **{k: str(v) for k, v in extra.items()}}
    r = subprocess.run([sys.executable, "-m", "gpt2.pipeline", *args, "--work", str(work)], cwd=GD, env=env,
                       capture_output=True, text=True)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-6:])
    print(f"$ {args[0]} {' '.join(args[1:])}\n{tail}\n", flush=True)
    if check and r.returncode:
        raise SystemExit(f"FAILED: {args}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r


def fake_openai_checkpoint(path: Path, vocab=257, d=32, layers=2, block=64):
    """A random GPT-2-shaped checkpoint with Hugging Face names and Conv1D (transposed) layouts."""
    rng = np.random.default_rng(0)
    t = {"wte.weight": (vocab, d), "wpe.weight": (block, d), "ln_f.weight": (d,), "ln_f.bias": (d,)}
    for i in range(layers):
        p = f"h.{i}."
        t.update({p + "ln_1.weight": (d,), p + "ln_1.bias": (d,), p + "ln_2.weight": (d,), p + "ln_2.bias": (d,),
                  p + "attn.c_attn.weight": (d, 3 * d), p + "attn.c_attn.bias": (3 * d,),
                  p + "attn.c_proj.weight": (d, d), p + "attn.c_proj.bias": (d,),
                  p + "mlp.c_fc.weight": (d, 4 * d), p + "mlp.c_fc.bias": (4 * d,),
                  p + "mlp.c_proj.weight": (4 * d, d), p + "mlp.c_proj.bias": (d,), p + "attn.bias": (1, 1, block, block)})
    header, blobs, off = {}, [], 0
    for k, shp in t.items():
        a = (rng.standard_normal(shp) * 0.02).astype(np.float32)
        header[k] = {"dtype": "F32", "shape": list(shp), "data_offsets": [off, off + a.nbytes]}
        blobs.append(a.tobytes())
        off += a.nbytes
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def check_cm(work: Path, Engine, _bits_script, _ints, serve_pass):
    """Checks 2 and 3, for the optional counters arm C: Grove-CM's dumps and its serve loop."""
    run(work, "prep-cm", "--mem", "16", "--piece-bytes", "500", "--shards", "1", "--procs", "2")

    # 2. pieces chained through save/load == one long dump
    eng = Engine(work)
    eng.run("dump", "--model", work / "warm.cm", "--in", work / "train.txt", "--out", work / "whole.u16")
    whole = np.fromfile(work / "whole.u16", dtype=np.uint16)
    parts = np.concatenate([np.fromfile(p, dtype=np.uint16) for p in sorted((work / "cm_train").glob("part_*.u16"))])
    n_parts = len(list((work / "cm_train").glob("part_*.u16")))
    assert n_parts > 1 and np.array_equal(whole, parts), "chained dump differs from the single dump"
    print(f"check 2 OK: {n_parts} chained pieces == one dump ({len(whole) // 8} bytes, bit-exact)\n")

    # 3. serve after reset == frozen dump; B feed == bit-by-bit feed
    val = (work / "val.txt").read_bytes()[:300]
    vp = np.fromfile(work / "val.u16", dtype=np.uint16)[: len(val) * 8]
    c, e = val[:200], val[200:300]
    script = ("R\n" + "".join(_bits_script(val)) + "R\nB " + c.hex() + "\n" + "".join(_bits_script(e))).encode()
    got = _ints(serve_pass(eng, work / "final.cm", script, "check"))
    assert np.array_equal(got[: len(val) * 8], vp), "serve p's differ from the frozen dump"
    assert np.array_equal(got[len(val) * 8:], vp[200 * 8:]), "B feed differs from bit-by-bit feed"
    print("check 3 OK: serve == frozen dump, and B feed == bit feed\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wasm", help="Grove-CM engine as wasm: also test the optional counters arm C and D")
    ap.add_argument("--work", default=str(GD / "gpt2" / "_smoke_work"))
    a = ap.parse_args()
    with_c = bool(a.wasm)
    if with_c:
        os.environ["GDELTA_WASM"] = str(Path(a.wasm).resolve())
    work = Path(a.work)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    src = work.parent / "_smoke_text.txt"
    src.write_bytes(TS_VALID.read_bytes()[:1_500_000])

    sys.path.insert(0, str(GD))
    os.environ["GDELTA_SMOKE"] = "1"
    from gpt2.pipeline import BLOCK, CHUNKS_PER_STEP, Engine, Tok, _bits_script, _ints, serve_pass

    tokens = BLOCK * CHUNKS_PER_STEP * 6                                  # 6 optimiser steps
    run(work, "prep-data", "--local-text", str(src), "--tokens", str(tokens), "--warm-bytes", "60000")

    # 1. same data: bytes == the tokens' bytes; every chunk's span is consistent
    tok = Tok()
    ids = np.fromfile(work / "train.tok", dtype=np.uint16)
    txt = (work / "train.txt").read_bytes()
    assert tok.decode_bytes(ids.tolist()) == txt, "train.txt is not the tokens' bytes"
    b = np.load(work / "train_chunks.npy")
    assert len(ids) == tokens + 1 and b[-1, 0] == tokens and b[-1, 2] == len(txt)
    assert all(tok.decode_bytes(ids[b[k, 0]: b[k + 1, 0] + 1].tolist()) == txt[b[k, 1]: b[k + 1, 2]]
               for k in range(len(b) - 1))
    print("check 1 OK: byte stream equals the token stream; chunk spans line up\n")

    if with_c:
        check_cm(work, Engine, _bits_script, _ints, serve_pass)
    else:
        print("checks 2-3 skipped: no --wasm (they test Grove-CM, which only the optional arm C uses)\n")

    # 4. train every arm; A stops after 2 steps and resumes
    arms = "ABCMGSKP" if with_c else "ABMGSKP"
    run(work, "train", "--arm", "A", "--stop-after", "2")
    # Kaggle's session deadline: B pauses (exit 5) after one step, then resumes with a byte budget (packed,
    # length-sorted micro-batches) and a simulated out-of-memory error that must be retried with smaller batches
    r = run(work, "train", "--arm", "B", check=False, GPT2_DEADLINE=1)
    assert r.returncode == 5 and "PAUSE" in r.stdout, (r.returncode, r.stdout[-500:])
    r = run(work, "train", "--arm", "B", GPT2_BYTE_BUDGET=1024, GPT2_FAKE_OOM=1)
    assert "out of memory" in r.stdout and "resumed B" in r.stdout, r.stdout[-800:]
    print("check 4a OK: deadline pause and resume, byte-budget packing, out-of-memory retry\n")
    for arm in arms:
        run(work, "train", "--arm", arm)
    import torch
    tb = {arm: torch.load(work / f"ckpt_{arm}.pt", weights_only=False)["totals"] for arm in arms}
    assert len({t["target_bytes"] for t in tb.values()}) == 1, tb
    print(f"check 4 OK: resume works; arms {arms} all trained on {tb['A']['target_bytes']:,} target bytes ({tb})\n")

    # 5. evaluation and summary
    fake_openai_checkpoint(work / "gpt2_openai.safetensors")
    for arm in ("ABCDMGSKPR" if with_c else "ABMGSKPR"):
        run(work, "evaluate", "--arm", arm)
    run(work, "summary")
    print((work / "results.md").read_text())
    r = run(work, "breakdown", "--arms", "ABKP", "--chunks", "6", "--bs", "2")
    bd = json.loads((work / "breakdown.json").read_text())
    assert abs(sum(v["share_of_tokens"] for k, v in bd["classes"].items() if k.startswith("recall")) - 1) < 1e-9, bd
    assert "K Grove-Delta + recall layer" in (work / "results.md").read_text()
    print(f"check 5b OK: breakdown splits {bd['tokens']} validation tokens into recall and position classes\n")

    # 8. the memory journal: checks were recorded; a manual revert puts an earlier version back in the checkpoint
    run(work, "memory-log", "--arm", "M")
    jn = json.loads((work / "memjournal_M" / "journal.json").read_text())
    assert len(jn["nodes"]) >= 2 and "0" in jn["versions"], jn
    run(work, "memory-revert", "--arm", "M", "--to", "0")
    st = torch.load(work / "ckpt_M.pt", weights_only=False)
    v0 = torch.load(work / "memjournal_M" / "v0.pt", weights_only=False)
    assert all(torch.equal(st["model"]["mem." + k], t) for k, t in v0.items()), "revert did not restore v0"
    assert (work / "ckpt_M.pre-revert.pt").exists() and st["memory_reverts"][-1]["to"] == 0
    print(f"check 8 OK: {len(jn['nodes'])} memory checks journaled; manual revert to version 0 restored it in the checkpoint\n")
    # 7. a second size: suffixed files, the same text, and a scaling table in the summary
    for arm in "AB":
        run(work, "train", "--arm", arm, GPT2_SIZE="16m")
        run(work, "evaluate", "--arm", arm, GPT2_SIZE="16m")
    run(work, "summary")
    md = (work / "results.md").read_text()
    assert (work / "ckpt_B_16m.pt").exists() and (work / "eval_A_16m.json").exists() and (work / "eval_A.json").exists()
    assert "## Scaling" in md and "| 16m |" in md and "| 124m |" in md, md
    print("check 7 OK: a second size trains and evaluates beside the first; the summary has a scaling table\n")
    check_parquet(work.parent / "w_parquet")
    print("SMOKE TEST PASSED")


def check_parquet(work: Path):
    """Check 6: prep-data's Kaggle mode (OpenWebText read file by file) on 80 tiny local parquet files."""
    import pandas as pd
    src = work.parent / "_fake_owt"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    stories = [d.strip() for d in TS_VALID.read_text(encoding="utf-8")[:1_500_000].split("<|endoftext|>") if d.strip()]
    for i in range(80):
        part = stories[i::80]
        pd.DataFrame({"text": [f"[file {i}] " + t for t in part]}).to_parquet(src / f"train-{i:05d}-of-00080.parquet")
    if work.exists():
        shutil.rmtree(work)
    from gpt2.pipeline import BLOCK, CHUNKS_PER_STEP
    run(work, "prep-data", "--owt-parquet", "20", "--tokens", str(BLOCK * CHUNKS_PER_STEP * 3), "--warm-bytes", "0",
        GPT2_OWT_BASE=src.as_posix())
    meta = json.loads((work / "meta.json").read_text())
    val_file = int(meta["source"].split("documents of file ")[1].split(";")[0])
    train_txt = (work / "train.txt").read_bytes()
    assert meta["val"]["docs"] == 20 and f"[file {val_file}]".encode() not in train_txt, meta
    val_ids = np.fromfile(work / "val.tok", dtype=np.uint16)
    from gpt2.pipeline import Tok
    n_eot = int((val_ids == Tok().eot).sum())                 # one <|endoftext|> per validation document
    assert n_eot == 20, f"validation has {n_eot} end-of-text tokens for 20 documents"
    assert meta["train"]["tokens"] == BLOCK * CHUNKS_PER_STEP * 3 + 1 and (work / "warm.txt").stat().st_size == 0
    print(f"check 6 OK: parquet mode: {meta['train']['tokens']:,} train tokens, 20 validation documents from file "
          f"{val_file}, which training never reads\n")


if __name__ == "__main__":
    main()
