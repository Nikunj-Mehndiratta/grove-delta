"""
pipeline.py - GPT-2 small (arm A) against Grove-Delta at ~124M dense parameters (arm B, no counters; arm C with
Grove-CM counters is optional), same data, on OpenWebText.

    python -m gpt2.pipeline prep-data   --work W [--tokens 2.5e9]        # download, split, tokenise, eval sets (CPU)
    python -m gpt2.pipeline prep-cm     --work W [--shards 1]            # arm C only: Grove-CM dumps (CPU, hours)
    python -m gpt2.pipeline kernel-check --work W                        # fla's delta-rule kernel vs the recurrence
    python -m gpt2.pipeline bench       --work W                         # full-size step timing on synthetic data
    python -m gpt2.pipeline train       --work W --arm A|B|C [--cap-usd X]  # resumes from W/ckpt_{arm}.pt
    GPT2_SIZE=16m|30m|51m|124m (default 124m) picks the size of both arms; other sizes' files get a suffix
    (ckpt_A_30m.pt, eval_B_16m.json), and every size trains on the same text.
    python -m gpt2.pipeline evaluate    --work W --arm A|B|C|D|R         # D = Grove-CM alone, R = OpenAI GPT-2 small
    python -m gpt2.pipeline breakdown   --work W --arms ABK             # bits per token by recall / position class
    python -m gpt2.pipeline summary     --work W                         # results.json + results.md

Run from gdelta/ (PYTHONPATH=gdelta) so that `gdelta.model` and `gdelta.run` (the 8M run's code, reused unchanged)
and this package both import.

Same data, exactly: the training text is cut into chunks of 1025 GPT-2 tokens that share their last token with the
next chunk (nanoGPT's x/y windows). Arm A trains on the tokens of each chunk; arm B (and C) trains on the bytes of
the same chunk, and its loss counts exactly the bytes of A's target tokens. Both arms visit the same chunks in the same
shuffled order, the same number per optimiser step, so after every step they have been trained on the same text.
Evaluation windows are built the same way, so both arms also see the same context for every scored byte.
"""
from __future__ import annotations

import argparse, copy, io, json, math, os, queue, shutil, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gdelta import model as M
from gdelta.run import Engine, find_ckpt, save_ckpt          # the 8M run's engine wrapper and checkpointing

from . import costs
from .models import (GPT, SIZE, SMOKE, TAG, adamw, amp_dtype, c_terms, enable_fla, gpt_config, kernel_check,
                     load_openai_gpt2, make_grove_delta, make_grove_mem, make_grove_recall, make_grove_slots, make_spacebyte, non_embedding,
                     FAST, apply_fast)
from .memory import MemoryJournal

LN2 = M.LN2
HERE = Path(__file__).resolve().parent
SEP_BYTE = 0                                    # the byte that stands for GPT-2's <|endoftext|> in the byte stream
BLOCK = gpt_config().block_size                 # 1024 (nanoGPT block_size)
CHUNKS_PER_STEP = 4 if SMOKE else 12 * 40       # nanoGPT config/train_gpt2.py: batch 12 x grad accum 5*8 = 491,520
A_MICRO = 2 if SMOKE else int(os.environ.get("GPT2_A_MICRO", "12"))   # nanoGPT batch_size = 12 per forward pass
C_MICRO = 2 if SMOKE else int(os.environ.get("GPT2_C_MICRO", "8"))      # windows per forward pass, arms B and C
C_CAP = 512 if SMOKE else int(os.environ.get("GPT2_C_CAP", "16384"))   # longest byte window B/C take (counted)
BYTE_BUDGET = int(os.environ.get("GPT2_BYTE_BUDGET", "0"))   # B/C: bytes per forward pass (T4); 0 = C_MICRO windows
BYTE_ARMS = "BCMGSKP"                           # byte arms: Grove-Delta B, C + Grove-CM, M + anchor map, S SpaceByte,
MEM_ARMS = "MG"                                 # G + 3D grid memory (gpt2/memory.py), K + recall layer (recall.py)
GD_ARMS = "BMGKP"                               # Grove-Delta family without counters (GPT2_FAST applies)
LR, MIN_LR = 6e-4, 6e-5                         # nanoGPT train.py learning_rate, min_lr
WARMUP = 2 if SMOKE else 700                    # llm.c #481 (-u 700), at most steps/10 (warmup_steps)
WEIGHT_DECAY, BETAS, CLIP = 0.1, (0.9, 0.95), 1.0   # nanoGPT weight_decay, beta1, beta2, grad_clip
DATA_SEED = 1337
OWT = "Skylion007/openwebtext"
HELLASWAG = "https://huggingface.co/datasets/Rowan/hellaswag/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet"
LAMBADA = ["https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl",
           "https://huggingface.co/datasets/EleutherAI/lambada_openai/resolve/main/data/lambada_test_en.jsonl"]
WIKITEXT = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-103-raw-v1/test/0000.parquet"
GPT2_WEIGHTS = "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ncpu() -> int:
    """CPUs to use: GPT2_PROCS (set by the Modal functions, since os.cpu_count() there can report the host's cores)."""
    return int(os.environ.get("GPT2_PROCS") or os.cpu_count() or 2)


def tmp_dir(work: Path) -> Path:
    """Scratch for piece files and serve scripts: local disk on Modal (GPT2_TMP), under W for the wasm engine."""
    t = work / "tmp" if os.environ.get("GDELTA_WASM") else Path(os.environ.get("GPT2_TMP", work / "tmp"))
    t.mkdir(parents=True, exist_ok=True)
    return t


# ---------------------------------------------------------------------------------------------------------------
# Tokeniser: GPT-2 BPE through tiktoken; a byte stand-in only for the local smoke test when tiktoken is missing
# ---------------------------------------------------------------------------------------------------------------

class Tok:
    def __init__(self):
        try:
            import tiktoken
            self.enc = tiktoken.get_encoding("gpt2")
            self.eot, self.vocab, self.name = self.enc.eot_token, self.enc.n_vocab, "tiktoken gpt2"
            lens = [len(self.enc.decode_single_token_bytes(i)) for i in range(self.vocab)]
        except ImportError:
            if not SMOKE:
                raise
            self.enc, self.eot, self.vocab, self.name = None, 256, 257, "byte stand-in (smoke only, no tiktoken)"
            lens = [1] * 257
        lens[self.eot] = 1                                            # <|endoftext|> <-> one SEP_BYTE
        self.lens = np.array(lens, dtype=np.int64)

    def encode(self, s: str) -> list[int]:
        return self.enc.encode_ordinary(s) if self.enc else list(s.encode("utf-8"))

    def decode_bytes(self, ids) -> bytes:
        return b"".join(bytes([SEP_BYTE]) if i == self.eot else
                        (self.enc.decode_single_token_bytes(i) if self.enc else bytes([i])) for i in ids)


_TOK = None


def _encode_docs(args):
    """Worker: docs -> (uint16 ids with <|endoftext|> after each doc, the same text as bytes, skipped count)."""
    texts, eot = args
    global _TOK
    if _TOK is None:
        _TOK = Tok()
    ids, chunks, skipped = [], [], 0
    for t in texts:
        try:
            b = t.encode("utf-8")
            d = _TOK.encode(t)
        except Exception:
            skipped += 1
            continue
        if int(_TOK.lens[d].sum()) != len(b):                       # token bytes must rebuild the text exactly
            skipped += 1
            continue
        ids.extend(d)
        chunks.append(b)
        if eot:
            ids.append(_TOK.eot)
            chunks.append(bytes([SEP_BYTE]))
    return np.array(ids, dtype=np.uint16), b"".join(chunks), skipped


class StreamWriter:
    """Writes NAME.tok (uint16), NAME.txt (the identical text as bytes) and NAME_chunks.npy: for every chunk boundary
    token (index 0, BLOCK, 2*BLOCK, ... and the last token) its [index, start byte, end byte]. Chunk k covers tokens
    b_k..b_{k+1} inclusive; its bytes are [start_k, end_{k+1}) and its targets start at end_k."""

    def __init__(self, work: Path, name: str, lens: np.ndarray, limit: int | None = None):
        self.work, self.name, self.lens, self.limit = work, name, lens, limit
        self.ftok, self.ftxt = open(work / f"{name}.tok", "wb"), open(work / f"{name}.txt", "wb")
        self.n, self.nbytes, self.bounds, self.last, self.skipped, self.docs = 0, 0, [], None, 0, 0

    @property
    def full(self) -> bool:
        return self.limit is not None and self.n >= self.limit

    def add(self, ids: np.ndarray, data: bytes, skipped: int = 0, docs: int = 0):
        self.skipped += skipped
        self.docs += docs
        if self.full or len(ids) == 0:
            return
        if self.limit is not None and self.n + len(ids) > self.limit:
            ids = ids[: self.limit - self.n]
        ln = self.lens[ids.astype(np.int64)]
        starts = self.nbytes + np.cumsum(ln) - ln
        g = self.n + np.arange(len(ids))
        sel = np.nonzero(g % BLOCK == 0)[0]
        self.bounds += [(int(g[i]), int(starts[i]), int(starts[i] + ln[i])) for i in sel]
        self.last = (int(g[-1]), int(starts[-1]), int(starts[-1] + ln[-1]))
        nb = int(ln.sum())
        self.ftok.write(ids.astype(np.uint16).tobytes())
        self.ftxt.write(data[:nb])
        self.n += len(ids)
        self.nbytes += nb

    def close(self) -> dict:
        self.ftok.close(), self.ftxt.close()
        if self.last and (not self.bounds or self.bounds[-1][0] != self.last[0]):
            self.bounds.append(self.last)
        b = np.array(self.bounds, dtype=np.int64)
        np.save(self.work / f"{self.name}_chunks.npy", b)
        return {"tokens": self.n, "bytes": self.nbytes, "chunks": len(b) - 1, "docs": self.docs,
                "skipped_docs": self.skipped, "bytes_per_token": self.nbytes / max(1, self.n),
                "target_bytes": int(b[-1, 2] - b[0, 2]) if len(b) > 1 else 0}


def bounded_imap(pool, fn, items, inflight: int):
    """Ordered pool map that keeps only `inflight` tasks queued, so stopping early does not read the whole corpus
    (Pool.imap's feeder thread would)."""
    from collections import deque
    pending = deque()
    for x in items:
        pending.append(pool.apply_async(fn, (x,)))
        if len(pending) >= inflight:
            yield pending.popleft().get()
    while pending:
        yield pending.popleft().get()


def _fetch(url: str, out: Path):
    req = urllib.request.Request(url, headers={"User-Agent": "gdelta-gpt2-eval"})
    with urllib.request.urlopen(req, timeout=300) as r, open(out, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def cmd_prep_data(a):
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    tok = Tok()
    meta = {"tokenizer": tok.name, "block": BLOCK, "chunks_per_step": CHUNKS_PER_STEP}
    steps = int(a.tokens) // (BLOCK * CHUNKS_PER_STEP)
    need = steps * CHUNKS_PER_STEP * BLOCK + 1                        # the last chunk's shared final token
    meta.update(steps=steps, train_tokens_target=need - 1)
    if not (work / "train_chunks.npy").exists():
        if a.local_text:                                              # smoke test: any local text with separators
            docs = [d.strip() for d in Path(a.local_text).read_text(encoding="utf-8").split("<|endoftext|>")]
            docs = [d for d in docs if d]
            rng = np.random.default_rng(2357)
            rng.shuffle(docs)
            n_val = max(4, len(docs) // 200)
            val_docs, train_docs = docs[:n_val], docs[n_val:]
            source = f"local file {a.local_text}"
            batches = lambda lst, s: ((lst[i:i + 200]) for i in range(s, len(lst), 200))   # noqa: E731
        elif a.owt_parquet:                                           # Kaggle: only the files needed
            train_docs, val_docs, source = owt_parquet_docs(work, a.owt_parquet)
            # training: an iterator that already yields lists of 2,000 documents; validation: a plain list
            batches = lambda d, s: (d[i:i + 2000] for i in range(s, len(d), 2000)) if isinstance(d, list) else d  # noqa: E731
        else:
            from datasets import load_dataset
            log("loading", OWT, "(about 24 GB of parquet)")
            ds = load_dataset(OWT, split="train", num_proc=min(16, ncpu()))
            sp = ds.train_test_split(test_size=0.0005, seed=2357, shuffle=True)    # nanoGPT prepare.py's split
            train_docs, val_docs = sp["train"], sp["test"]
            source = f"{OWT} (Hugging Face), train_test_split(test_size=0.0005, seed=2357) as nanoGPT prepare.py"
            batches = lambda d, s: (d[i:i + 2000]["text"] for i in range(s, len(d), 2000))   # noqa: E731
        meta["source"] = source
        from multiprocessing import Pool
        procs = 1 if SMOKE else max(1, ncpu() - 1)
        with Pool(procs) as pool:
            log(f"tokenising training documents until {need:,} tokens")
            w = StreamWriter(work, "train", tok.lens, limit=need)
            used = 0
            for ids, data, sk in bounded_imap(pool, _encode_docs, ((b, True) for b in batches(train_docs, 0)), 2 * procs):
                n_docs = 200 if a.local_text else 2000
                w.add(ids, data, sk, n_docs)
                used += n_docs
                if w.full:
                    break
            meta["train"] = w.close()
            if meta["train"]["tokens"] < need:
                raise RuntimeError(f"corpus ran out: {meta['train']['tokens']:,} < {need:,} tokens")
            log("train:", meta["train"])
            # Grove-CM warm-up text: the next documents, disjoint from training (as the 8M run's warm shard)
            with open(work / "warm.txt", "wb") as f:
                nb = 0
                for ids, data, sk in [] if a.warm_bytes <= 0 else bounded_imap(pool, _encode_docs, ((b, True) for b in batches(train_docs, used)), 2 * procs):
                    f.write(data)
                    nb += len(data)
                    if nb >= a.warm_bytes:
                        break
            meta["warm_bytes"] = nb
            wv = StreamWriter(work, "val", tok.lens)
            for ids, data, sk in bounded_imap(pool, _encode_docs, ((b, True) for b in batches(val_docs, 0)), 2 * procs):
                wv.add(ids, data, sk, 0)
            meta["val"] = wv.close()
            meta["val"]["docs"] = len(val_docs)
            log("val:", meta["val"])
    else:
        meta.update(json.loads((work / "meta.json").read_text()))
    if not (work / "wikitext_chunks.npy").exists():
        meta.update(prep_evals(work, tok, a.local_text))
    (work / "meta.json").write_text(json.dumps(meta, indent=1))
    log("prep-data done")


OWT_FILES = 80
OWT_BASE = os.environ.get("GPT2_OWT_BASE",
                          "https://huggingface.co/datasets/Skylion007/openwebtext/resolve/main/plain_text")


def owt_parquet_docs(work: Path, n_val: int):
    """OpenWebText without the 24 GB download: its 80 parquet files are taken in an order fixed by seed 2357, the
    last file in that order gives the validation documents (the first n_val after a seeded shuffle) and the others
    are read one at a time, documents shuffled within each file, until training has enough tokens (0.5B tokens is
    about 6 files). A deviation from nanoGPT's split of the whole corpus, needed on Kaggle's disk."""
    import pandas as pd
    order = np.random.default_rng(2357).permutation(OWT_FILES)
    tmp = tmp_dir(work)

    def read(i):
        name = f"train-{i:05d}-of-{OWT_FILES:05d}.parquet"
        src = f"{OWT_BASE}/{name}"
        if "://" in src:
            _fetch(src, tmp / name)
            src = tmp / name
        docs = pd.read_parquet(src, columns=["text"])["text"].tolist()
        if Path(src).parent == tmp:
            Path(src).unlink()
        np.random.default_rng(2357 + int(i)).shuffle(docs)
        return docs

    val = read(order[-1])[:n_val]

    def train_iter():
        for i in order[:-1]:
            log(f"OpenWebText parquet file {i}")
            docs = read(i)
            for j in range(0, len(docs), 2000):
                yield docs[j:j + 2000]

    source = (f"{OWT} parquet files in seeded order {order[:8].tolist()}...; validation: {n_val} documents of file "
              f"{order[-1]}; documents shuffled within each file")
    return train_iter(), val, source


def prep_evals(work: Path, tok: Tok, local_text: str | None) -> dict:
    """HellaSwag validation, LAMBADA (OpenAI version) test, WikiText-103 raw test, normalised to small files."""
    info = {}
    if local_text or SMOKE:                                           # smoke: stand-ins built from held-out text
        val = (work / "val.txt").read_bytes().decode("utf-8", "ignore").replace("\x00", "\n")
        sents = [s.strip()[:24] for s in val.replace("\n", " ").split(".") if len(s.strip()) > 20]   # fit 64
        rng = np.random.default_rng(0)
        hs = [{"ctx": sents[i], "endings": [sents[i + 1]] + [sents[j] for j in rng.integers(0, len(sents), 3)],
               "label": 0} for i in range(0, min(len(sents) - 1, 24), 2)]
        lam = [{"text": " ".join(sents[i:i + 3]).rstrip(".")} for i in range(0, min(len(sents) - 3, 30), 3)]
        wiki = val[: 6000]
        info["eval_sources"] = "smoke stand-ins built from the held-out text"
    else:
        import pandas as pd
        t = tmp_dir(work)
        _fetch(HELLASWAG, t / "hs.parquet")
        df = pd.read_parquet(t / "hs.parquet")
        hs = [{"ctx": r["ctx"], "endings": list(r["endings"]), "label": int(r["label"])} for _, r in df.iterrows()]
        lam = None
        for url in LAMBADA:
            try:
                _fetch(url, t / "lambada.jsonl")
                lam = [json.loads(l) for l in (t / "lambada.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                info["lambada_source"] = url
                break
            except Exception as e:
                log("LAMBADA source failed:", url, type(e).__name__)
        if lam is None:
            raise RuntimeError("no LAMBADA source reachable")
        _fetch(WIKITEXT, t / "wiki.parquet")
        wiki = "".join(pd.read_parquet(t / "wiki.parquet")["text"].tolist())
        info["eval_sources"] = {"hellaswag": HELLASWAG, "wikitext": WIKITEXT}
    with open(work / "hellaswag.jsonl", "w", encoding="utf-8") as f:
        for r in hs:
            f.write(json.dumps(r) + "\n")
    with open(work / "lambada.jsonl", "w", encoding="utf-8") as f:
        for r in lam:
            f.write(json.dumps({"text": r["text"]}) + "\n")
    w = StreamWriter(work, "wikitext", tok.lens)
    ids, data, _ = _encode_docs(([wiki], False))
    w.add(ids, data)
    info["wikitext"] = w.close()
    info["wikitext"]["words"] = len(wiki.split())
    info["hellaswag_n"], info["lambada_n"] = len(hs), len(lam)
    log("eval sets:", {k: v for k, v in info.items() if k != "eval_sources"})
    return info


def hellaswag_items(work: Path):
    """(context bytes, [ending bytes x4], label, context text, [ending text]) as llm.c dev/data/hellaswag.py renders
    them: the ending is " " + ending, no <|endoftext|> prefix."""
    for line in (work / "hellaswag.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        ends = [" " + e for e in r["endings"]]
        yield r["ctx"].encode(), [e.encode() for e in ends], r["label"], r["ctx"], ends


def lambada_items(work: Path):
    """(context, target) with the target " " + the last word, as lm-evaluation-harness splits LAMBADA."""
    for line in (work / "lambada.jsonl").read_text(encoding="utf-8").splitlines():
        text = json.loads(line)["text"]
        ctx, word = text.rsplit(" ", 1)
        yield ctx, " " + word


# ---------------------------------------------------------------------------------------------------------------
# prep-cm: Grove-CM warm-up, a learning-on dump over the training text in resumable pieces, frozen dumps over the
# evaluation text (the 8M run's prep flow, scaled out)
# ---------------------------------------------------------------------------------------------------------------

class Parts:
    """Reads Grove-CM p's [n, 8] for a byte range from the per-piece dump files W/cm_train/part_*.u16."""

    def __init__(self, work: Path):
        self.parts = []
        for j in sorted((work / "cm_train").glob("part_*.json")):
            info = json.loads(j.read_text())
            self.parts.append((info["start"], info["start"] + info["bytes"], j.with_suffix(".u16")))
        self.starts = np.array([p[0] for p in self.parts], dtype=np.int64)
        self.maps = {}

    def _map(self, i):
        if i not in self.maps:
            self.maps[i] = np.memmap(self.parts[i][2], dtype=np.uint16, mode="r").reshape(-1, 8)
        return self.maps[i]

    def read(self, s: int, e: int) -> np.ndarray:
        out = np.empty((e - s, 8), dtype=np.uint16)
        i = int(np.searchsorted(self.starts, s, side="right") - 1)
        pos = s
        while pos < e:
            ps, pe, _ = self.parts[i]
            take = min(e, pe) - pos
            out[pos - s: pos - s + take] = self._map(i)[pos - ps: pos - ps + take]
            pos += take
            i += 1
        return out


def _dump_shard(eng: Engine, work: Path, pieces: list[int], piece_bytes: int, total: int):
    txt = np.memmap(work / "train.txt", dtype=np.uint8, mode="r")
    d, sd = work / "cm_train", work / "cm_state"
    state = work / "warm.cm"
    todo = []
    for i in pieces:
        if (d / f"part_{i:05d}.json").exists():
            if (sd / f"after_{i:05d}.cm").exists():
                state = sd / f"after_{i:05d}.cm"
            continue
        todo.append(i)
    t = tmp_dir(work)
    for i in todo:
        s, e = i * piece_bytes, min(total, (i + 1) * piece_bytes)
        piece = t / f"piece_{i:05d}.txt"
        piece.write_bytes(np.asarray(txt[s:e]).tobytes())
        new = sd / f"after_{i:05d}.cm"
        out = d / f"part_{i:05d}.u16.tmp"
        r = eng.run("dump", "--model", state, "--in", piece, "--out", out, "--save", new)
        os.replace(out, d / f"part_{i:05d}.u16")
        (d / f"part_{i:05d}.json").write_text(json.dumps({"start": s, "bytes": e - s, **r}))
        piece.unlink()
        if state.name != "warm.cm":
            state.unlink(missing_ok=True)
        state = new
        log(f"Grove-CM piece {i}: {e - s:,} bytes, {r['bpc']:.4f} bpc, {r['seconds']:.0f} s")
    return state


def serve_pass(eng: Engine, model: Path, script: bytes, tag: str) -> bytes:
    """Run the engine's frozen `serve` loop on a whole script given as stdin (no interactive pipe: works natively
    and under Node's WASI)."""
    t = tmp_dir(eng.work)
    sp, op = t / f"{tag}.script", t / f"{tag}.out"
    sp.write_bytes(script)
    with open(sp, "rb") as fi, open(op, "wb") as fo:
        r = subprocess.run(eng.cmd("serve", "--model", eng._p(model)), stdin=fi, stdout=fo, stderr=subprocess.PIPE)
    if r.returncode:
        raise RuntimeError(f"serve failed: {r.stderr[-2000:]}")
    out = op.read_bytes()
    sp.unlink(), op.unlink()
    return out


def _bits_script(data: bytes) -> list[str]:
    out = []
    for c in data:
        for k in range(7, -1, -1):
            out.append(f"p\nu {(c >> k) & 1}\n")
    return out


def _ints(out: bytes) -> np.ndarray:
    body = b"\n".join(l for l in out.split(b"\n") if l and l != b"ok")
    return np.fromstring(body, dtype=np.int64, sep="\n") if body else np.zeros(0, np.int64)   # noqa: NPY


def cm_hellaswag(eng: Engine, work: Path, model: Path, procs: int) -> np.ndarray:
    """Frozen Grove-CM p's for every HellaSwag context once, then each ending after a reset and a fast byte feed of
    its context. Output order: per example, context bytes then the 4 endings' bytes. Each example starts from the
    same frozen state, so no example sees another's text."""
    items = list(hellaswag_items(work))

    def script(sub):
        s = []
        for c, ends, *_ in sub:
            s.append("R\n")
            s += _bits_script(c)
            for e in ends:
                s.append("R\nB " + c.hex() + "\n")
                s += _bits_script(e)
        return "".join(s).encode()

    groups = np.array_split(np.arange(len(items)), max(1, procs))
    with ThreadPoolExecutor(len(groups)) as ex:
        outs = list(ex.map(lambda gi: _ints(serve_pass(eng, model, script([items[i] for i in groups[gi]]), f"hs{gi}")),
                           range(len(groups))))
    p = np.concatenate(outs).astype(np.uint16)
    want = sum(len(c) + sum(len(e) for e in ends) for c, ends, *_ in items) * 8
    assert len(p) == want, (len(p), want)
    return p.reshape(-1, 8)


def cm_lambada(eng: Engine, work: Path, model: Path, procs: int):
    """Frozen p's over each LAMBADA context + target, and Grove-CM's full next-byte distribution before each target
    byte (for greedy accuracy)."""
    items = [(c.encode(), t.encode()) for c, t in lambada_items(work)]
    for c, _ in items:
        assert len(c) < 60000, "context too long for one serve line"

    def pscript(sub):
        return "".join("R\n" + "".join(_bits_script(c + t)) for c, t in sub).encode()

    def dscript(sub):
        return "".join("R\nB " + c.hex() + "\n" + "".join(f"D\nB {b:02x}\n" for b in t) for c, t in sub).encode()

    groups = np.array_split(np.arange(len(items)), max(1, procs))
    with ThreadPoolExecutor(len(groups)) as ex:
        ps = list(ex.map(lambda gi: _ints(serve_pass(eng, model, pscript([items[i] for i in groups[gi]]), f"lp{gi}")),
                         range(len(groups))))
        ds = list(ex.map(lambda gi: serve_pass(eng, model, dscript([items[i] for i in groups[gi]]), f"ld{gi}"),
                         range(len(groups))))
    p = np.concatenate(ps).astype(np.uint16).reshape(-1, 8)
    dists = [np.array(l.split(), dtype=np.float64) for o in ds for l in o.split(b"\n") if l and l != b"ok"]
    dist = np.stack(dists).astype(np.float32)
    assert len(p) == sum(len(c) + len(t) for c, t in items) and len(dist) == sum(len(t) for _, t in items)
    return p, dist


def cmd_prep_cm(a):
    work = Path(a.work)
    eng = Engine(work)
    eng.build(Path(a.engine_src))
    (work / "cm_train").mkdir(exist_ok=True)
    (work / "cm_state").mkdir(exist_ok=True)
    info = json.loads((work / "prep_cm.json").read_text()) if (work / "prep_cm.json").exists() else {}
    total = (work / "train.txt").stat().st_size
    n_pieces = math.ceil(total / a.piece_bytes)
    if not (work / "final.cm").exists():
        if not (work / "warm.cm").exists():
            log("Grove-CM warm-up on", (work / "warm.txt").stat().st_size, "bytes")
            info["warm"] = eng.run("train", "--in", work / "warm.txt", "--model", work / "warm.cm", "--mem", str(a.mem))
        shards = [list(s) for s in np.array_split(np.arange(n_pieces), min(a.shards, n_pieces))]
        log(f"Grove-CM dump, learning on, over {total:,} training bytes: {n_pieces} pieces in {len(shards)} shard(s)")
        t0 = time.time()
        with ThreadPoolExecutor(len(shards)) as ex:
            finals = list(ex.map(lambda sh: _dump_shard(eng, work, [int(i) for i in sh], a.piece_bytes, total), shards))
        info["train_dump"] = {"pieces": n_pieces, "shards": len(shards), "seconds": time.time() - t0,
                              "bits": sum(json.loads(p.read_text())["bits"] for p in (work / "cm_train").glob("part_*.json"))}
        info["train_dump"]["bpc"] = info["train_dump"]["bits"] / total
        shutil.copy(finals[-1], work / "final.cm.tmp")              # the model after the last piece of the last shard
        os.replace(work / "final.cm.tmp", work / "final.cm")
        for f in finals:
            f.unlink(missing_ok=True)
        (work / "prep_cm.json").write_text(json.dumps(info, indent=1))
    final = work / "final.cm"
    for name in ("val", "wikitext"):
        if not (work / f"{name}.u16").exists():
            info[f"{name}_frozen"] = eng.run("dump", "--model", final, "--in", work / f"{name}.txt", "--out",
                                             work / f"{name}.u16.tmp", "--frozen")
            os.replace(work / f"{name}.u16.tmp", work / f"{name}.u16")
    if "val_score_check" not in info and "val_frozen" in info:
        info["val_score_check"] = eng.run("score", "--model", final, "--in", work / "val.txt", "--frozen")
        ok = abs(info["val_frozen"]["bits"] - info["val_score_check"]["bits"]) < 1.0
        info["dump_matches_score"] = ok
        if not ok:
            raise RuntimeError(f"dumped bits {info['val_frozen']['bits']} != score {info['val_score_check']['bits']}")
    procs = a.procs or max(1, ncpu() - 1)
    if not (work / "hellaswag_cm.npy").exists():
        t0 = time.time()
        np.save(work / "hellaswag_cm.npy", cm_hellaswag(eng, work, final, procs))
        info["hellaswag_cm_seconds"] = time.time() - t0
    if not (work / "lambada_cm.npz").exists():
        p, dist = cm_lambada(eng, work, final, procs)
        np.savez(work / "lambada_cm.npz", p=p, dist=dist)
    (work / "prep_cm.json").write_text(json.dumps(info, indent=1))
    log("prep-cm done", {k: v.get("bpc") for k, v in info.items() if isinstance(v, dict) and "bpc" in v})


# ---------------------------------------------------------------------------------------------------------------
# Batches: the same chunks for both arms
# ---------------------------------------------------------------------------------------------------------------

class Corpus:
    def __init__(self, work: Path, name: str, arm: str, cm: str | None = None):
        self.b = np.load(work / f"{name}_chunks.npy")
        self.K = len(self.b) - 1
        self.tok = np.memmap(work / f"{name}.tok", dtype=np.uint16, mode="r") if arm in "AR" else None
        self.txt = np.memmap(work / f"{name}.txt", dtype=np.uint8, mode="r") if arm in BYTE_ARMS else None
        self.cm = None
        if arm == "C":
            self.cm = Parts(work) if cm == "parts" else np.memmap(work / f"{cm}.u16", dtype=np.uint16,
                                                                  mode="r").reshape(-1, 8)
        self.lost = 0

    def target_bytes(self, ks) -> int:
        return int(sum(self.b[k + 1, 2] - self.b[k, 2] for k in ks))

    def tokens(self, ks):
        rows = [np.asarray(self.tok[self.b[k, 0]: self.b[k + 1, 0] + 1], dtype=np.int64) for k in ks]
        L = max(len(r) for r in rows)
        t = np.zeros((len(rows), L), dtype=np.int64)
        m = np.zeros((len(rows), L - 1), dtype=bool)
        for j, r in enumerate(rows):
            t[j, : len(r)] = r
            m[j, : len(r) - 1] = True
        return torch.from_numpy(t), torch.from_numpy(m)

    def cm_rows(self, s, e):
        return self.cm.read(s, e) if isinstance(self.cm, Parts) else np.asarray(self.cm[s:e])

    def bytes_(self, ks, cap: int | None = C_CAP):
        """Arm B/C windows: bytes [start_k, end_{k+1}), targets from end_k (exactly the bytes of A's targets).
        The counter rows are None for arm B."""
        rows = []
        for k in ks:
            s, t0, e = int(self.b[k, 1]), int(self.b[k, 2]), int(self.b[k + 1, 2])
            if cap and e - s > cap:
                s2 = e - cap
                self.lost += max(0, min(e, s2 + 1) - t0)
                s = s2
            rows.append((s, t0, e))
        L = max(e - s for s, _, e in rows)
        L = (L + 511) // 512 * 512 if "bucket" in FAST else (L + 63) // 64 * 64
        x = np.zeros((len(rows), L), dtype=np.int64)
        cm = np.full((len(rows), L, 8), 2048, dtype=np.int64) if self.cm is not None else None
        m = np.zeros((len(rows), L - 1), dtype=bool)
        for j, (s, t0, e) in enumerate(rows):
            x[j, : e - s] = self.txt[s:e]
            if cm is not None:
                cm[j, : e - s] = self.cm_rows(s, e)
            m[j, max(0, t0 - s - 1): e - s - 1] = True
        return torch.from_numpy(x), (torch.from_numpy(cm) if cm is not None else None), torch.from_numpy(m)


def to_dev(batch, dev, **kw):
    return tuple(None if z is None else z.to(dev, **kw) for z in batch)


def warmup_steps(steps: int) -> int:
    """700 warmup steps (llm.c discussion #481, a 19,073-step run), but at most a tenth of a shorter run: the Kaggle
    run (0.5B tokens) has only 1,017 steps. GPT2_WARMUP overrides."""
    if os.environ.get("GPT2_WARMUP"):
        return int(os.environ["GPT2_WARMUP"])
    return WARMUP if SMOKE else min(WARMUP, max(1, steps // 10))


def get_lr(it: int, steps: int) -> float:
    """nanoGPT train.py get_lr: linear warmup, then cosine to min_lr at lr_decay_iters (= the whole run here)."""
    wu = warmup_steps(steps)
    if it < wu:
        return LR * (it + 1) / (wu + 1)
    if it > steps:
        return MIN_LR
    ratio = (it - wu) / max(1, steps - wu)
    return MIN_LR + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (LR - MIN_LR)


# ---------------------------------------------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------------------------------------------

NEW_MEMORY_STATE = ("mem.decay", "mem.tau", "mem._extra_state")


def load_model_state(net, sd: dict):
    """Strict load, except that checkpoints written before the memory gained its evolving settings (decay, tau) and
    branches load into the current model with those at their defaults (0.99 and 0.05, the values the old code used)."""
    res = net.load_state_dict(sd, strict=False)
    bad_missing = [k for k in res.missing_keys if not k.endswith(NEW_MEMORY_STATE)]
    if bad_missing or res.unexpected_keys:
        raise RuntimeError(f"checkpoint does not match the model: missing {bad_missing[:5]}, unexpected "
                           f"{res.unexpected_keys[:5]}")
    if res.missing_keys:
        log(f"loaded an older checkpoint; new memory settings start at their defaults: {res.missing_keys}")


def make_arm(arm: str):
    if arm in MEM_ARMS:
        return make_grove_mem("anchor" if arm == "M" else "grid")
    if arm == "S":
        return make_spacebyte()
    if arm == "K":
        return make_grove_recall()
    if arm == "P":
        return make_grove_slots()
    return GPT() if arm == "A" else make_grove_delta(counters=(arm == "C"))


def use_fla_from_env():
    if os.environ.get("GDELTA_FLA") == "1":
        enable_fla()


def byte_groups(data: Corpus, ks, budget: int, micro: int):
    """Micro-batches for arms B/C. With a byte budget (GPT2_BYTE_BUDGET, set on 16 GB T4s), windows are sorted by
    length and packed so that windows x padded length stays within the budget; otherwise fixed groups of `micro`."""
    if not budget:
        return [ks[i:i + micro] for i in range(0, len(ks), micro)]
    cap = C_CAP or 1 << 62
    ln = {int(k): min(cap, int(data.b[k + 1, 2] - data.b[k, 1])) for k in ks}
    groups, cur = [], []
    for k in sorted(ks, key=lambda k: ln[int(k)]):
        L = (ln[int(k)] + 63) // 64 * 64
        if cur and (len(cur) + 1) * L > budget:
            groups.append(cur)
            cur = []
        cur.append(k)
    return groups + ([cur] if cur else [])


def split_batch(batch):
    """Halve a micro-batch by rows (used after a CUDA out-of-memory error)."""
    n = batch[0].shape[0]
    if n < 2:
        return [batch]
    h = n // 2
    return [tuple(None if z is None else z[:h] for z in batch), tuple(None if z is None else z[h:] for z in batch)]


def cmd_train(a):
    work, arm = Path(a.work), a.arm
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fla_from_env()
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = Corpus(work, "train", arm, "parts" if arm == "C" else None)
    steps = data.K // CHUNKS_PER_STEP
    perm = np.random.default_rng(DATA_SEED).permutation(data.K)      # the same order for both arms
    net = make_arm(arm).to(dev)
    opt = adamw(net, LR, WEIGHT_DECAY, BETAS, dev.type)
    dt = amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dt == torch.float16))   # nanoGPT train.py
    step, elapsed, hist, tot = 0, 0.0, [], {"target_bytes": 0, "tokens": 0, "lost_bytes": 0}
    name = arm + TAG                                                  # A, B_16m, ...
    ck = find_ckpt(work, name)
    if ck:
        st = torch.load(ck, map_location="cpu", weights_only=False)
        load_model_state(net, st["model"])
        opt.load_state_dict(st["opt"])
        if st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        step, elapsed, hist, tot = st["step"], st["elapsed"], st["hist"], st["totals"]
        if st.get("done"):
            log(f"arm {arm} already finished at step {step}")
            if ck.parent != work:                                     # found under /kaggle/input: bring it here
                shutil.copy(ck, work / f"ckpt_{name}.pt")
            return
        log(f"resumed {arm} from {ck} at step {step}, {elapsed / 3600:.2f} h")
    if arm in GD_ARMS:
        net = apply_fast(net)                                         # GPT2_FAST (same maths, faster kernels)
    compiled = arm == "A" and dev.type == "cuda" and not a.no_compile and os.environ.get("GPT2_COMPILE", "1") == "1"
    fwd = torch.compile(net) if compiled else net                     # nanoGPT compile = True
    micro = A_MICRO if arm == "A" else C_MICRO
    budget = 0 if arm == "A" else BYTE_BUDGET
    n_params = net.dense_params()
    deadline = float(os.environ.get("GPT2_DEADLINE") or 0)
    every = int(os.environ.get("GPT2_MEM_JOURNAL_EVERY", "2" if SMOKE else "50"))
    journal = (MemoryJournal(work, name, n_branches=int(os.environ.get("GPT2_MEM_BRANCHES", "2")))
               if arm in MEM_ARMS and every > 0 else None)
    if journal is not None and journal.meta["nodes"] and not any("spawned" in nd for nd in journal.meta["nodes"]):
        journal.n_branches = 0                                        # a run started without evolving branches
        log(f"arm {arm}: this run began before evolving branches existed; it continues without them "
            f"(keep / revert / blend only) so the whole run follows one rule")
    log(f"arm {arm} ({SIZE}): {n_params:,} dense params, {steps} steps x {CHUNKS_PER_STEP} chunks, "
        + (f"byte budget {budget:,}" if budget else f"micro {micro}")
        + f", warmup {warmup_steps(steps)}, {dev}, {str(dt).split('.')[-1] if dev.type == 'cuda' else 'float32'}"
        + (f", fast {','.join(sorted(FAST))}" if FAST and arm in GD_ARMS else "")
        + f", compile {compiled}")

    def make_step(s):
        ks = perm[s * CHUNKS_PER_STEP:(s + 1) * CHUNKS_PER_STEP]
        lost0 = data.lost
        if arm == "A":
            mb = [data.tokens(ks[i:i + micro]) for i in range(0, len(ks), micro)]
        else:
            mb = [data.bytes_(g) for g in byte_groups(data, ks, budget, micro)]
        return s, mb, data.target_bytes(ks), data.lost - lost0

    q: queue.Queue = queue.Queue(maxsize=2)

    def producer():
        for s in range(step, steps):
            q.put(make_step(s))
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    usd_h = costs.train_usd_per_hour()
    t0 = time.time() - elapsed
    attempt_start, last_ck, guard_t, first = time.time(), time.time(), None, step
    amp = dict(device_type=dev.type, dtype=dt, enabled=dev.type == "cuda")

    def save(done=False):
        save_ckpt(work, name, {"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                              "step": step, "elapsed": time.time() - t0, "hist": hist, "totals": tot, "done": done,
                              "dense_params": n_params, "steps": steps, "size": SIZE})

    def run_step(mb, n_tgt):
        """Forward and backward over the step's micro-batches. The loss is the sum over every target in the step
        divided by their number (mean bits or nats per target), so micro-batches of any size weigh correctly."""
        loss_sum, stat, ntok = 0.0, 0.0, 0
        for batch in mb:
            if os.environ.get("GPT2_FAKE_OOM") == "1":               # test hook for the out-of-memory retry
                os.environ["GPT2_FAKE_OOM"] = "0"
                raise torch.cuda.OutOfMemoryError("fake")
            with torch.autocast(**amp):
                if arm == "A":
                    t, m = to_dev(batch, dev, non_blocking=True)
                    logits = fwd(t[:, :-1])
                    per = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), t[:, 1:].reshape(-1),
                                          reduction="none")[m.reshape(-1)]
                    ntok += int(m.sum())
                else:
                    x, cm, m = to_dev(batch, dev, non_blocking=True)
                    per = c_terms(net, x, cm, m)[0]
                loss = per.sum() / n_tgt
            scaler.scale(loss).backward()
            loss_sum += loss.item()
            stat += per.sum().item()
        return loss_sum, stat, ntok

    while True:
        item = q.get()
        if item is None:
            break
        s, mb, tbytes, lost = item
        lr = get_lr(s, steps)
        for g in opt.param_groups:
            g["lr"] = lr
        n_tgt = sum(int(b[-1].sum()) for b in mb)                    # the masks are last in every batch tuple
        if journal is not None and s > 0 and s % every == 0:
            probe_batch = to_dev(mb[len(mb) // 2], dev)               # not trained on yet: a fair check

            def probe():
                net.eval()                                            # frozen memory: no writes while probing
                with torch.no_grad(), torch.autocast(**amp):
                    v = c_terms(net, *probe_batch)[0].mean().item()
                net.train()
                return v
            node = journal.check(s, net.mem, probe)
            log(f"{arm} memory check at step {s}: chose {node['chosen']} "
                + str({k: round(v, 4) for k, v in node["branches"].items()}) + f" -> version {node['version']}")
        while True:
            try:
                loss_sum, stat, ntok = run_step(mb, n_tgt)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)                       # a partial backward may have left gradients
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                new = [h for b in mb for h in split_batch(b)]
                if len(new) == len(mb):
                    raise
                log(f"{arm} step {s + 1}: out of memory with {len(mb)} micro-batches; retrying with {len(new)}")
                mb = new
            except Exception as e:
                if fwd is net or s != first:
                    raise
                log(f"torch.compile failed ({type(e).__name__}: {str(e)[:200]}); continuing without it")
                opt.zero_grad(set_to_none=True)
                fwd = net
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step = s + 1
        tot["target_bytes"] += tbytes
        tot["lost_bytes"] += lost
        tot["tokens"] += ntok
        bpb = stat / tbytes / (LN2 if arm == "A" else 1.0)
        if step % 10 == 0 or step == steps:
            el = time.time() - t0
            log(f"{arm} step {step}/{steps} lr {lr:.2e} loss {loss_sum:.4f} bpb {bpb:.4f} {el / 3600:.2f} h "
                f"(${el / 3600 * usd_h:.2f} at Modal A100 prices)"
                + (f" memory gate {float(net.mem.last_gate):.3f}" if arm in MEM_ARMS else "")
                + (f" recall hits {float(net.recall.last_hit):.3f}" if arm in "KP" else "")
                + (f" slot use {float(net.slots.last_use):.3f}" if arm == "P" else ""))
        if step % 50 == 0 or step == steps:
            hist.append({"step": step, "hours": round((time.time() - t0) / 3600, 4), "lr": lr, "bpb": round(bpb, 4)})
        # budget guard: project the whole run from this attempt's speed after 5 + 20 steps
        if guard_t is None and step >= first + 5:
            guard_t, guard_s = time.time(), step
        if guard_t is not None and step == guard_s + 20:
            per_s = (time.time() - guard_t) / 20
            proj_h = (time.time() - t0) / 3600 + per_s * (steps - step) / 3600
            proj = {"arm": arm, "sec_per_step": per_s, "projected_hours": proj_h, "projected_usd": proj_h * usd_h,
                    "cap_usd": a.cap_usd, "steps": steps}
            if arm == "A":
                proj["tokens_per_s"] = CHUNKS_PER_STEP * BLOCK / per_s
            else:
                proj["bytes_per_s"] = tbytes / per_s
            (work / f"projection_{name}.json").write_text(json.dumps(proj, indent=1))
            log("projection:", proj)
            if a.cap_usd and proj["projected_usd"] > a.cap_usd and not a.no_guard:
                save()
                log(f"STOP: arm {arm} would cost ${proj['projected_usd']:.2f} > cap ${a.cap_usd:.2f}; checkpoint saved")
                sys.exit(4)
        if a.cap_usd and (time.time() - t0) / 3600 * usd_h > a.cap_usd * 1.05 and not a.no_guard:
            save()
            log(f"STOP: arm {arm} spent past its cap ${a.cap_usd:.2f}; checkpoint saved")
            sys.exit(3)
        if deadline and time.time() > deadline and step < steps:
            save()
            log(f"PAUSE: arm {arm} reached this session's deadline at step {step}/{steps}; checkpoint saved")
            sys.exit(5)
        if time.time() - last_ck > 30 * 60:
            save()
            last_ck = time.time()
        if a.stop_after and step - first >= a.stop_after and step < steps:
            save()
            log(f"arm {arm}: stopped after {a.stop_after} steps this attempt (not finished); checkpoint saved")
            return
    save(done=True)
    log(f"arm {arm} finished: {step} steps, {tot['target_bytes']:,} target bytes, {(time.time() - t0) / 3600:.2f} h, "
        f"{tot['lost_bytes']:,} bytes left out by the window cap")


# ---------------------------------------------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------------------------------------------

def load_arm(work: Path, arm: str, dev):
    if arm == "R":
        p = work / "gpt2_openai.safetensors"
        if not p.exists():
            _fetch(GPT2_WEIGHTS, p.with_suffix(".tmp"))
            os.replace(p.with_suffix(".tmp"), p)
        return load_openai_gpt2(p).to(dev).eval(), {}
    net = make_arm(arm).to(dev)
    st = torch.load(work / f"ckpt_{arm}{TAG}.pt", map_location="cpu", weights_only=False)
    load_model_state(net, st["model"])
    return net.eval(), st


def _amp(dev):
    return torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda")


@torch.no_grad()
def stream_bpb(net, work: Path, name: str, arm: str, dev, bs: int) -> dict:
    """Bits per byte over the same windows for every arm: chunk k of NAME scored as A's tokens or C's bytes, the
    targets being every token (byte) after the first token. Windows start cold; Grove-CM (inside C) keeps its frozen
    stream over the whole text, as in the 8M run. Arm B is scored on exactly C's windows, without counters."""
    if arm == "D":
        b = np.load(work / f"{name}_chunks.npy")
        s, e = int(b[0, 2]), int(b[-1, 2])
        p = np.memmap(work / f"{name}.u16", dtype=np.uint16, mode="r").reshape(-1, 8)[s:e].astype(np.float64)
        bits = np.unpackbits(np.memmap(work / f"{name}.txt", dtype=np.uint8, mode="r")[s:e]).reshape(-1, 8)
        tot = float(-np.log2(np.where(bits == 1, p, 4096 - p) / 4096).sum())
        return {"bpb": tot / (e - s), "bytes": e - s}
    data = Corpus(work, name, "A" if arm in "AR" else arm, name if arm == "C" else None)
    tot, tot_nn, n = 0.0, 0.0, 0
    for i in range(0, data.K, bs):
        ks = list(range(i, min(data.K, i + bs)))
        with _amp(dev):
            if arm in "AR":
                t, m = (z.to(dev) for z in data.tokens(ks))
                lg = net(t[:, :-1]).float()
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t[:, 1:].reshape(-1), reduction="none")
                tot += ce[m.reshape(-1)].sum().item() / LN2
            else:
                x, cm, m = to_dev(data.bytes_(ks, cap=None), dev)
                mixed, nn_bits, _, _ = c_terms(net, x, cm, m)
                tot += mixed.sum().item()
                tot_nn += nn_bits.sum().item()
        n += data.target_bytes(ks)
    out = {"bpb": tot / n, "bytes": n}
    if arm == "C":
        out["nn_only_bpb"] = tot_nn / n
    return out


def _pad(rows, fill=0):
    L = max(len(r) for r in rows)
    out = np.full((len(rows), L) + np.asarray(rows[0]).shape[1:], fill, dtype=np.int64)
    for j, r in enumerate(rows):
        out[j, : len(r)] = r
    return torch.from_numpy(out)


@torch.no_grad()
def seq_scores(net, arm, dev, seqs, bs=32):
    """Completion scoring. seqs: list of (ids or bytes, first target index, cm rows or None). Returns per sequence
    (bits over the targets, number of target units, and per-target predicted argmax == target)."""
    res = []
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        rows = [np.asarray(seqs[j][0], dtype=np.int64) for j in idx]
        x = _pad(rows).to(dev)
        m = torch.zeros(len(idx), x.shape[1] - 1, dtype=torch.bool)
        for r, j in enumerate(idx):
            m[r, seqs[j][1] - 1: len(rows[r]) - 1] = True
        m = m.to(dev)
        with _amp(dev):
            if arm in "AR":
                lg = net(x[:, :-1]).float()
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none") / LN2
                hit = (lg.argmax(-1).reshape(-1) == x[:, 1:].reshape(-1))
                bits, hit = ce.view(len(idx), -1), hit.view(len(idx), -1)
            elif arm in GD_ARMS + "S":
                lg = net(x[:, :-1]).float()
                y = x[:, 1:]
                bits = (F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1), reduction="none") / LN2).view(len(idx), -1)
                hit = lg.argmax(-1) == y                                  # LAMBADA: greedy bytes from the network
            else:
                cm = _pad([seqs[j][2] for j in idx], 2048).to(dev)
                feats = M.counter_features(x, cm)
                lg = net(x[:, :-1], feats).float()
                y = x[:, 1:]
                z, _ = net.bit_terms(lg.reshape(-1, 256), y.reshape(-1), cm[:, 1:].reshape(-1, 8))
                bits = (F.binary_cross_entropy_with_logits(z, M.byte_bits(y.reshape(-1)).float(), reduction="none")
                        .sum(-1) / LN2).view(len(idx), -1)
                hit = None
                if seqs[idx[0]][3] is not None:                       # LAMBADA: Grove-CM's full distributions
                    hit = torch.zeros_like(m)
                    for r, j in enumerate(idx):
                        pos = torch.nonzero(m[r]).squeeze(-1)
                        dist = torch.from_numpy(seqs[j][3]).to(dev)
                        mixed = net.mixed_byte_dist(lg[r, pos], dist)
                        hit[r, pos] = mixed.argmax(-1) == y[r, pos]
        for r, j in enumerate(idx):
            sel = m[r]
            res.append((j, bits[r][sel].sum().item(), int(sel.sum()),
                        bool(hit[r][sel].all().item()) if hit is not None else None))
    res.sort()
    return [(b, n, h) for _, b, n, h in res]


def cm_bits(p: np.ndarray, data: bytes) -> float:
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).reshape(-1, 8)
    pp = p.astype(np.float64)
    return float(-np.log2(np.where(bits == 1, pp, 4096 - pp) / 4096).sum())


def fit_window(tok: Tok, ctx: str, tgt: str, block: int = BLOCK):
    """A's tokens for context + target, left-truncated to the model's window (block + 1 tokens), and how many
    leading bytes that dropped, so arm C drops exactly the same text: both arms keep the same context."""
    ci, ti = tok.encode(ctx), tok.encode(tgt)
    ids = ci + ti
    drop = min(max(0, len(ids) - (block + 1)), len(ci) - 1)
    if len(ids) - drop > block + 1:
        raise ValueError(f"target of {len(ti)} tokens does not fit the {block}-token window")
    return ids[drop:], len(ci) - drop, int(tok.lens[np.asarray(ids[:drop], dtype=np.int64)].sum())


def eval_hellaswag(net, arm, work: Path, dev, tok: Tok) -> dict:
    items = list(hellaswag_items(work))
    cmp = np.load(work / "hellaswag_cm.npy") if arm in "CD" else None
    seqs, meta, off = [], [], 0
    for c, ends, label, ctx, ends_txt in items:
        cpp = None
        if cmp is not None:
            cpp = cmp[off: off + len(c)]
            off += len(c)
        for e, et in zip(ends, ends_txt):
            ids, first, cut = fit_window(tok, ctx, et)
            if arm in "AR":
                seqs.append((ids, first, None, None))
            elif arm in GD_ARMS + "S":
                seqs.append((list((c + e)[cut:]), len(c) - cut, None, None))
            elif arm == "C":
                seqs.append((list((c + e)[cut:]), len(c) - cut, np.concatenate([cpp, cmp[off: off + len(e)]])[cut:],
                             None))
            else:
                seqs.append((cm_bits(cmp[off: off + len(e)], e), len(e)))
            if cmp is not None:
                off += len(e)
            meta.append(len(e))
    sc = [(s[0], s[1], None) for s in seqs] if arm == "D" else seq_scores(net, arm, dev, seqs)
    acc = acc_b = acc_t = 0
    for i, (_, _, label, _, _) in enumerate(items):
        rows = sc[4 * i: 4 * i + 4]
        nb = meta[4 * i: 4 * i + 4]
        acc += int(np.argmin([r[0] for r in rows]) == label)
        acc_b += int(np.argmin([r[0] / b for r, b in zip(rows, nb)]) == label)
        acc_t += int(np.argmin([r[0] / r[1] for r in rows]) == label)
    n = len(items)
    out = {"n": n, "acc": acc / n, "acc_norm_bytes": acc_b / n}
    if arm in "AR":
        out["acc_norm_tokens"] = acc_t / n                            # llm.c's acc_norm (per-token average)
    return out


def eval_lambada(net, arm, work: Path, dev, tok: Tok) -> dict:
    items = list(lambada_items(work))
    if arm in "CD":
        z = np.load(work / "lambada_cm.npz")
        P, Dd = z["p"], z["dist"]
    seqs, poff, doff, nbytes = [], 0, 0, 0
    for ctx, tgt in items:
        cb, tb = ctx.encode(), tgt.encode()
        nbytes += len(tb)
        ids, first, cut = fit_window(tok, ctx, tgt)
        if arm in "AR":
            seqs.append((ids, first, None, None))
        elif arm in GD_ARMS + "S":
            seqs.append((list((cb + tb)[cut:]), len(cb) - cut, None, None))
        else:
            p = P[poff: poff + len(cb) + len(tb)]
            d = Dd[doff: doff + len(tb)]
            if arm == "C":
                seqs.append((list((cb + tb)[cut:]), len(cb) - cut, p[cut:], d))
            else:
                seqs.append((cm_bits(p[len(cb):], tb), len(tb),
                             bool(all(int(np.argmax(d[i])) == tb[i] for i in range(len(tb))))))
            poff += len(cb) + len(tb)
            doff += len(tb)
    sc = seqs if arm == "D" else seq_scores(net, arm, dev, seqs)
    return {"n": len(items), "acc": float(np.mean([s[2] for s in sc])),
            "target_bpb": sum(s[0] for s in sc) / nbytes, "target_bytes": nbytes}


@torch.no_grad()
def calibration(net, work: Path, arm: str, dev, bs: int, n_fit: int = 64, n_eval: int = 512, bins: int = 15) -> dict:
    """Calibration of next-unit predictions on the validation windows (tokens for A and R, bytes for the byte arms):
    expected calibration error (ECE, 15 equal-width confidence bins on the top prediction) and bits per unit, before
    and after temperature scaling. The temperature is fitted (grid 0.5-2.0) on the first n_fit windows and judged on
    the next n_eval, so the fit never sees the text it is scored on. Headline scores are unchanged (temperature 1)."""
    if arm in "CD":
        return {"skipped": "C and D mix with Grove-CM's bitwise predictions; calibration covers single-distribution arms"}
    data = Corpus(work, "val", "A" if arm in "AR" else arm, None)
    fit = range(0, min(n_fit, data.K))
    evl = range(fit.stop, min(fit.stop + n_eval, data.K))
    temps = [round(0.5 + 0.05 * i, 2) for i in range(31)]                # 0.5 .. 2.0
    bs = max(1, bs // 2) if arm in "AR" else bs

    def batches(rng):
        for i in range(rng.start, rng.stop, bs):
            ks = list(range(i, min(rng.stop, i + bs)))
            with _amp(dev):
                if arm in "AR":
                    t, m = (z.to(dev) for z in data.tokens(ks))
                    lg, y = net(t[:, :-1]), t[:, 1:]
                else:
                    x, _, m = to_dev(data.bytes_(ks, cap=None), dev)
                    lg, y = net(x[:, :-1]), x[:, 1:]
            sel = m.reshape(-1)
            yield lg.reshape(-1, lg.shape[-1])[sel].float(), y.reshape(-1)[sel]

    nll = {T: 0.0 for T in temps}
    for lg, y in batches(fit):
        for T in temps:
            nll[T] += F.cross_entropy(lg / T, y, reduction="sum").item()
    best = min(temps, key=lambda T: nll[T])
    acc = {T: {"n": 0, "bits": 0.0, "cnt": torch.zeros(bins), "conf": torch.zeros(bins), "hit": torch.zeros(bins)}
           for T in (1.0, best)}
    for lg, y in batches(evl):
        for T, a in acc.items():
            lp = F.log_softmax(lg / T, -1)
            a["bits"] += -lp.gather(1, y[:, None]).sum().item() / LN2
            a["n"] += len(y)
            conf, pred = lp.exp().max(-1)
            b = (conf * bins).long().clamp(max=bins - 1).cpu()
            a["cnt"] += torch.bincount(b, minlength=bins).float()
            a["conf"] += torch.bincount(b, weights=conf.cpu(), minlength=bins)
            a["hit"] += torch.bincount(b, weights=(pred == y).float().cpu(), minlength=bins)
    out = {"unit": "token" if arm in "AR" else "byte", "temperature": best, "fit_windows": len(fit),
           "eval_windows": len(evl)}
    for name, T in (("before", 1.0), ("after", best)):
        a = acc[T]
        ece = float(((a["conf"] - a["hit"]).abs()).sum() / max(1.0, a["cnt"].sum()))
        out[name] = {"bits_per_unit": a["bits"] / max(1, a["n"]), "ece": ece, "units": a["n"],
                     "top1_accuracy": float(a["hit"].sum() / max(1.0, a["cnt"].sum()))}
    return out


@torch.no_grad()
def flops_per_byte(net, arm: str, dev, bytes_per_token: float) -> dict:
    """Forward FLOPs per text byte, counted by torch's FlopCounterMode on one 1,024-token-sized window (fp32, the
    plain delta-rule recurrence, so every matrix product is visible to the counter). Training FLOPs ~ 3x forward."""
    from torch.utils.flop_counter import FlopCounterMode
    if arm in "CD":
        return {"skipped": "not counted for C and D"}
    saved, M.FLA["fn"] = M.FLA["fn"], None
    try:
        if arm in "AR":
            T = min(BLOCK, net.config.block_size)
            x = torch.randint(0, min(50257, net.config.vocab_size), (1, T), device=dev)
            n_bytes = T * bytes_per_token
        else:
            L = int(BLOCK * bytes_per_token)
            rng = np.random.default_rng(0)
            words = rng.integers(1, 11, L)
            xs = np.concatenate([np.r_[rng.integers(97, 123, w), 32] for w in words])[:L]
            x = torch.from_numpy(xs).long()[None].to(dev)
            n_bytes = L
        with FlopCounterMode(display=False) as fc:
            net(x)
        fwd = fc.get_total_flops() / n_bytes
    finally:
        M.FLA["fn"] = saved
    return {"forward_flops_per_byte": fwd, "train_flops_per_byte": 3 * fwd}


def cmd_evaluate(a):
    work, arm = Path(a.work), a.arm
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fla_from_env()
    tok = Tok()
    res = {"arm": arm}
    net, st = (None, {}) if arm == "D" else load_arm(work, arm, dev)
    if arm in GD_ARMS:
        net = apply_fast(net, FAST - {"compile"})                    # (evaluation shapes vary too much to compile)
    if net is not None:
        res["dense_params"] = net.dense_params()
        res["non_embedding_params"] = non_embedding(net)
        res["size"] = SIZE if arm != "R" else "124m"
        if st:
            res["train"] = {"steps": st["step"], "hours": st["elapsed"] / 3600, "totals": st["totals"],
                            "done": st.get("done", False), "hist": st["hist"]}
    bs = 4 if SMOKE else (16 if arm in "AR" else 8)
    meta = json.loads((work / "meta.json").read_text())
    for name in ("val", "wikitext"):
        t0 = time.time()
        res[name] = stream_bpb(net, work, name, arm, dev, bs)
        res[name]["seconds"] = time.time() - t0
        log(arm, name, res[name])
    w = meta["wikitext"]
    res["wikitext"]["word_ppl"] = 2 ** (res["wikitext"]["bpb"] * res["wikitext"]["bytes"] / w["words"])
    res["hellaswag"] = eval_hellaswag(net, arm, work, dev, tok)
    log(arm, "hellaswag", res["hellaswag"])
    res["lambada"] = eval_lambada(net, arm, work, dev, tok)
    log(arm, "lambada", res["lambada"])
    if net is not None:
        res["calibration"] = calibration(net, work, arm, dev, bs)
        log(arm, "calibration", {k: v for k, v in res["calibration"].items() if k in ("temperature", "before", "after")})
        fl = flops_per_byte(net, arm, dev, meta["val"]["bytes_per_token"])
        tb = (res.get("train", {}).get("totals", {}) or {}).get("target_bytes")
        if "forward_flops_per_byte" in fl and tb:
            fl["train_flops_total"] = fl["train_flops_per_byte"] * tb
        res["compute"] = fl
        log(arm, "compute", fl)
    if arm in MEM_ARMS:                               # the memory keeps filing while it reads the validation text
        res["memory_state_numbers"] = net.mem.state_numbers()
        saved = copy.deepcopy(net.mem.state_dict())                  # (includes the branches' extra state)
        net.mem.online = True
        res["val_online_memory"] = stream_bpb(net, work, "val", arm, dev, bs)
        net.mem.online = False
        net.mem.load_state_dict(saved)
        log(arm, "val with the memory writing as it reads", res["val_online_memory"])
    (work / f"eval_{arm}{TAG if arm != 'R' else ''}.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------------------------------

REFERENCES = {
    "owt_val_loss_openai_gpt2": (3.12, "nanoGPT README 'baselines': OpenAI gpt2 (124M) evaluated on OWT, val loss "
                                       "3.12 nats/token (train 3.11) - https://github.com/karpathy/nanoGPT"),
    "owt_val_loss_nanogpt_repro": (2.85, "nanoGPT README: train.py 'go[es] down to loss of ~2.85' after ~300B "
                                         "tokens on 8xA100 - https://github.com/karpathy/nanoGPT"),
    "hellaswag_openai_gpt2_completion": ({"acc": 0.2859, "acc_norm_tokens": 0.2955},
                                         "llm.c dev/data/hellaswag.py docstring, gpt2 (124M), completion style - "
                                         "https://github.com/karpathy/llm.c/blob/master/dev/data/hellaswag.py"),
    "hellaswag_openai_gpt2_harness": ({"acc": 0.2892, "acc_norm": 0.3114},
                                      "same docstring: Eleuther harness, multiple-choice style (not comparable to "
                                      "the completion-style numbers here)"),
    "hellaswag_llmc_repro_10B_fineweb": (0.299, "llm.c discussion #481: 29.9 after 10B FineWeb tokens; 'GPT-2 "
                                                 "(124M) at 29.4' - https://github.com/karpathy/llm.c/discussions/481"),
    "lambada_wikitext": (None, "neither nanoGPT nor llm.c publishes GPT-2 124M LAMBADA or WikiText-103 numbers; the "
                               "R row (OpenAI's weights through this exact code) is the reference for those"),
}

ARMS = {"A": "A GPT-2 small (nanoGPT recipe)", "B": "B Grove-Delta (no counters)", "C": "C Grove-Delta + Grove-CM",
        "M": "M Grove-Delta + anchor map", "G": "G Grove-Delta + 3D grid memory", "S": "S SpaceByte (NeurIPS 2024)", "K": "K Grove-Delta + recall layer",
        "P": "P Grove-Delta + recall layer + slot memory",
        "D": "D Grove-CM alone",
        "R": "R OpenAI GPT-2 small weights (reference, not trained here)"}


SIZE_ORDER = ["16m", "30m", "51m", "124m"]


def _key(name: str):
    """eval file stem -> (arm, size): 'A' -> ('A', '124m'), 'B_16m' -> ('B', '16m')."""
    arm, _, size = name.partition("_")
    return arm, size or "124m"


def cmd_summary(a):
    work = Path(a.work)
    ev = {p.stem.removeprefix("eval_"): json.loads(p.read_text()) for p in sorted(work.glob("eval_*.json"))}
    meta = json.loads((work / "meta.json").read_text())
    out = {"eval": ev, "meta": meta, "references": REFERENCES}
    for p in [work / "prep_cm.json", work / "kernel_check.json", *sorted(work.glob("projection_*.json"))]:
        if p.exists():
            out[p.stem] = json.loads(p.read_text())

    def tb(e, k="target_bytes"):
        return e.get("train", {}).get("totals", {}).get(k)

    sizes = sorted({_key(k)[1] for k in ev}, key=lambda s: SIZE_ORDER.index(s) if s in SIZE_ORDER else 99)
    for size in sizes:
        tag = "" if size == "124m" else f"_{size}"
        for g in BYTE_ARMS:
            A, G = ev.get("A" + tag), ev.get(g + tag)
            if A and G:
                out.setdefault("comparison", {})[f"{g}_vs_A{tag}"] = {
                    "val_bpb_pct": 100 * (G["val"]["bpb"] - A["val"]["bpb"]) / A["val"]["bpb"],
                    "wikitext_bpb_pct": 100 * (G["wikitext"]["bpb"] - A["wikitext"]["bpb"]) / A["wikitext"]["bpb"],
                    "trained_target_bytes": {"A": tb(A), g: tb(G), f"{g}_lost_to_window_cap": tb(G, "lost_bytes")},
                }
    bpt = meta["val"]["bytes_per_token"]
    out["owt_val_reference_bpb"] = {k: REFERENCES[k][0] / LN2 / bpt for k in
                                    ("owt_val_loss_openai_gpt2", "owt_val_loss_nanogpt_repro")}
    (work / "results.json").write_text(json.dumps(out, indent=1))
    f = lambda v, d=4: "-" if v is None else f"{v:.{d}f}"          # noqa: E731
    lines = ["# GPT-2 small vs Grove-Delta, same data (OpenWebText)", "",
             f"Training text per arm: {meta['train']['tokens']:,} GPT-2 tokens = {meta['train']['target_bytes']:,} "
             f"target bytes ({meta['train']['bytes_per_token']:.3f} bytes/token).", "",
             "| Arm | Size | Dense params | Non-emb. params | OWT val bpb | WikiText-103 bpb (word ppl) | HellaSwag acc / "
             "acc_norm(bytes) [acc_norm(tokens)] | LAMBADA acc / target bpb |", "|---|---|---|---|---|---|---|---|"]
    order = sorted(ev, key=lambda k: (SIZE_ORDER.index(_key(k)[1]) if _key(k)[1] in SIZE_ORDER else 99,
                                      "ASBMGKPCDR".index(_key(k)[0])))
    for k in order:
        e, (arm, size) = ev[k], _key(k)
        hs = e["hellaswag"]
        ne = e.get("non_embedding_params")
        lines.append(f"| {ARMS[arm]} | {size if arm != 'D' else '-'} | {e.get('dense_params', 0) / 1e6:.1f}M | "
                     f"{f(ne / 1e6 if ne else None, 1)}{'M' if ne else ''} | {f(e['val']['bpb'])}"
                     + (f" (net only {f(e['val']['nn_only_bpb'])})" if "nn_only_bpb" in e["val"] else "")
                     + f" | {f(e['wikitext']['bpb'])} ({f(e['wikitext']['word_ppl'], 1)}) | {f(hs['acc'])} / "
                     f"{f(hs['acc_norm_bytes'])}" + (f" [{f(hs['acc_norm_tokens'])}]" if "acc_norm_tokens" in hs else "")
                     + f" | {f(e['lambada']['acc'])} / {f(e['lambada']['target_bpb'])} |"
                     + (f" (val with the memory writing as it reads: {f(e['val_online_memory']['bpb'])})"
                        if "val_online_memory" in e else ""))
    if len(sizes) > 1 or any(k != "R" and _key(k)[1] != "124m" for k in ev):
        gs = [g for g in "SBMGKP" if any(_key(k)[0] == g for k in ev)]
        lines += ["", "## Scaling (same text for every size)", "",
                  "| Size | A val bpb | " + " | ".join(f"{g} val bpb | {g} vs A" for g in gs) + " | train hours ("
                  + ", ".join(["A"] + gs) + ") |", "|---|---|" + "---|---|" * len(gs) + "---|"]
        for size in sizes:
            tag = "" if size == "124m" else f"_{size}"
            A = ev.get("A" + tag)
            pct = lambda G: f"{100 * (G['val']['bpb'] - A['val']['bpb']) / A['val']['bpb']:+.1f}%" if A and G else "-"   # noqa: E731
            hrs = lambda e: f(e.get("train", {}).get("hours"), 2) if e else "-"   # noqa: E731
            bpb = lambda e: f(e["val"]["bpb"]) if e else "-"   # noqa: E731
            cells = " | ".join(f"{bpb(ev.get(g + tag))} | {pct(ev.get(g + tag))}" for g in gs)
            lines.append(f"| {size} | {bpb(A)} | {cells} | " + " / ".join(hrs(ev.get(x + tag)) for x in ["A"] + gs) + " |")
        lines += ["", "Negative = lower (better) than A. Train hours are on whatever GPU ran that size (T4 on Kaggle)."]
    calib = [(k, ev[k]["calibration"]) for k in order if "before" in ev[k].get("calibration", {})]
    if calib:
        lines += ["", "## Calibration (validation windows not used to fit the temperature)", "",
                  "| Arm | Size | Unit | Temperature | ECE before -> after | bits/unit before -> after |",
                  "|---|---|---|---|---|---|"]
        for k, c in calib:
            arm, size = _key(k)
            lines.append(f"| {ARMS[arm]} | {size} | {c['unit']} | {c['temperature']:.2f} | {c['before']['ece']:.4f}"
                         f" -> {c['after']['ece']:.4f} | {c['before']['bits_per_unit']:.4f} -> "
                         f"{c['after']['bits_per_unit']:.4f} |")
    comp = [(k, ev[k]["compute"]) for k in order if "forward_flops_per_byte" in ev[k].get("compute", {})]
    if comp:
        lines += ["", "## Compute (FLOPs counted per text byte; training ~ 3x forward)", "",
                  "| Arm | Size | Forward MFLOPs/byte | Training PFLOPs (whole run) | Train hours |", "|---|---|---|---|---|"]
        for k, c in comp:
            arm, size = _key(k)
            tot = c.get("train_flops_total")
            hrs = ev[k].get("train", {}).get("hours")
            lines.append(f"| {ARMS[arm]} | {size} | {c['forward_flops_per_byte'] / 1e6:.1f} | "
                         f"{'-' if tot is None else f'{tot / 1e15:.1f}'} | {f(hrs, 2)} |")
    lines += ["", "Published reference points (converted with this val set's bytes per token where needed):", ""]
    lines.append(f"- OpenAI GPT-2 small on OWT val: 3.12 nats/token = {out['owt_val_reference_bpb']['owt_val_loss_openai_gpt2']:.4f}"
                 f" bpb; nanoGPT's 300B-token reproduction ~2.85 = {out['owt_val_reference_bpb']['owt_val_loss_nanogpt_repro']:.4f} bpb (nanoGPT README).")
    lines.append("- HellaSwag, OpenAI GPT-2 small, completion style: acc 0.2859, acc_norm 0.2955 (llm.c hellaswag.py); "
                 "llm.c's 10B-token reproduction 29.9 vs GPT-2's 29.4 (llm.c discussion #481).")
    lines.append("- LAMBADA and WikiText-103: not published by nanoGPT or llm.c; see row R.")
    if "comparison" in out:
        lines += ["", "```", json.dumps(out["comparison"], indent=1), "```"]
    (work / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------------------------------------------------------
# kernel check and bench (GPU)
# ---------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def cmd_breakdown(a):
    """Where each arm's bits go, token by token on the same validation windows. A's bits per GPT-2 token; a byte arm's
    bits summed over that token's bytes (tokens partition the bytes, so the comparison is exact). Each target token is
    put in one recall class, from the window's own earlier text (gpt2/recall.py's match model, no learned part):
      copy   the longest earlier repeat of the bytes just before the token (8+ bytes) is followed by the token's
             first byte: a model that can copy from its context can get it almost free
      seen   the same token occurs earlier in the window, but the context does not repeat
      new    first occurrence in the window
    and one position class: word start (first byte is a space, or the token follows a newline/separator) or inside.
    Writes breakdown{TAG}.json and .md: share of tokens, bits per token for each arm, and each class's share of the
    gap between each byte arm and A."""
    from .recall import NONE, match_predictions
    work = Path(a.work)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fla_from_env()
    tok = Tok()
    b = np.load(work / "val_chunks.npy")
    K = min(len(b) - 1, a.chunks)
    toks = np.memmap(work / "val.tok", dtype=np.uint16, mode="r")
    txt = np.memmap(work / "val.txt", dtype=np.uint8, mode="r")
    orders = (8, 12, 16, 32)
    cls_recall, cls_pos = [], []
    for k in range(K):                                                # classes (arm independent)
        s, t0, e = int(b[k, 1]), int(b[k, 2]), int(b[k + 1, 2])
        ids = np.asarray(toks[b[k, 0]: b[k + 1, 0] + 1], dtype=np.int64)
        x = torch.from_numpy(np.asarray(txt[s:e], dtype=np.int64))[None]
        pred = match_predictions(x, orders)[0].numpy()               # [L, len(orders)]
        ln = tok.lens[ids[1:]]
        starts = t0 - s + np.cumsum(ln) - ln                           # window position of each target's first byte
        assert starts[-1] + ln[-1] == e - s, "token lengths do not add up to the window"
        xb = x[0].numpy()
        for i, (q, tid) in enumerate(zip(starts, ids[1:])):
            p = pred[q - 1]
            hit = [o for o, v in zip(orders, p) if v != NONE]
            longest = p[orders.index(max(hit))] if hit else NONE
            if longest == xb[q]:
                cls_recall.append("copy")
            elif tid in ids[: i + 1]:
                cls_recall.append("seen")
            else:
                cls_recall.append("new")
            cls_pos.append("word start" if xb[q] == 32 or xb[q - 1] in (10, SEP_BYTE) else "inside")
    cls_recall, cls_pos = np.array(cls_recall), np.array(cls_pos)
    bits = {}
    for arm in a.arms:
        net, _ = load_arm(work, arm, dev)
        if arm in GD_ARMS:
            net = apply_fast(net, FAST - {"compile"})
        data = Corpus(work, "val", "A" if arm in "AR" else arm, None)
        out = []
        for i in range(0, K, a.bs):
            ks = list(range(i, min(K, i + a.bs)))
            with _amp(dev):
                if arm in "AR":
                    t, m = (z.to(dev) for z in data.tokens(ks))
                    lg = net(t[:, :-1]).float()
                    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t[:, 1:].reshape(-1), reduction="none")
                    ce = (ce / LN2).view(t.shape[0], -1).cpu().numpy()
                    for j in range(len(ks)):
                        out.append(ce[j, m[j].cpu().numpy()])
                else:
                    x, _, _ = data.bytes_(ks, cap=None)
                    x = x.to(dev)
                    lg = net(x[:, :-1]).float()
                    ce = F.cross_entropy(lg.reshape(-1, 256), x[:, 1:].reshape(-1), reduction="none")
                    ce = (ce / LN2).view(x.shape[0], -1).cpu().numpy()
                    for j, k in enumerate(ks):
                        s, t0, e = int(b[k, 1]), int(b[k, 2]), int(b[k + 1, 2])
                        per_byte = ce[j, t0 - s - 1: e - s - 1]
                        ln = tok.lens[np.asarray(toks[b[k, 0] + 1: b[k + 1, 0] + 1], dtype=np.int64)]
                        out.append(np.add.reduceat(per_byte, np.cumsum(ln) - ln))
        bits[arm] = np.concatenate(out)
        assert len(bits[arm]) == len(cls_recall), (arm, len(bits[arm]), len(cls_recall))
        log(f"breakdown {arm}: {bits[arm].mean():.4f} bits/token over {len(cls_recall):,} tokens")
        del net
    res = {"chunks": K, "tokens": int(len(cls_recall)), "orders": list(orders), "classes": {}}
    n = len(cls_recall)
    for kind, cls in (("recall", cls_recall), ("position", cls_pos)):
        for c in sorted(set(cls.tolist())):
            sel = cls == c
            row = {"share_of_tokens": float(sel.mean()),
                   "bits_per_token": {arm: float(v[sel].mean()) for arm, v in bits.items()}}
            if "A" in bits:
                for arm, v in bits.items():
                    if arm != "A":
                        gap = float((v - bits["A"]).sum())
                        row[f"{arm}_minus_A_share_of_gap"] = float((v[sel] - bits["A"][sel]).sum() / gap) if gap else None
            res["classes"][f"{kind}: {c}"] = row
    res["bits_per_token"] = {arm: float(v.mean()) for arm, v in bits.items()}
    (work / f"breakdown{TAG}.json").write_text(json.dumps(res, indent=1))
    arms = list(bits)
    others = [x for x in arms if x != "A"] if "A" in bits else []
    lines = [f"# Where the bits go ({SIZE}, {K} validation windows, {n:,} tokens)", "",
             "| Class | Share of tokens | " + " | ".join(f"{x} bits/token" for x in arms)
             + "".join(f" | {x} - A: share of gap" for x in others) + " |",
             "|---|---|" + "---|" * (len(arms) + len(others))]
    for c, row in res["classes"].items():
        lines.append(f"| {c} | {row['share_of_tokens']:.1%} | "
                     + " | ".join(f"{row['bits_per_token'][x]:.3f}" for x in arms)
                     + "".join(f" | {row[f'{x}_minus_A_share_of_gap']:.1%}" if row.get(f'{x}_minus_A_share_of_gap')
                               is not None else " | -" for x in others) + " |")
    lines.append("| all | 100% | " + " | ".join(f"{res['bits_per_token'][x]:.3f}" for x in arms)
                 + " | 100%" * len(others) + " |")
    (work / f"breakdown{TAG}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_kernel_check(a):
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    out = kernel_check(torch.device("cuda"))
    (work / "kernel_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def cmd_bench(a):
    """Full-size optimiser steps on synthetic word-like text (B, C) and random tokens (A), to measure throughput before
    paying for the run. Prints tokens/s, projected hours and dollars for --tokens."""
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    use_fla_from_env()
    rng = np.random.default_rng(0)
    res = {"fla": M.FLA["fn"] is not None}
    bpt = costs.BYTES_PER_TOKEN
    for arm in a.arms:
        net = make_arm(arm).to(dev)
        opt = adamw(net, LR, WEIGHT_DECAY, BETAS, "cuda")
        if arm in GD_ARMS:
            net = apply_fast(net)
        compiled = arm == "A" and not a.no_compile and os.environ.get("GPT2_COMPILE", "1") == "1"
        fwd = torch.compile(net) if compiled else net
        micro = A_MICRO if arm == "A" else C_MICRO
        L = int(BLOCK * bpt)
        if arm != "A" and BYTE_BUDGET:                                # T4: windows per pass from the byte budget
            micro = max(1, BYTE_BUDGET // L)
        full = math.ceil(CHUNKS_PER_STEP / micro) if (arm == "A" or not BYTE_BUDGET) else \
            math.ceil(CHUNKS_PER_STEP * L * 1.1 / BYTE_BUDGET)       # ~10% padding after sorting by length
        n_micro = full if not a.micro_steps else a.micro_steps
        times = []
        for it in range(a.steps):
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n_micro):
                with torch.autocast("cuda", dtype=amp_dtype()):
                    if arm == "A":
                        t = torch.from_numpy(rng.integers(0, 50257, (micro, BLOCK + 1))).to(dev)
                        try:
                            lg = fwd(t[:, :-1])
                        except torch.cuda.OutOfMemoryError:
                            raise
                        except Exception as e:                        # as in train: fall back to eager mode
                            if fwd is net:
                                raise
                            log(f"torch.compile failed ({type(e).__name__}: {str(e)[:200]}); timing without it")
                            fwd, compiled = net, False
                            lg = fwd(t[:, :-1])
                        loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), t[:, 1:].reshape(-1))
                    else:
                        Li, mi = L, micro
                        if BYTE_BUDGET:                               # real windows vary: so do shapes (recompiles)
                            Li = int(L * rng.uniform(0.7, 1.6))
                            Li = (Li + 511) // 512 * 512 if "bucket" in FAST else (Li + 63) // 64 * 64
                            mi = max(1, BYTE_BUDGET // Li)
                        words = rng.integers(1, 11, Li)
                        xs = np.concatenate([np.r_[rng.integers(97, 123, w), 32] for w in words])[: Li]
                        x = torch.from_numpy(np.tile(xs, (mi, 1))).long().to(dev)
                        cm = torch.randint(1, 4095, (mi, Li, 8), device=dev) if arm == "C" else None
                        m = torch.ones(mi, Li - 1, dtype=torch.bool, device=dev)
                        loss = c_terms(net, x, cm, m)[0].mean()
                (loss / n_micro).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            log(f"bench {arm} step {it}: {times[-1]:.2f} s ({n_micro} micro-batches of {micro})")
        per = float(np.median(times[2:] or times)) * full / n_micro
        steps = a.tokens / (CHUNKS_PER_STEP * BLOCK)
        res[arm] = {"sec_per_step": per, "tokens_per_s": CHUNKS_PER_STEP * BLOCK / per,
                    "projected_hours": per * steps / 3600,
                    "projected_usd": per * steps / 3600 * costs.train_usd_per_hour(),
                    "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "dense_params": net.dense_params(),
                    "total_mem_gb": torch.cuda.get_device_properties(0).total_memory / 1e9, "micro": micro,
                    "byte_budget": BYTE_BUDGET if arm != "A" else 0, "gpu": torch.cuda.get_device_name(0),
                    "compile": compiled, "dtype": str(amp_dtype()).split(".")[-1],
                    "fast": sorted(FAST) if arm in GD_ARMS else []}
        log(arm, res[arm])
        del net, opt, fwd
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    (Path(a.work) / (a.out or "bench.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def cmd_profile(a):
    """Where a Grove-Delta arm (B, M, G, K or P) spends its time, on full-size synthetic windows: forward time per
    top-level module, timed with CUDA events in module hooks (the memory's read and write timed directly), the rest
    of the forward pass (patch boundaries, gather, sort) as 'other', and whole forward and forward + backward times."""
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if cuda else "cpu")                     # CPU only for the local test
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    use_fla_from_env()
    arm = a.arm if a.arm in GD_ARMS else "B"
    net = apply_fast(make_arm(arm).to(dev))
    rng = np.random.default_rng(0)
    L = int(BLOCK * costs.BYTES_PER_TOKEN)
    micro = max(1, (BYTE_BUDGET or 65536) // L)
    words = rng.integers(1, 11, L)
    xs = np.concatenate([np.r_[rng.integers(97, 123, w), 32] for w in words])[: L]
    x = torch.from_numpy(np.tile(xs, (micro, 1))).long().to(dev)
    m = torch.ones(micro, L - 1, dtype=torch.bool, device=dev)
    amp = dict(device_type=dev.type, dtype=amp_dtype(), enabled=cuda)
    marks: dict = {}
    active = {"on": False}

    def mark():
        if cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def span(name, t0, t1):
        if active["on"]:
            marks.setdefault(name, []).append((t0, t1))

    names = {}
    for n, mod in net.named_children():
        if n in ("blocks", "dec", "dec_norm"):
            names.update({f"{n}.{i}": b for i, b in enumerate(mod)})
        elif n != "mem":
            names[n] = mod
    for n, mod in names.items():
        mod.register_forward_pre_hook(lambda _m, _i, n=n: setattr(_m, "_t0", mark()))
        mod.register_forward_hook(lambda _m, _i, _o, n=n: span(n, _m._t0, mark()))
    if arm in MEM_ARMS:
        for fn in ("read", "write"):
            orig = getattr(net.mem, fn)

            def timed(*args, _orig=orig, _fn=fn, **kw):
                t0 = mark()
                out = _orig(*args, **kw)
                span("mem." + _fn, t0, mark())
                return out
            setattr(net.mem, fn, timed)

    def fwd_bwd():
        with torch.autocast(**amp):
            loss = c_terms(net, x, None, m)[0].mean()
        loss.backward()
        net.zero_grad(set_to_none=True)

    for _ in range(2):
        fwd_bwd()
    sync()
    t0 = time.time()
    for _ in range(3):
        fwd_bwd()
    sync()
    step_s = (time.time() - t0) / 3
    active["on"] = True
    sync()
    t0 = time.time()
    with torch.autocast(**amp):
        loss = c_terms(net, x, None, m)[0].mean()
    sync()
    fwd_s = time.time() - t0
    active["on"] = False
    loss.backward()
    net.zero_grad(set_to_none=True)
    elapsed = (lambda s, e: s.elapsed_time(e)) if cuda else (lambda s, e: (e - s) * 1e3)
    rows = {k: sum(elapsed(s, e) for s, e in v) for k, v in marks.items()}
    core = sum(v for k, v in rows.items() if k.startswith("blocks."))
    memt = sum(v for k, v in rows.items() if k.startswith("mem."))
    byte = sum(v for k, v in rows.items() if not k.startswith(("blocks.", "mem.")))
    other = max(0.0, fwd_s * 1e3 - core - memt - byte)
    tot = core + memt + byte + other or 1.0
    out = {"arm": arm, "size": SIZE, "fast": sorted(FAST), "windows": micro, "window_bytes": L, "fwd_bwd_seconds": step_s,
           "forward_seconds": fwd_s, "forward_ms_by_module": {k: round(v, 3) for k, v in rows.items()},
           "forward_share": {"byte level (emb, n-grams, encoder, decoder, head)": byte / tot,
                             "delta-rule core (blocks)": core / tot, "memory (read + write)": memt / tot,
                             "other (patch boundaries, gather, sort)": other / tot}}
    Path(a.work).mkdir(parents=True, exist_ok=True)
    (Path(a.work) / (a.out or f"profile_{arm}{TAG}.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


@torch.no_grad()
def cmd_fastcheck(a):
    """GPU check that GPT2_FAST computes the same model: logits and loss of one Grove-Delta network (fixed seed) on
    synthetic windows, first with the original code, then with the fast paths (compile excluded)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fla_from_env()
    arm = a.arm if a.arm in GD_ARMS else "B"
    torch.manual_seed(0)
    net = make_arm(arm).to(dev).eval()
    rng = np.random.default_rng(1)
    L = 2048 if not SMOKE else 300
    words = rng.integers(1, 11, L)
    xs = np.concatenate([np.r_[rng.integers(97, 123, w), 32] for w in words])[:L]
    x = torch.from_numpy(np.stack([xs, np.roll(xs, 7)])).long().to(dev)
    m = torch.ones(2, L - 1, dtype=torch.bool, device=dev)
    amp = dict(device_type=dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda")
    with torch.autocast(**amp):
        base = net(x[:, :-1]).float()
        base_bits = c_terms(net, x, None, m)[0].mean().item()
    flags = FAST - {"compile"}
    apply_fast(net, flags)
    with torch.autocast(**amp):
        fast = net(x[:, :-1]).float()
        fast_bits = c_terms(net, x, None, m)[0].mean().item()
    out = {"arm": arm, "size": SIZE, "flags": sorted(flags), "max_abs_logit_diff": (base - fast).abs().max().item(),
           "logit_scale": base.abs().max().item(), "bits_base": base_bits, "bits_fast": fast_bits,
           "bits_rel_diff": abs(fast_bits - base_bits) / base_bits}
    out["ok"] = out["bits_rel_diff"] < 2e-3
    Path(a.work).mkdir(parents=True, exist_ok=True)
    (Path(a.work) / (a.out or f"fastcheck_{arm}{TAG}.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def cmd_memory_log(a):
    """The memory journal of arm M or G: every check, the branches scored, and the accepted versions."""
    j = MemoryJournal(Path(a.work), a.arm + TAG)
    print(f"current version: {j.meta['current']}")
    for v, info in sorted(j.meta["versions"].items(), key=lambda kv: int(kv[0])):
        print(f"  v{v}: step {info['step']}, parent {info['parent']}, {info['note']}, settings {info.get('settings')}"
              + ("" if info.get("on_disk", True) else " (no longer on disk)"))
    for nd in j.meta["nodes"]:
        sc = ", ".join(f"{k} {v:.4f}" for k, v in nd.get("branches", {}).items())
        print(f"  step {nd['step']}: {nd['chosen']} -> v{nd['version']}" + (f"   [{sc}]" if sc else "")
              + (f"   spawned {nd['spawned']}" if nd.get("spawned") else ""))


def cmd_memory_revert(a):
    """Put accepted memory version --to back into the checkpoint (the old checkpoint is kept as *.pre-revert.pt).
    Training resumes from it; an arm that had finished must be evaluated again."""
    work, name = Path(a.work), a.arm + TAG
    j = MemoryJournal(work, name)
    snap = j.manual_revert(a.to)
    ck = work / f"ckpt_{name}.pt"
    st = torch.load(ck, map_location="cpu", weights_only=False)
    shutil.copy(ck, work / f"ckpt_{name}.pre-revert.pt")
    for k, t in snap.items():
        st["model"]["mem." + k] = t
    st["model"]["mem._extra_state"] = {"branches": []}                # respawned from v{to} at the next check
    st.setdefault("memory_reverts", []).append({"to": a.to, "at_step": st.get("step")})
    torch.save(st, ck.with_suffix(".tmp"))
    os.replace(ck.with_suffix(".tmp"), ck)
    log(f"arm {name}: memory reverted to version {a.to} in {ck} (previous checkpoint: ckpt_{name}.pre-revert.pt)"
        + ("; this arm had finished, so run evaluate again" if st.get("done") else ""))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prep-data", "prep-cm", "kernel-check", "bench", "profile", "train", "evaluate", "summary",
                 "memory-log", "memory-revert", "fastcheck", "breakdown"):
        p = sub.add_parser(name)
        p.add_argument("--work", required=True)
        p.add_argument("--arm", default="A", choices=list("ABCDGKMPRS"))
        p.add_argument("--seed", type=int, default=0)
    s = sub.choices["prep-data"]
    s.add_argument("--tokens", type=float, default=2.5e9)
    s.add_argument("--warm-bytes", type=int, default=100_000_000)
    s.add_argument("--local-text")
    s.add_argument("--owt-parquet", type=int, default=0, metavar="N_VAL",
                   help="read OpenWebText's parquet files one by one (Kaggle) with N_VAL validation documents")
    c = sub.choices["prep-cm"]
    c.add_argument("--engine-src", default=str(HERE.parent / "engine" / "gcm_dump.cpp"))
    c.add_argument("--mem", type=int, default=1024)
    c.add_argument("--piece-bytes", type=int, default=512 << 20)
    c.add_argument("--shards", type=int, default=1)
    c.add_argument("--procs", type=int, default=0)
    t = sub.choices["train"]
    t.add_argument("--cap-usd", type=float, default=0.0)
    t.add_argument("--no-guard", action="store_true")
    t.add_argument("--no-compile", action="store_true")
    t.add_argument("--stop-after", type=int, default=0, help="end this attempt after N steps (tests resume)")
    sub.choices["memory-revert"].add_argument("--to", type=int, required=True, help="accepted version number")
    for nm in ("profile", "fastcheck"):
        sub.choices[nm].add_argument("--out", default="", help="file name under --work")
    bd = sub.choices["breakdown"]
    bd.add_argument("--arms", default="AB", help="arms whose checkpoints to score, e.g. ABK")
    bd.add_argument("--chunks", type=int, default=400, help="validation windows (about 1,024 tokens each)")
    bd.add_argument("--bs", type=int, default=8)
    b = sub.choices["bench"]
    b.add_argument("--arms", default="AB")
    b.add_argument("--steps", type=int, default=6)
    b.add_argument("--micro-steps", type=int, default=0, help="micro-batches per timed step (0 = a full step)")
    b.add_argument("--tokens", type=float, default=2.5e9)
    b.add_argument("--no-compile", action="store_true")
    b.add_argument("--out", default="", help="file name under --work (default bench.json)")
    a = ap.parse_args(argv)
    {"prep-data": cmd_prep_data, "prep-cm": cmd_prep_cm, "kernel-check": cmd_kernel_check, "bench": cmd_bench,
     "profile": cmd_profile, "memory-log": cmd_memory_log, "memory-revert": cmd_memory_revert,
     "fastcheck": cmd_fastcheck, "breakdown": cmd_breakdown,
     "train": cmd_train, "evaluate": cmd_evaluate, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
