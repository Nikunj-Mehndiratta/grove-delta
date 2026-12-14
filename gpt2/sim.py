"""
sim.py - a small, CPU-sized version of the GPT-2 vs Grove-Delta comparison, to try model ideas in minutes before
spending GPU time. Same protocol as the ladder, scaled down:

  text     enwik8 (Wikipedia, diverse like OpenWebText; TinyStories is too easy: at 8M B caught up with the
           transformer there, while on web text the gap stayed). Train: gcm/data/enwik8_20M.train; held out:
           gcm/data/enwik8.test (never trained on).
  tokens   a byte-level BPE with 4,096 tokens trained here on the first 5 MB of the training text (the 8M rung's
           setup; tiktoken is not installed locally). Tokens partition the bytes exactly.
  windows  WIN tokens per window; arm A reads the tokens, the byte arms read the same window's bytes; every arm is
           scored on the bytes of tokens 1..WIN-1 (A: token bits / those bytes), so all report bits per byte of the
           same text. Batches come in the same seeded order for every arm.
  arms     A GPT-2 shape (models.GPT: learned positions, GELU, tied embedding), B Grove-Delta, K B + recall layer,
           P K + slot memory, at d=128; B's layers are the most whose dense parameters stay <= A's (the ladder rule).
  recipe   AdamW (0.9, 0.95), weight decay 0.1, clip 1.0, linear warmup over 10% of steps then cosine to 10%, the same
           learning rate for every arm, fp32 on CPU.

    python -m gpt2.sim prep                       (from gdelta/; once, a few minutes)
    python -m gpt2.sim run --arm B --seed 0       (one run; writes sim_runs/B_s0.json with the curve and held-out bpb)
    python -m gpt2.sim summary                    (mean +- sd over seeds, paired gaps to A)

Long runs (the fair test, gpt2/build_fair.py): SIM_CKPT_EVERY saves a checkpoint every N steps and a rerun resumes
from it; SIM_STOP_AT (unix time) pauses at the next checkpoint after that time (exit code 3); SIM_EVAL_EVERY scores
SIM_EVAL_MID held-out windows every N steps (the held-out curve); SIM_AMP=fp16 trains with float16 autocast on a GPU;
SIM_A_D gives GPT-2 its own width.
"""
from __future__ import annotations

import argparse, contextlib, heapq, html, json, math, os, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

GD = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SIM_DATA", GD.parent / "gcm" / "data"))
OUT = Path(os.environ.get("SIM_DIR", GD / "gpt2" / "sim_runs"))
VOCAB = int(os.environ.get("SIM_VOCAB", "8192"))
CLEAN = os.environ.get("SIM_CLEAN", "1") == "1"        # strip enwik8's XML / wiki markup, keep the prose
# Grove's hashed n-gram tables (4 tables x rows x 64): by default sized so they hold as many numbers as GPT-2's token
# table (VOCAB x D), and both arms are matched on TOTAL parameters, lookup tables included (v1 matched dense
# parameters only, which left Grove's 16.8M table entries uncounted: 15x the model at this size)
NGRAM_ROWS = int(os.environ.get("SIM_NGRAM_ROWS", "0"))
# switches that move the sim toward the GPU ladder's setup, one at a time (the alignment ablation)
SOURCE = os.environ.get("SIM_SOURCE", "enwik8")             # 'enwik8' (clean prose) or 'owt' (OpenWebText parquet)
TOKENIZER = os.environ.get("SIM_TOKENIZER", "bpe")          # 'bpe' (trained here, SIM_VOCAB) or 'gpt2' (tiktoken)
MATCH = os.environ.get("SIM_MATCH", "total")                # 'total' (tables counted) or 'dense' (the ladder's rule)
B_HEADS = int(os.environ.get("SIM_B_HEADS", "0"))           # Grove heads (0: d // 64; the ladder used head size 128)
TRAIN_MB = float(os.environ.get("SIM_TRAIN_MB", "60"))      # OpenWebText training text to keep
VAL_DOCS = int(os.environ.get("SIM_VAL_DOCS", "2000"))
NGRAM_K = int(os.environ.get("SIM_NGRAM_K", "1"))           # smaller tables per order (gpt2/multihash.py), same entries
NGRAM_MODE = os.environ.get("SIM_NGRAM_MODE", "sum")        # 'sum' (K tables of R/K rows) or 'cat' (K x R x 64/K)
WIN = int(os.environ.get("SIM_WIN", "256"))           # tokens per window (about 3.3 bytes each on enwik8)
BATCH = int(os.environ.get("SIM_BATCH", "16"))
MICRO = int(os.environ.get("SIM_MICRO", "0"))          # windows per forward pass (0: the whole batch); same gradient
STEPS = int(os.environ.get("SIM_STEPS", "800"))
LR = float(os.environ.get("SIM_LR", "2e-3"))
D = int(os.environ.get("SIM_D", "128"))
EVAL_WINDOWS = int(os.environ.get("SIM_EVAL", "300"))
A_D = int(os.environ.get("SIM_A_D", "0")) or D               # GPT-2's width (default: the same as Grove's)
CKPT_EVERY = int(os.environ.get("SIM_CKPT_EVERY", "0"))      # checkpoint every N steps; a rerun resumes (0: off)
STOP_AT = float(os.environ.get("SIM_STOP_AT", "0"))          # unix time: pause at the next checkpoint after it
EVAL_EVERY = int(os.environ.get("SIM_EVAL_EVERY", "0"))      # held-out score every N steps (0: only at the end)
EVAL_MID = int(os.environ.get("SIM_EVAL_MID", "200"))        # windows per mid-run score
EVAL_FROM = int(os.environ.get("SIM_EVAL_FROM", "0"))        # first held-out window scored (the fair test picks
                                                             # learning rates on windows apart from the final score's)
BYTE_BUCKET = int(os.environ.get("SIM_BYTE_BUCKET", "0"))   # pad byte windows to a multiple of this (speed only)
LN2 = math.log(2.0)
DEV = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("SIM_DEVICE", "") != "cpu" else "cpu")
AMP = os.environ.get("SIM_AMP", "") == "fp16" and DEV.type == "cuda"   # float16 autocast + loss scaling (GPU only)
PAUSED = 3                                                   # exit code of a run paused at SIM_STOP_AT
PAT = re.compile(rb"'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")


# ---------------------------------------------------------------------------------------------------------------
# byte-level BPE (trained here; no download)
# ---------------------------------------------------------------------------------------------------------------

def train_bpe(text: bytes, vocab: int):
    words = Counter(PAT.findall(text))
    seqs = [list(w) for w in words]
    freq = list(words.values())
    pairs = Counter()
    where = defaultdict(set)
    for i, s in enumerate(seqs):
        for a, b in zip(s, s[1:]):
            pairs[(a, b)] += freq[i]
            where[(a, b)].add(i)
    heap = [(-c, p) for p, c in pairs.items()]
    heapq.heapify(heap)
    merges, nxt = [], 256
    while nxt < vocab and heap:
        c, p = heapq.heappop(heap)
        if pairs.get(p, 0) != -c or -c <= 0:
            continue
        merges.append(p)
        touched = set()
        for i in list(where[p]):
            s, f = seqs[i], freq[i]
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] -= f
                where[(a, b)].discard(i)
                touched.add((a, b))
            out, j = [], 0
            while j < len(s):
                if j + 1 < len(s) and (s[j], s[j + 1]) == p:
                    out.append(nxt)
                    j += 2
                else:
                    out.append(s[j])
                    j += 1
            seqs[i] = out
            for a, b in zip(out, out[1:]):
                pairs[(a, b)] += f
                where[(a, b)].add(i)
                touched.add((a, b))
        for q in touched:
            if pairs.get(q, 0) > 0:
                heapq.heappush(heap, (-pairs[q], q))
        nxt += 1
    return merges


def token_bytes(merges):
    tb = [bytes([i]) for i in range(256)]
    for a, b in merges:
        tb.append(tb[a] + tb[b])
    return tb


def encode(text: bytes, merges):
    rank = {p: i for i, p in enumerate(merges)}
    cache, out = {}, []
    for w in PAT.findall(text):
        ids = cache.get(w)
        if ids is None:
            ids = list(w)
            while len(ids) > 1:
                best = min(range(len(ids) - 1), key=lambda j: rank.get((ids[j], ids[j + 1]), 1 << 30))
                r = rank.get((ids[best], ids[best + 1]))
                if r is None:
                    break
                ids = ids[:best] + [256 + r] + ids[best + 2:]
            cache[w] = ids
        out.extend(ids)
    return np.array(out, dtype=np.uint16)


def clean_wiki(t: bytes) -> bytes:
    """enwik8 -> Wikipedia prose: drop XML, templates, tables, references, files, categories and interlanguage links;
    keep link text; unescape entities."""
    s = t.decode("utf-8", "ignore")
    s = re.sub(r"<[^>]*>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", " ", s, flags=re.S)
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    s = re.sub(r"<[^>]*>", " ", s)
    for _ in range(6):
        s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    s = re.sub(r"\{\|.*?\|\}", " ", s, flags=re.S)
    s = re.sub(r"\[\[(?:File|Image|Category|[a-z][a-z-]{1,11}):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", " ", s)
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", s)
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", s, flags=re.M)
    s = re.sub(r"^[*#:;]+\s*", "", s, flags=re.M)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.encode("utf-8")


def owt_docs():
    """OpenWebText documents from parquet files in DATA: owt_train*.parquet for training (up to SIM_TRAIN_MB of text),
    owt_val.parquet for validation (its first SIM_VAL_DOCS documents). Documents are separated by a 0 byte, as the
    ladder's byte stream separates them (GPT-2's <|endoftext|>)."""
    import pandas as pd
    def take(files, limit_bytes=None, limit_docs=None):
        out, n = [], 0
        for f in files:
            for d in pd.read_parquet(f, columns=["text"])["text"]:
                b = d.encode("utf-8")
                out.append(b)
                n += len(b) + 1
                if (limit_bytes and n >= limit_bytes) or (limit_docs and len(out) >= limit_docs):
                    return out
        return out
    train = take(sorted(DATA.glob("owt_train*.parquet")), limit_bytes=int(TRAIN_MB * 1e6))
    val = take([DATA / "owt_val.parquet"], limit_docs=VAL_DOCS)
    return train, val


def cmd_prep(a):
    OUT.mkdir(parents=True, exist_ok=True)
    if SOURCE == "owt":
        train_docs, val_docs = owt_docs()
        train, test = b"\x00".join(train_docs) + b"\x00", b"\x00".join(val_docs) + b"\x00"
    else:
        train = (DATA / os.environ.get("SIM_TRAIN_FILE", "enwik8_20M.train")).read_bytes()   # (scaling: 95 MB)
        test = (DATA / "enwik8.test").read_bytes()
        if CLEAN:
            train, test = clean_wiki(train), clean_wiki(test)
    t0 = time.time()
    if TOKENIZER == "gpt2":                        # the ladder's tokenizer: GPT-2's 50,257 tokens via tiktoken
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        lens = np.array([len(enc.decode_single_token_bytes(i)) for i in range(enc.n_vocab)], dtype=np.int64)
        lens[enc.eot_token] = 1                    # <|endoftext|> <-> the 0 byte between documents
        merges = None
    else:
        merges = train_bpe(train[:5_000_000], VOCAB)
        lens = np.array([len(b) for b in token_bytes(merges)], dtype=np.int64)
    print(f"tokenizer {TOKENIZER}: {len(lens)} tokens in {time.time() - t0:.0f} s")
    for name, txt in (("train", train), ("test", test)):
        if merges is None:
            sep = txt.endswith(b"\x00")                 # OpenWebText: documents end with a 0 byte; enwik8: one text
            docs = [d.decode("utf-8", "ignore") for d in (txt.split(b"\x00")[:-1] if sep else [txt])]
            del txt
            parts, outs = [], []                        # per-document arrays: a 100M-token Python list needs ~4 GB
            for j in range(0, len(docs), 4096):
                chunk = docs[j:j + 4096]
                for d, ids_d in zip(chunk, enc.encode_ordinary_batch(chunk, num_threads=os.cpu_count() or 4)):
                    parts.append(np.array(ids_d + ([enc.eot_token] if sep else []), dtype=np.uint16))
                    outs.append(d.encode("utf-8") + (b"\x00" if sep else b""))   # BPE is lossless: same bytes
            ids, txt = np.concatenate(parts), b"".join(outs)
            del parts, outs, docs
        else:
            ids = encode(txt, merges)
        assert int(lens[ids].sum()) == len(txt), "tokens do not cover the bytes"
        np.save(OUT / f"{name}_tok.npy", ids)
        (OUT / f"{name}.txt").write_bytes(txt)
        print(f"{name}: {len(ids):,} tokens, {len(txt):,} bytes ({len(txt) / len(ids):.2f} bytes/token)")
    np.save(OUT / "token_lens.npy", lens)
    json.dump({"merges": merges, "vocab": int(len(lens)), "tokenizer": TOKENIZER, "source": SOURCE},
              open(OUT / "bpe.json", "w"))


# ---------------------------------------------------------------------------------------------------------------
# data: the same windows as tokens (arm A) and bytes (byte arms)
# ---------------------------------------------------------------------------------------------------------------

class Data:
    def __init__(self, name):
        self.tok = np.load(OUT / f"{name}_tok.npy")                    # (uint16 for GPT-2's tokens: half the memory)
        self.txt = np.frombuffer((OUT / f"{name}.txt").read_bytes(), dtype=np.uint8)
        lens = np.load(OUT / "token_lens.npy")
        self.start = np.r_[0, np.cumsum(lens[self.tok])]            # byte offset of each token
        self.n = (len(self.tok) - 1) // (WIN - 1)                   # windows share their edge token

    def window(self, k):
        s = k * (WIN - 1)
        return s, s + WIN                                           # tokens [s, s+WIN)

    def tokens(self, ks):
        return torch.from_numpy(np.stack([self.tok[slice(*self.window(k))] for k in ks]).astype(np.int64))

    def bytes_(self, ks):
        """Windows of bytes [start(s), start(s+WIN)); targets are the bytes of tokens s+1..s+WIN-1."""
        rows = []
        for k in ks:
            s, e = self.window(k)
            b0, t0, b1 = self.start[s], self.start[s + 1], self.start[e]
            rows.append((self.txt[b0:b1], t0 - b0))
        L = max(len(r) for r, _ in rows)
        if BYTE_BUCKET:                                    # few distinct lengths for compiled code; the padding sits
            L = -(-L // BYTE_BUCKET) * BYTE_BUCKET         # after every target and is masked out of the loss
        x = np.zeros((len(rows), L), dtype=np.int64)
        m = np.zeros((len(rows), L - 1), dtype=bool)
        for j, (r, off) in enumerate(rows):
            x[j, :len(r)] = r
            m[j, off - 1: len(r) - 1] = True
        return torch.from_numpy(x), torch.from_numpy(m)

    def target_bytes(self, ks):
        return int(sum(self.start[self.window(k)[1]] - self.start[self.window(k)[0] + 1] for k in ks))


# ---------------------------------------------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------------------------------------------

def make(arm):
    os.environ.setdefault("GPT2_SIZE", "16m")
    from gdelta import model as M
    from gpt2.models import GPT, GPTConfig
    from gpt2.recall import GroveDeltaRecall
    from gpt2.slots import GroveDeltaSlots
    from gpt2.ultrafast import GroveDeltaRecallUF, GroveDeltaRecallUFPlus
    wpp = int(os.environ.get("SIM_WPP", "1"))                 # words per patch (gpt2/ultrafast.py); 1 = unchanged
    if wpp > 1 and not getattr(M.boundaries, "wpp", 0):
        base_bnd = M.boundaries

        def boundaries(x, max_patch=8):
            bnd = base_bnd(x, max_patch)
            return bnd & (bnd.long().cumsum(-1) % wpp == 0)
        boundaries.wpp = wpp
        M.boundaries = boundaries
    heads = B_HEADS or max(1, D // 64)
    a_layers = int(os.environ.get("SIM_A_LAYERS", "4"))
    vocab = json.load(open(OUT / "bpe.json"))["vocab"] if (OUT / "bpe.json").exists() else VOCAB
    if os.environ.get("SIM_SIZE_VOCAB"):          # CPU screens at the 16M fair shapes on a small-vocabulary corpus:
        vocab = int(os.environ["SIM_SIZE_VOCAB"])  # GPT-2's size (and so Grove's budget) as with a 50,257 vocabulary
    a_vocab = (vocab + 63) // 64 * 64                                   # padded to a multiple of 64, as nanoGPT
    A = GPT(GPTConfig(block_size=WIN, vocab_size=a_vocab, n_layer=a_layers,
                      n_head=int(os.environ.get("SIM_A_HEADS", "0")) or max(1, A_D // 32), n_embd=A_D))
    if arm == "A":
        return A
    total = lambda n: sum(p.numel() for p in n.parameters())        # noqa: E731  (lookup tables included)
    if MATCH == "dense":                       # the ladder's rule: Grove's dense weights <= GPT-2's, tables not counted
        total = lambda n: n.dense_params()                              # noqa: E731
    limit = total(A)
    rows = NGRAM_ROWS or (1 << 16 if MATCH == "dense" else max(256, vocab * D // (4 * 64)))
    ngram_dim = int(os.environ.get("SIM_NGRAM_DIM", "64"))      # numbers per table cell (per order, before the k split)
    plus = os.environ.get("SIM_POS") == "1" or os.environ.get("SIM_FB") == "1"
    u_cls = GroveDeltaRecallUFPlus if plus else GroveDeltaRecallUF
    base = {"B": lambda L, r: M.GroveDelta(d=D, layers=L, heads=heads, counters=False, ngram_rows=r),
            "K": lambda L, r: GroveDeltaRecall(d=D, layers=L, heads=heads, ngram_rows=r),
            "U": lambda L, r: u_cls(d=D, layers=L, heads=heads, ngram_rows=r),
            "P": lambda L, r: GroveDeltaSlots(d=D, layers=L, heads=heads, slot_dh=32, ngram_rows=r)}[arm]

    def build(L, r):
        net = base(L, r)
        if ngram_dim != 64:                                   # wider cells: same hashing, longer vector per row
            net.ngram = M.HashNgram(orders=net.ngram.orders, rows=r, dim=ngram_dim, out=D)
        par = int(os.environ.get("SIM_PAR", "0"))           # gpt2/par.py: a stage of `par` side-by-side blocks on top
        if par:
            from gpt2.par import ParallelStage
            net.blocks.append(ParallelStage(D, net.blocks[0].h, par))
        return net

    if os.environ.get("SIM_B_LAYERS") and (os.environ.get("SIM_FIT_ROWS") == "1" or ngram_dim != 64 or plus
                                           or os.environ.get("SIM_PAR")):
        # a fixed number of blocks and/or wider cells: the tables get as many rows as still fit under GPT-2's total
        L_fix = int(os.environ["SIM_B_LAYERS"])
        from gpt2 import improve as _imp                      # count improve.py's extra weights (e.g. DeltaProduct) too
        geo_extra = 0
        if os.environ.get("SIM_GEO") == "1":                  # gpt2/geo.py's 3D maps come out of the same budget
            from gpt2 import geo as _geo
            geo_extra = _geo.extra_params(D)
        fit = lambda r: total(_imp.wrap_ctor(lambda L: build(L, r))(L_fix)) + geo_extra   # noqa: E731
        t1, t2 = fit(1024), fit(2048)
        rows = 1024 + int((limit - t1) // ((t2 - t1) / 1024))
        assert rows >= 256, f"{L_fix} blocks do not fit under {limit:,} parameters"
    ctor = lambda L: build(L, rows)                                     # noqa: E731
    from gpt2 import improve
    ctor = improve.wrap_ctor(ctor)                      # gpt2/improve.py switches (no-op when none is set)
    L = 1
    while total(ctor(L + 1)) <= limit:                  # never more total weights than A (tables included)
        L += 1
    if os.environ.get("SIM_B_LAYERS"):
        L = int(os.environ["SIM_B_LAYERS"])
    net = ctor(L)
    if NGRAM_K > 1 or NGRAM_MODE != "sum":
        from gpt2.multihash import use_multihash
        use_multihash(net, NGRAM_K, NGRAM_MODE)
        assert total(net) == total(ctor(L)), "multi-hash tables must hold the same number of entries"
    if os.environ.get("SIM_GEO") == "1":
        assert os.environ.get("SIM_FIT_ROWS") == "1", "SIM_GEO needs SIM_FIT_ROWS=1 (its maps come out of the tables)"
        from gpt2.geo import use_geo
        use_geo(net)
        assert total(net) <= limit, f"geo: {total(net):,} > {limit:,}"
    return net


def bits(net, arm, data, ks):
    """Summed bits over the target bytes of windows ks, and the per-target tensors for the curve."""
    amp = torch.autocast("cuda", dtype=torch.float16) if AMP else contextlib.nullcontext()
    if arm == "A":
        t = data.tokens(ks).to(DEV)
        with amp:
            lg = net(t[:, :-1])
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), t[:, 1:].reshape(-1), reduction="sum") / LN2
    x, m = (z.to(DEV) for z in data.bytes_(ks))
    with amp:
        xin = x[:, :-1]                    # with byte bucketing, a contiguous copy (the strided view made the whole-
        if BYTE_BUCKET:                    # forward compile bake the window length in as a stride and crash); without
            xin = xin.contiguous()         # it, the copy made per-module compile recompile at every new length (T4 V6)
        lg = net(xin)
    from gpt2 import improve
    improve._AUX["loss"] = improve.aux_bits(net, x, m)  # extra training loss (multi-byte prediction), else None
    keep = m.reshape(-1)                                # only target bytes: padding (byte bucketing) can hold
    lg = lg.reshape(-1, 256)[keep].float()              # non-finite logits, and inf * 0 = nan would poison the sum
    return F.cross_entropy(lg, x[:, 1:].reshape(-1)[keep], reduction="sum") / LN2


def evaluate(net, arm, data, n_windows, count=False):
    """Held-out bits per byte over n_windows windows of data from window EVAL_FROM (the same windows for every arm)."""
    net.eval()
    tot, n = 0.0, 0
    compiled = None
    if getattr(net, "_eager_forward", None) is not None:   # whole-forward compile: score with the eager forward
        compiled, net.forward = net.forward, net._eager_forward
    with torch.no_grad():
        assert EVAL_FROM < data.n, f"SIM_EVAL_FROM={EVAL_FROM} but the held-out text has {data.n} windows"
        ks_all = list(range(EVAL_FROM, min(EVAL_FROM + n_windows, data.n)))
        for i in range(0, len(ks_all), 16):
            ks = ks_all[i:i + 16]
            tot += bits(net, arm, data, ks).item()
            n += data.target_bytes(ks)
    if compiled is not None:
        net.forward = compiled
    net.train()
    assert math.isfinite(tot), f"held-out bits are not finite ({tot}); refusing to report a score"   # fail loudly
    return (tot / n, n) if count else tot / n


def prepare(net, arm):
    """Speed settings for a Grove arm (SIM_FAST, SIM_COMPILE_MODE): the same maths, fewer and faster kernels."""
    if arm != "A":
        from gdelta import fast, model as M
        from gpt2.models import apply_fast
        extra = {f for f in os.environ.get("SIM_FAST", "").split(",") if f}     # e.g. bucket,compile (speed only)
        if os.environ.get("SIM_NO_COMPILE") == "1":                   # (local CPU tests: no C++ compiler on Windows)
            extra -= {"compile", "compile_all"}
        apply_fast(net, {"pool"} | (extra - {"fla"}))                 # same maths, sort-free pooling
        if "fla" in extra:                                            # fla's fused delta-rule kernel (16-bit inputs)
            from gpt2.models import enable_fla
            enable_fla()
        else:
            # the delta rule as chunked matrix products (fast.gdr_chunk, exact to ~1e-7) instead of a Python loop over
            # every patch, which is what model.py falls back to off the GPU
            M.gated_delta_rule = lambda q, k, v, g, beta, chunk=64: fast.gdr_chunk(q, k, v, g, beta)[0]
    return net


def cmd_run(a):
    arm, seed, name = a.arm, a.seed, a.arm + a.tag
    torch.set_num_threads(a.threads)
    train, test = Data("train"), Data("test")
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False           # fp32 everywhere, as on the CPU
    torch.backends.cudnn.allow_tf32 = False
    net = prepare(make(arm).to(DEV), arm)
    from gpt2 import improve
    if arm == "A" and not improve.uses_muon():        # GPT-2's own AdamW (Muon arms use make_optimizer)
        decay = [p for p in net.parameters() if p.dim() >= 2]
        other = [p for p in net.parameters() if p.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                                lr=LR, betas=(0.9, 0.95))
    else:
        opt = improve.make_optimizer(net, LR)       # the same AdamW unless an improve.py switch is set
    order = np.random.default_rng(1337).permutation(train.n)       # the same batches for every arm and seed
    if STEPS * BATCH > train.n:
        print(f"note: {STEPS * BATCH:,} windows wanted, {train.n:,} in the training text: it repeats "
              f"({STEPS * BATCH / train.n:.2f} passes)", flush=True)
    warm = max(1, STEPS // 10)
    scaler = torch.amp.GradScaler("cuda") if AMP else None
    ck = OUT / f"ckpt_{name}_s{seed}.pt"
    start, curve, evals, spent = 0, [], [], 0.0
    if CKPT_EVERY and ck.exists():                                  # continue a paused or interrupted run
        s = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        if scaler is not None and s.get("scaler"):
            scaler.load_state_dict(s["scaler"])
        torch.set_rng_state(s["rng"])
        if DEV.type == "cuda" and s.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(s["cuda_rng"])
        start, curve, evals, spent = s["step"], s["curve"], s["evals"], s["seconds"]
        print(f"{name} s{seed}: resumed at step {start}", flush=True)

    def save(step):
        tmp = ck.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "curve": curve, "evals": evals,
                    "scaler": scaler.state_dict() if scaler is not None else None, "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if DEV.type == "cuda" else None,
                    "seconds": spent + time.time() - t0}, tmp)
        os.replace(tmp, ck)                                         # never a half-written checkpoint

    t0 = time.time()
    for step in range(start, STEPS):
        lr = LR * (step + 1) / warm if step < warm else \
            0.1 * LR + 0.45 * LR * (1 + math.cos(math.pi * (step - warm) / max(1, STEPS - warm)))
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        ks = order[(step * BATCH) % train.n: (step * BATCH) % train.n + BATCH]
        nb = train.target_bytes(ks)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for j in range(0, len(ks), MICRO or len(ks)):   # gradient accumulation: the same gradient, less memory
            part = bits(net, arm, train, ks[j:j + (MICRO or len(ks))]) / nb
            aux = improve._AUX["loss"] if arm != "A" else None
            improve._AUX["loss"] = None
            loss = part if aux is None else part + aux / nb          # the curve records the next-byte loss only
            (scaler.scale(loss) if scaler is not None else loss).backward()
            tot += part.item()
        subs = getattr(opt, "opts", [opt])                          # (improve.Combined holds AdamW + Muon)
        if scaler is not None:
            for o in subs:
                scaler.unscale_(o)                                  # clip the true gradient
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if scaler is not None:
            for o in subs:
                scaler.step(o)
            scaler.update()
        else:
            opt.step()
        curve.append(round(tot, 4))
        if (step + 1) % 100 == 0:
            print(f"{arm} s{seed} step {step + 1}/{STEPS} bpb {np.mean(curve[-20:]):.4f} "
                  f"{spent + time.time() - t0:.0f} s", flush=True)
        if EVAL_EVERY and (step + 1) % EVAL_EVERY == 0 and step + 1 < STEPS:
            evals.append((step + 1, round(evaluate(net, arm, test, EVAL_MID), 4)))
            print(f"{arm} s{seed} step {step + 1} held-out ({EVAL_MID} windows) {evals[-1][1]:.4f}", flush=True)
        if CKPT_EVERY and (step + 1) % CKPT_EVERY == 0 and step + 1 < STEPS:
            save(step + 1)
            if STOP_AT and time.time() > STOP_AT:
                print(f"{name} s{seed}: paused at step {step + 1} (time limit)", flush=True)
                sys.exit(PAUSED)
    test_bpb, n = evaluate(net, arm, test, EVAL_WINDOWS, count=True)
    res = {"arm": name, "ngram_k": NGRAM_K, "ngram_mode": NGRAM_MODE, "seed": seed, "dense_params": net.dense_params(),
           "total_params": sum(p.numel() for p in net.parameters()), "device": str(DEV), "steps": STEPS, "batch": BATCH, "win": WIN,
           "lr": LR, "d": A_D if arm == "A" else D, "layers": len(net.blocks) if hasattr(net, "blocks") else len(net.transformer.h),
           "amp": AMP, "passes": STEPS * BATCH / train.n, "improve": improve.active(),
           "heads": B_HEADS or max(1, D // 64), "evals": evals, "eval_from": EVAL_FROM,
           "train_curve": curve, "test_bpb": test_bpb, "test_bytes": n, "seconds": spent + time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}_s{seed}.json").write_text(json.dumps(res))
    if ck.exists():
        ck.unlink()                                                 # finished: the results file replaces it
    print(f"{name} s{seed}: held-out {res['test_bpb']:.4f} bpb, {res['total_params']:,} params, "
          f"{res['layers']} layers, {res['seconds'] / 60:.1f} min")


def cmd_summary(a):
    runs = defaultdict(list)
    for p in sorted(OUT.glob("*_s*.json")):
        r = json.loads(p.read_text())
        runs[r["arm"]].append(r)
    if not runs:
        print("no runs yet")
        return
    print(f"{'arm':4} {'seeds':>5} {'params':>10} {'held-out bpb':>18} {'vs A':>9}")
    a_mean = np.mean([r["test_bpb"] for r in runs["A"]]) if "A" in runs else None
    order = lambda a: ("ABKPG".find(a[0]), a)                       # noqa: E731
    for arm in sorted(runs, key=order):
        v = np.array([r["test_bpb"] for r in runs[arm]])
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        gap = f"{v.mean() - a_mean:+.4f}" if a_mean is not None else "-"
        n = runs[arm][0].get("total_params", runs[arm][0]["dense_params"])
        print(f"{arm:4} {len(v):>5} {n:>10,} {v.mean():>10.4f} +- {sd:.4f} {gap:>9}")
    if "A" in runs:
        steps = len(runs["A"][0]["train_curve"])
        marks = [int(steps * f) - 1 for f in (0.1, 0.25, 0.5, 0.75, 1.0)]
        A = np.mean([r["train_curve"] for r in runs["A"]], 0)
        sm = lambda c, i: float(np.mean(c[max(0, i - 19): i + 1]))       # noqa: E731
        print("\npaired training gap to A (same batches; mean of 20 steps), at 10/25/50/75/100% of the run:")
        for arm in sorted(runs, key=order):
            if arm == "A":
                continue
            C = np.mean([r["train_curve"] for r in runs[arm]], 0)
            print(f"  {arm}: " + "  ".join(f"{sm(C, i) - sm(A, i):+.4f}" for i in marks))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True, choices=list("ABKPU"))
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--tag", default="", help="suffix for the run name, e.g. _mh4 (results file {arm}{tag}_s{seed})")
    sub.add_parser("summary")
    a = ap.parse_args(argv)
    {"prep": cmd_prep, "run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
