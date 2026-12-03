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
"""
from __future__ import annotations

import argparse, heapq, html, json, math, os, re, sys, time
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
LN2 = math.log(2.0)
DEV = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("SIM_DEVICE", "") != "cpu" else "cpu")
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
            ids = []
            sep = txt.endswith(b"\x00")                 # OpenWebText: documents end with a 0 byte; enwik8: one text
            docs = txt.split(b"\x00")[:-1] if sep else [txt]
            for d in docs:
                ids.extend(enc.encode_ordinary(d.decode("utf-8", "ignore")) + ([enc.eot_token] if sep else []))
            ids = np.array(ids, dtype=np.uint16)
            txt = b"".join(enc.decode_single_token_bytes(i) if i != enc.eot_token else b"\x00" for i in ids)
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
        self.tok = np.load(OUT / f"{name}_tok.npy").astype(np.int64)
        self.txt = np.frombuffer((OUT / f"{name}.txt").read_bytes(), dtype=np.uint8)
        lens = np.load(OUT / "token_lens.npy")
        self.start = np.r_[0, np.cumsum(lens[self.tok])]            # byte offset of each token
        self.n = (len(self.tok) - 1) // (WIN - 1)                   # windows share their edge token

    def window(self, k):
        s = k * (WIN - 1)
        return s, s + WIN                                           # tokens [s, s+WIN)

    def tokens(self, ks):
        return torch.from_numpy(np.stack([self.tok[slice(*self.window(k))] for k in ks]))

    def bytes_(self, ks):
        """Windows of bytes [start(s), start(s+WIN)); targets are the bytes of tokens s+1..s+WIN-1."""
        rows = []
        for k in ks:
            s, e = self.window(k)
            b0, t0, b1 = self.start[s], self.start[s + 1], self.start[e]
            rows.append((self.txt[b0:b1], t0 - b0))
        L = max(len(r) for r, _ in rows)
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
    heads = B_HEADS or max(1, D // 64)
    a_layers = int(os.environ.get("SIM_A_LAYERS", "4"))
    vocab = json.load(open(OUT / "bpe.json"))["vocab"] if (OUT / "bpe.json").exists() else VOCAB
    a_vocab = (vocab + 63) // 64 * 64                                   # padded to a multiple of 64, as nanoGPT
    A = GPT(GPTConfig(block_size=WIN, vocab_size=a_vocab, n_layer=a_layers, n_head=int(os.environ.get("SIM_A_HEADS", "0")) or max(1, D // 32),
                      n_embd=D))
    if arm == "A":
        return A
    total = lambda n: sum(p.numel() for p in n.parameters())        # noqa: E731  (lookup tables included)
    if MATCH == "dense":                       # the ladder's rule: Grove's dense weights <= GPT-2's, tables not counted
        total = lambda n: n.dense_params()                              # noqa: E731
    limit = total(A)
    rows = NGRAM_ROWS or (1 << 16 if MATCH == "dense" else max(256, vocab * D // (4 * 64)))
    ctor = {"B": lambda L: M.GroveDelta(d=D, layers=L, heads=heads, counters=False, ngram_rows=rows),
            "K": lambda L: GroveDeltaRecall(d=D, layers=L, heads=heads, ngram_rows=rows),
            "P": lambda L: GroveDeltaSlots(d=D, layers=L, heads=heads, slot_dh=32, ngram_rows=rows)}[arm]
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
    return net


def bits(net, arm, data, ks):
    """Summed bits over the target bytes of windows ks, and the per-target tensors for the curve."""
    if arm == "A":
        t = data.tokens(ks).to(DEV)
        lg = net(t[:, :-1])
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), t[:, 1:].reshape(-1), reduction="sum") / LN2
    x, m = (z.to(DEV) for z in data.bytes_(ks))
    lg = net(x[:, :-1]).reshape(-1, 256).float()
    ce = F.cross_entropy(lg, x[:, 1:].reshape(-1), reduction="none")
    return (ce * m.reshape(-1)).sum() / LN2


def cmd_run(a):
    arm, seed, name = a.arm, a.seed, a.arm + a.tag
    torch.set_num_threads(a.threads)
    train, test = Data("train"), Data("test")
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False           # fp32 everywhere, as on the CPU
    torch.backends.cudnn.allow_tf32 = False
    net = make(arm).to(DEV)
    if arm != "A":
        from gdelta import fast, model as M
        from gpt2.models import apply_fast
        apply_fast(net, {"pool"})                                     # same maths, sort-free pooling
        # the delta rule as chunked matrix products (fast.gdr_chunk, exact to ~1e-7) instead of a Python loop over
        # every patch, which is what model.py falls back to off the GPU
        M.gated_delta_rule = lambda q, k, v, g, beta, chunk=64: fast.gdr_chunk(q, k, v, g, beta)[0]
    decay = [p for p in net.parameters() if p.dim() >= 2]
    other = [p for p in net.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95))
    order = np.random.default_rng(1337).permutation(train.n)       # the same batches for every arm and seed
    warm = max(1, STEPS // 10)
    curve, t0 = [], time.time()
    for step in range(STEPS):
        lr = LR * (step + 1) / warm if step < warm else \
            0.1 * LR + 0.45 * LR * (1 + math.cos(math.pi * (step - warm) / max(1, STEPS - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        ks = order[(step * BATCH) % train.n: (step * BATCH) % train.n + BATCH]
        nb = train.target_bytes(ks)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for j in range(0, len(ks), MICRO or len(ks)):   # gradient accumulation: the same gradient, less memory
            part = bits(net, arm, train, ks[j:j + (MICRO or len(ks))]) / nb
            part.backward()
            tot += part.item()
        loss = torch.tensor(tot)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        curve.append(round(loss.item(), 4))
        if (step + 1) % 100 == 0:
            print(f"{arm} s{seed} step {step + 1}/{STEPS} bpb {np.mean(curve[-20:]):.4f} {time.time() - t0:.0f} s",
                  flush=True)
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        ks_all = list(range(min(EVAL_WINDOWS, test.n)))
        for i in range(0, len(ks_all), 16):
            ks = ks_all[i:i + 16]
            tot += bits(net, arm, test, ks).item()
            n += test.target_bytes(ks)
    res = {"arm": name, "ngram_k": NGRAM_K, "ngram_mode": NGRAM_MODE, "seed": seed, "dense_params": net.dense_params(),
           "total_params": sum(p.numel() for p in net.parameters()), "device": str(DEV), "steps": STEPS, "batch": BATCH, "win": WIN,
           "lr": LR, "d": D, "layers": len(net.blocks) if hasattr(net, "blocks") else len(net.transformer.h),
           "train_curve": curve, "test_bpb": tot / n, "test_bytes": n, "seconds": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}_s{seed}.json").write_text(json.dumps(res))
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
    r.add_argument("--arm", required=True, choices=list("ABKP"))
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--tag", default="", help="suffix for the run name, e.g. _mh4 (results file {arm}{tag}_s{seed})")
    sub.add_parser("summary")
    a = ap.parse_args(argv)
    {"prep": cmd_prep, "run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
