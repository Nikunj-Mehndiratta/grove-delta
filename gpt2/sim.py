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

import argparse, heapq, json, math, os, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

GD = Path(__file__).resolve().parents[1]
DATA = GD.parent / "gcm" / "data"
OUT = Path(os.environ.get("SIM_DIR", GD / "gpt2" / "sim_runs"))
VOCAB = int(os.environ.get("SIM_VOCAB", "4096"))
WIN = int(os.environ.get("SIM_WIN", "256"))           # tokens per window (about 3.3 bytes each on enwik8)
BATCH = int(os.environ.get("SIM_BATCH", "16"))
STEPS = int(os.environ.get("SIM_STEPS", "800"))
LR = float(os.environ.get("SIM_LR", "2e-3"))
D = int(os.environ.get("SIM_D", "128"))
EVAL_WINDOWS = int(os.environ.get("SIM_EVAL", "300"))
LN2 = math.log(2.0)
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


def cmd_prep(a):
    OUT.mkdir(parents=True, exist_ok=True)
    train = (DATA / "enwik8_20M.train").read_bytes()
    test = (DATA / "enwik8.test").read_bytes()
    t0 = time.time()
    merges = train_bpe(train[:5_000_000], VOCAB)
    print(f"BPE: {len(merges) + 256} tokens in {time.time() - t0:.0f} s")
    tb = token_bytes(merges)
    lens = np.array([len(b) for b in tb], dtype=np.int64)
    for name, txt in (("train", train), ("test", test)):
        ids = encode(txt, merges)
        assert int(lens[ids].sum()) == len(txt), "tokens do not cover the bytes"
        np.save(OUT / f"{name}_tok.npy", ids)
        (OUT / f"{name}.txt").write_bytes(txt)
        print(f"{name}: {len(ids):,} tokens, {len(txt):,} bytes ({len(txt) / len(ids):.2f} bytes/token)")
    np.save(OUT / "token_lens.npy", lens)
    json.dump({"merges": merges, "vocab": VOCAB}, open(OUT / "bpe.json", "w"))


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
    heads = max(1, D // 64)
    a_layers = int(os.environ.get("SIM_A_LAYERS", "4"))
    A = GPT(GPTConfig(block_size=WIN, vocab_size=VOCAB, n_layer=a_layers, n_head=max(1, D // 32), n_embd=D))
    if arm == "A":
        return A
    limit = A.dense_params()
    ctor = {"B": lambda L: M.GroveDelta(d=D, layers=L, heads=heads, counters=False),
            "K": lambda L: GroveDeltaRecall(d=D, layers=L, heads=heads),
            "P": lambda L: GroveDeltaSlots(d=D, layers=L, heads=heads, slot_dh=32)}[arm]
    L = 1
    while ctor(L + 1).dense_params() <= limit:          # the ladder rule: never more dense weights than A
        L += 1
    if os.environ.get("SIM_B_LAYERS"):
        L = int(os.environ["SIM_B_LAYERS"])
    return ctor(L)


def bits(net, arm, data, ks):
    """Summed bits over the target bytes of windows ks, and the per-target tensors for the curve."""
    if arm == "A":
        t = data.tokens(ks)
        lg = net(t[:, :-1])
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), t[:, 1:].reshape(-1), reduction="sum") / LN2
    x, m = data.bytes_(ks)
    lg = net(x[:, :-1]).reshape(-1, 256).float()
    ce = F.cross_entropy(lg, x[:, 1:].reshape(-1), reduction="none")
    return (ce * m.reshape(-1)).sum() / LN2


def cmd_run(a):
    arm, seed = a.arm, a.seed
    torch.set_num_threads(a.threads)
    train, test = Data("train"), Data("test")
    torch.manual_seed(seed)
    net = make(arm)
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
        loss = bits(net, arm, train, ks) / nb
        opt.zero_grad(set_to_none=True)
        loss.backward()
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
    res = {"arm": arm, "seed": seed, "dense_params": net.dense_params(), "steps": STEPS, "batch": BATCH, "win": WIN,
           "lr": LR, "d": D, "layers": len(net.blocks) if hasattr(net, "blocks") else len(net.transformer.h),
           "train_curve": curve, "test_bpb": tot / n, "test_bytes": n, "seconds": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(res))
    print(f"{arm} s{seed}: held-out {res['test_bpb']:.4f} bpb, {res['dense_params']:,} params, "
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
    for arm in sorted(runs, key="ABKPG".find):
        v = np.array([r["test_bpb"] for r in runs[arm]])
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        gap = f"{v.mean() - a_mean:+.4f}" if a_mean is not None else "-"
        print(f"{arm:4} {len(v):>5} {runs[arm][0]['dense_params']:>10,} {v.mean():>10.4f} +- {sd:.4f} {gap:>9}")
    if "A" in runs:
        steps = len(runs["A"][0]["train_curve"])
        marks = [int(steps * f) - 1 for f in (0.1, 0.25, 0.5, 0.75, 1.0)]
        A = np.mean([r["train_curve"] for r in runs["A"]], 0)
        sm = lambda c, i: float(np.mean(c[max(0, i - 19): i + 1]))       # noqa: E731
        print("\npaired training gap to A (same batches; mean of 20 steps), at 10/25/50/75/100% of the run:")
        for arm in sorted(runs, key="ABKPG".find):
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
    sub.add_parser("summary")
    a = ap.parse_args(argv)
    {"prep": cmd_prep, "run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
