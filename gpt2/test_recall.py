"""
test_recall.py - checks for arm K (gpt2/recall.py), CPU, smoke size. Run from gdelta/:  python -m gpt2.test_recall

  1  match_predictions equals a brute-force search (most recent earlier occurrence of the last n bytes, next byte)
  2  causality: changing bytes after position t changes neither the matches nor K's logits at or before t
  3  an untrained K computes exactly B (same weights, recall parameters at zero)
  4  the fast paths (pool, bucket) give the same K
  5  learning: on text that repeats phrases within a window, K learns lower loss than B with the same seed and steps
"""
from __future__ import annotations

import os, sys, time

os.environ.setdefault("GDELTA_SMOKE", "1")
import numpy as np
import torch
import torch.nn.functional as F

from gdelta import model as M
from gpt2.recall import NONE, GroveDeltaRecall, match_predictions


def brute(x, orders):
    B, T = x.shape
    out = np.full((B, T, len(orders)), NONE)
    for b in range(B):
        r = x[b].tolist()
        for t in range(T):
            for k, n in enumerate(orders):
                if t < n - 1:
                    continue
                pat = r[t - n + 1: t + 1]
                for j in range(t - 1, n - 2, -1):
                    if r[j - n + 1: j + 1] == pat:
                        out[b, t, k] = r[j + 1]
                        break
    return out


def make(seed=0, recall=True):
    torch.manual_seed(seed)
    kw = dict(d=32, layers=2, heads=2, ngram_rows=256)
    return GroveDeltaRecall(**kw) if recall else M.GroveDelta(counters=False, **kw)


def copy_text(rng, n_rows, L):
    """Rows of random 'words'; each row repeats some of its own phrases later (copyable only from context)."""
    rows = []
    for _ in range(n_rows):
        words = [bytes(rng.integers(97, 123, rng.integers(2, 8)).astype(np.uint8)) for _ in range(40)]
        out = b""
        while len(out) < L:
            if len(out) > 60 and rng.random() < 0.5:
                s = rng.integers(0, len(out) - 30)
                out += out[s: s + rng.integers(12, 30)]
            else:
                out += words[rng.integers(len(words))] + b" "
        rows.append(np.frombuffer(out[:L], dtype=np.uint8))
    return torch.from_numpy(np.stack(rows).astype(np.int64))


def main():
    rng = np.random.default_rng(0)
    orders = (2, 4, 8)
    x = torch.from_numpy(rng.integers(97, 101, (3, 120)))                   # small alphabet: many repeats
    got = match_predictions(x, orders).numpy()
    ref = brute(x.numpy(), orders)
    assert (got == ref).all(), np.argwhere(got != ref)[:5]
    print(f"1 ok: matches equal brute force ({(got != NONE).mean():.0%} of slots matched)")

    t = 70
    y = x.clone()
    y[:, t + 1:] = torch.from_numpy(rng.integers(97, 101, (3, 120 - t - 1)))
    assert (match_predictions(y, orders)[:, : t + 1] == match_predictions(x, orders)[:, : t + 1]).all()
    net = make().eval()
    with torch.no_grad():
        for p in net.recall.parameters():                                   # non-zero recall weights
            p.normal_(0, 0.5)
        lx, ly = net(x), net(y)
    assert torch.allclose(lx[:, : t + 1], ly[:, : t + 1], atol=1e-5), (lx[:, :t + 1] - ly[:, :t + 1]).abs().max()
    assert not torch.allclose(lx[:, t + 1:], ly[:, t + 1:])
    print("2 ok: causal (matches and logits at <= t ignore later bytes)")

    k, bnet = make(1).eval(), make(1, recall=False).eval()
    missing = k.load_state_dict(bnet.state_dict(), strict=False).missing_keys
    assert all(m.startswith("recall.") for m in missing), missing
    with torch.no_grad():
        assert torch.equal(k(x), bnet(x))
    print(f"3 ok: untrained K == B ({k.dense_params() - bnet.dense_params()} extra parameters at d=32)")

    from gdelta import fast
    from gpt2.models import apply_fast
    with torch.no_grad():
        base = net(x)
        apply_fast(net, {"pool", "bucket"})
        same = net(x)
    fast.disable()
    assert torch.allclose(base, same, atol=1e-5), (base - same).abs().max()
    print("4 ok: fast paths (pool, bucket) give the same K")

    data = copy_text(rng, 64, 256)
    val = copy_text(np.random.default_rng(9), 16, 256)
    res = {}
    for name, recall in (("B", False), ("K", True)):
        net = make(2, recall).train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
        g = torch.Generator().manual_seed(0)
        t0 = time.time()
        for step in range(int(os.environ.get("RECALL_TEST_STEPS", "200"))):
            idx = torch.randint(0, len(data), (16,), generator=g)
            loss, _ = net.loss(data[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            res[name] = net.loss(val)[0].item()
        print(f"   {name}: val {res[name]:.3f} bits/byte after training ({time.time() - t0:.0f} s)")
    assert res["K"] < res["B"] - 0.05, res
    print(f"5 ok: on context-repeating text K learns {res['B'] - res['K']:.3f} bits/byte lower than B")
    print("ALL RECALL CHECKS PASSED")


if __name__ == "__main__":
    sys.exit(main())
