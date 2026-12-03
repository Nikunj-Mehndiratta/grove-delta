"""
test_slots.py - checks for arm P (gpt2/slots.py), CPU, smoke size. Run from gdelta/:  python -m gpt2.test_slots

  1  latest_before equals a brute-force search (most recent earlier patch that wrote each candidate slot)
  2  causality: changing bytes after position t changes none of P's logits at or before t
  3  an untrained P computes exactly K (same weights, slot output projection at zero)
  4  the fast paths (pool, bucket) give the same P
  5  learning, associative recall: "key is value." pairs, later asked as "key -> value." with a different separator,
     so exact byte matching (K) cannot find the value's first byte; loss on the value bytes for B, K and P
"""
from __future__ import annotations

import os, sys, time

os.environ.setdefault("GDELTA_SMOKE", "1")
import numpy as np
import torch

from gpt2.recall import GroveDeltaRecall
from gpt2.slots import GroveDeltaSlots, latest_before
from gdelta import model as M


def brute(ws, cand):
    B, P, H = ws.shape
    out = torch.full(cand.shape, -1, dtype=torch.long)
    for b in range(B):
        for t in range(P):
            for h in range(H):
                for c in range(cand.shape[-1]):
                    for p in range(t - 1, -1, -1):
                        if ws[b, p, h] == cand[b, t, h, c]:
                            out[b, t, h, c] = p
                            break
    return out


def make(kind, seed=0):
    torch.manual_seed(seed)
    kw = dict(d=32, layers=2, heads=2, ngram_rows=256)
    if kind == "P":
        return GroveDeltaSlots(slot_dh=16, **kw)
    return GroveDeltaRecall(**kw) if kind == "K" else M.GroveDelta(counters=False, **kw)


def assoc_text(rng, n_rows, L):
    """Returns bytes [n_rows, L] and a mask of value bytes in the 'asked' part (the targets that test recall)."""
    rows, masks = [], []
    let = lambda n: bytes(rng.integers(97, 123, n).astype(np.uint8))                                 # noqa: E731
    for _ in range(n_rows):
        pairs = [(let(4), let(4)) for _ in range(6)]
        out, m = b"", []
        for k, v in pairs:
            out += k + b" is " + v + b". " + let(3) + b" "
        m = [0] * len(out)
        while len(out) < L:
            k, v = pairs[rng.integers(len(pairs))]
            pre = k + b" -> "
            out += pre
            m += [0] * len(pre)
            out += v + b". "
            m += [1] * len(v) + [0, 0]
        rows.append(np.frombuffer(out[:L], dtype=np.uint8))
        masks.append(np.array(m[:L], dtype=bool))
    return torch.from_numpy(np.stack(rows).astype(np.int64)), torch.from_numpy(np.stack(masks))


def main():
    g = torch.Generator().manual_seed(0)
    ws = torch.randint(0, 7, (2, 40, 2), generator=g)
    cand = torch.randint(0, 7, (2, 40, 2, 3), generator=g)
    assert torch.equal(latest_before(ws, cand), brute(ws, cand))
    print("1 ok: slot lookups equal brute force")

    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.integers(97, 103, (2, 160)))
    x[:, ::5] = 32                                                                   # patches end at spaces
    net = make("P").eval()
    with torch.no_grad():
        net.slots.o.weight.normal_(0, 0.5)
        y = x.clone()
        t = 90
        y[:, t + 1:] = torch.from_numpy(rng.integers(97, 103, (2, 160 - t - 1)))
        lx, ly = net(x), net(y)
    assert torch.allclose(lx[:, : t + 1], ly[:, : t + 1], atol=1e-5), (lx[:, :t + 1] - ly[:, :t + 1]).abs().max()
    assert float(net.slots.last_use) > 0
    print(f"2 ok: causal (slot use {float(net.slots.last_use):.2f} of the read weight)")

    p, k = make("P", 1).eval(), make("K", 1).eval()
    missing = p.load_state_dict(k.state_dict(), strict=False).missing_keys
    assert all(m.startswith("slots.") for m in missing), missing
    with torch.no_grad():
        assert torch.equal(p(x), k(x))
    print(f"3 ok: untrained P == K ({p.dense_params() - k.dense_params():,} extra parameters at d=32)")

    from gdelta import fast
    from gpt2.models import apply_fast
    with torch.no_grad():
        base = net(x)
        apply_fast(net, {"pool", "bucket"})
        same = net(x)
    fast.disable()
    assert torch.allclose(base, same, atol=1e-5), (base - same).abs().max()
    print("4 ok: fast paths (pool, bucket) give the same P")

    data, _ = assoc_text(rng, 96, 320)
    val, vmask = assoc_text(np.random.default_rng(7), 24, 320)
    steps = int(os.environ.get("SLOT_TEST_STEPS", "300"))
    res = {}
    for kind in "BKP":
        net = make(kind, 2).train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
        gg = torch.Generator().manual_seed(0)
        t0 = time.time()
        for _ in range(steps):
            idx = torch.randint(0, len(data), (16,), generator=gg)
            loss, _ = net.loss(data[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lg = net(val[:, :-1]).float()
            ce = torch.nn.functional.cross_entropy(lg.reshape(-1, 256), val[:, 1:].reshape(-1), reduction="none")
            ce = ce.view(val.shape[0], -1) / M.LN2
            m = vmask[:, 1:]
            first = m & ~vmask[:, :-1]                                               # first byte of each value
        res[kind] = (ce.mean().item(), ce[m].mean().item(), ce[first].mean().item())
        print(f"   {kind}: all {res[kind][0]:.3f}  value bytes {res[kind][1]:.3f}  first value byte {res[kind][2]:.3f}"
              f" bits ({time.time() - t0:.0f} s)")
    print("5 done: first-value-byte bits B {:.3f} / K {:.3f} / P {:.3f} (4.70 = guessing a letter)".format(
        res["B"][2], res["K"][2], res["P"][2]))
    print("ALL SLOT CHECKS PASSED (check 5 is a measurement, not a pass/fail)")


if __name__ == "__main__":
    sys.exit(main())
