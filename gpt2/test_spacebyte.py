"""
test_spacebyte.py - checks for arm S (gpt2/spacebyte.py) on CPU.

    python gdelta/gpt2/test_spacebyte.py

  1. Patch starts follow SpaceByte's rule: the first byte of each run of spacelike bytes, plus position 0.
  2. The blocked sliding-window attention equals plain attention with an explicit window mask (t-W < p <= t).
  3. Causal: changing bytes after t never changes the logits up to t.
  4. A window whose bytes are padded on the right gives the same logits on the real bytes (padding never leaks back).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from gpt2.spacebyte import Block, SpaceByte, patch_starts


def main():
    torch.manual_seed(0)
    x = torch.tensor([list(b"Hi, there!!  You... ok\xc3\xa9x")])
    st = patch_starts(x)[0].tolist()
    expect = [i == 0 for i in range(x.shape[1])]
    s = b"Hi, there!!  You... ok\xc3\xa9x"
    sp = [not (48 <= c <= 57 or 65 <= c <= 90 or 97 <= c <= 122 or 128 <= c <= 191) for c in s]
    for i in range(1, len(s)):
        expect[i] = sp[i] and not sp[i - 1]
    assert st == expect, (st, expect)
    assert st[2] and not st[3] and st[9] and not st[10] and st[22], "rule examples"   # ',', '!', 0xC3
    print("1 OK: patch starts follow SpaceByte's spacelike rule")

    blk = Block(32, window=8, head_dim=8)
    for T in (5, 8, 21, 40):
        q, k, v = (torch.randn(2, 4, T, 8) for _ in range(3))
        got = blk.attend(q, k, v)
        t = torch.arange(T)
        mask = (t[None] <= t[:, None]) & (t[None] > t[:, None] - 8)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        assert torch.allclose(got, ref, atol=1e-5), (T, (got - ref).abs().max())
    print("2 OK: blocked sliding-window attention == masked attention (window 8, lengths 5..40)")

    net = SpaceByte(d=64, layers=2, head_dim=16).eval()
    g = torch.Generator().manual_seed(1)
    xb = torch.randint(97, 123, (2, 90), generator=g)
    xb[:, ::7] = 32
    xb2 = xb.clone()
    xb2[:, 51:] = torch.randint(32, 127, (2, 39), generator=g)
    with torch.no_grad():
        a, b = net(xb), net(xb2)
    assert torch.allclose(a[:, :51], b[:, :51], atol=1e-5), (a[:, :51] - b[:, :51]).abs().max()
    print("3 OK: bytes after t never change predictions up to t")

    with torch.no_grad():
        padded = torch.cat([xb, torch.zeros(2, 30, dtype=torch.long)], 1)
        assert torch.allclose(net(padded)[:, :90], net(xb), atol=1e-5)
    print("4 OK: right padding never changes the real bytes' predictions")
    print("SPACEBYTE TESTS PASSED")


if __name__ == "__main__":
    main()
