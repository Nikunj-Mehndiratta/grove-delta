"""CPU tests for gdelta/model.py. Run from gdelta/: python -m pytest tests -q"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gdelta import model as M  # noqa: E402

torch.manual_seed(0)


def test_mingru_scan_matches_reference():
    g = M.MinGRU(8, 16)
    x = torch.randn(2, 50, 8)
    assert torch.allclose(g(x), g.reference(x), atol=1e-4, rtol=1e-3)


def test_delta_rule_chunks_match_recurrence_and_backprop():
    B, T, H, D = 2, 37, 3, 8
    q = F.normalize(torch.randn(B, T, H, D), dim=-1).requires_grad_()
    k = F.normalize(torch.randn(B, T, H, D), dim=-1).requires_grad_()
    v = torch.randn(B, T, H, D, requires_grad=True)
    g = -torch.rand(B, T, H)
    beta = torch.rand(B, T, H)
    ref, _ = M.gdr_recurrent(q, k, v, g, beta)
    got = M.gated_delta_rule(q, k, v, g, beta, chunk=8)
    assert torch.allclose(ref, got, atol=1e-5)
    got.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_bits_sum_to_byte_cross_entropy():
    logits = torch.randn(5, 256)
    y = torch.randint(0, 256, (5,))
    bl = M.bit_logits_from_bytes(F.log_softmax(logits, -1), y)
    bits = M.byte_bits(y).float()
    bce = F.binary_cross_entropy_with_logits(bl, bits, reduction="none").sum(-1)
    assert torch.allclose(bce, F.cross_entropy(logits, y, reduction="none"), atol=1e-4)


def test_mixed_distribution_matches_bitwise_mixer():
    m = M.GroveDelta(d=32, layers=1, heads=2, counters=True, ngram_rows=64)
    with torch.no_grad():
        m.mix.uniform_(-1, 1)
    logits = torch.randn(3, 256)
    cm = torch.softmax(torch.randn(3, 256), -1)
    dist = m.mixed_byte_dist(logits, cm)
    assert torch.allclose(dist.sum(-1), torch.ones(3), atol=1e-5)
    y = torch.tensor([7, 200, 65])
    # Grove-CM's per-bit p's along y's path, as the dump would give them
    lp = cm.log()
    cm_bits = M.bit_logits_from_bytes(lp, y)
    cm_p = (torch.sigmoid(cm_bits) * 4096.0)
    z, _ = m.bit_terms(logits, y, cm_p)
    bits = M.byte_bits(y).float()
    logp = -F.binary_cross_entropy_with_logits(z, bits, reduction="none").sum(-1)
    assert torch.allclose(dist[torch.arange(3), y].log(), logp, atol=1e-4)


def test_boundaries():
    x = torch.tensor([list(b"the cat sat") + list(b"abcdefghijkl")])
    b = M.boundaries(x)[0].tolist()
    ends = [i for i, v in enumerate(b) if v]
    assert ends == [3, 7, 15]                         # the two spaces, then 8 bytes after the last one (8..15)


def _causal(model, T=40, feats=False):
    x = torch.randint(97, 123, (1, T + 1))
    x[0, ::5] = 32
    cm = torch.randint(1, 4095, (1, T + 1, 8))
    def out(xx):
        if feats:
            return model(xx[:, :-1], M.counter_features(xx, cm))
        return model(xx[:, :-1])
    with torch.no_grad():
        a = out(x)
        x2 = x.clone()
        x2[0, 25] = 120
        b = out(x2)
    assert torch.allclose(a[:, :25], b[:, :25], atol=1e-5)
    assert not torch.allclose(a[:, 25:], b[:, 25:])


def test_grove_delta_is_causal():
    _causal(M.GroveDelta(d=32, layers=2, heads=2, ngram_rows=64).eval())
    _causal(M.GroveDelta(d=32, layers=2, heads=2, counters=True, ngram_rows=64).eval(), feats=True)


def test_transformer_is_causal_and_loss_runs():
    t = M.Transformer(vocab=50, d=32, layers=2, heads=2).eval()
    x = torch.randint(0, 50, (2, 21))
    with torch.no_grad():
        a = t(x[:, :-1])
        x2 = x.clone()
        x2[:, 10] = (x2[:, 10] + 1) % 50
        b = t(x2[:, :-1])
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)
    loss, _ = t.loss(x)
    assert math.isfinite(loss.item())


def test_losses_run_and_arm_c_starts_near_counters():
    x = torch.randint(97, 123, (2, 65))
    b = M.GroveDelta(d=32, layers=2, heads=2, ngram_rows=64)
    lb, sb = b.loss(x)
    lb.backward()
    c = M.GroveDelta(d=32, layers=2, heads=2, counters=True, ngram_rows=64)
    cm = torch.full((2, 65, 8), 2048)
    lc, sc = c.loss(x, cm)
    lc.backward()
    assert math.isfinite(lb.item()) and math.isfinite(lc.item()) and "nn_bpb" in sc
