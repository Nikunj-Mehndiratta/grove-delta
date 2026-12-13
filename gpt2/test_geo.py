"""Tests for gpt2/geo.py (SIM_GEO): identity at initialisation, causality, no peeking at a window's own crowding
statistics, gradients reach the maps, and the 16M size fit.
    python -m pytest gpt2/test_geo.py -q        (from gdelta/)"""
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GD = os.path.dirname(HERE)
sys.path.insert(0, GD)

from gdelta import model as M  # noqa: E402
from gpt2 import geo  # noqa: E402
from gpt2.multihash import MultiHashNgram  # noqa: E402


def text(B=2, T=160):
    s = (b"The cat sat on the mat. The cat sat on the hat!\nA dog ran far, far away from the cat. ") * 4
    x = torch.tensor(list(s[: B * T]), dtype=torch.long).view(B, T)
    x[1] = x[1].roll(11)
    return x


def wrapped(rows=64, seed=0):
    torch.manual_seed(seed)
    base = MultiHashNgram((3, 4, 5, 6), rows=rows, dim=32, out=48, k=4, mode="cat")
    return base, geo.GeoNgram(base, d=48, heads=2, side=6, cell=8)


def test_identity_at_init():
    base, g = wrapped()
    x = text()
    with torch.no_grad():
        assert (g(x) - base(x)).abs().max() == 0


def test_causal_and_used():
    base, g = wrapped()
    g.train()
    for _ in range(3):                                   # some crowding statistics
        g(text())
    for p in (g.geo_gate.weight, g.geo_gate.bias, g.geo_out.weight):
        torch.nn.init.normal_(p, std=0.5)
    g.eval()
    x = text()
    y = x.clone()
    y[:, 90:] = (y[:, 90:] * 7 + 3) % 256
    with torch.no_grad():
        a, b = g(x), g(y)
        assert (a[:, :90] - b[:, :90]).abs().max() < 1e-5          # earlier positions never see later bytes
        assert (a - base(x)).abs().max() > 1e-3                    # the map now matters
    assert g.crowd.max() > 0                                       # tiny tables: rows are shared


def test_reads_before_update():
    """In training, a window's output must not depend on the statistics that window itself writes."""
    _, g = wrapped()
    torch.nn.init.normal_(g.geo_gate.weight, std=1.0)
    torch.nn.init.normal_(g.geo_out.weight, std=0.5)
    g.train()
    x = text()
    snap = (g.fp.clone(), g.crowd.clone())
    with torch.no_grad():
        a = g(x)
        g.fp.copy_(snap[0]); g.crowd.copy_(snap[1])
        g.eval()
        b = g(x)
    assert (a - b).abs().max() < 1e-6


def test_gradients_reach_maps():
    _, g = wrapped()
    torch.nn.init.normal_(g.geo_out.weight, std=0.5)
    g.train()
    g(text()).pow(2).mean().backward()
    assert g.grids[0].weight.grad.abs().sum() > 0
    assert g.geo_place.weight.grad.abs().sum() > 0                 # placement is learned through the blend
    assert g.geo_byte.weight.grad.abs().sum() > 0


def test_extra_params_matches():
    _, g = wrapped()
    n_new = sum(p.numel() for n, p in g.named_parameters() if not n.startswith("base."))
    old = (geo.H, geo.G, geo.C, geo.W)
    geo.H, geo.G, geo.C, geo.W = 2, 6, 8, 6
    try:
        assert geo.extra_params(48) == n_new
    finally:
        geo.H, geo.G, geo.C, geo.W = old


def test_fits_16m(tmp_path):
    """sim.make at the fair test's 16M shapes with SIM_GEO=1: total parameters never above GPT-2's."""
    env = dict(os.environ, PYTHONPATH=GD, GPT2_SIZE="16m", SIM_SOURCE="owt", SIM_TOKENIZER="gpt2", SIM_WIN="1024",
               SIM_MATCH="total", SIM_D="256", SIM_A_HEADS="4", SIM_B_HEADS="2", SIM_NGRAM_K="4", SIM_NGRAM_MODE="cat",
               SIM_B_LAYERS="4", SIM_FIT_ROWS="1", SIM_NGRAM_DIM="128", SIM_POS="1", SIM_FB="1", SIM_GEO="1",
               SIM_VOCAB="50257", SIM_DIR=str(tmp_path))
    code = ("from gpt2 import sim; a = sim.make('A'); u = sim.make('U'); t = lambda n: sum(p.numel() for p in "
            "n.parameters()); print(t(a), t(u), u.ngram.rows, type(u.ngram).__name__)")
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=GD, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    a, u, rows, cls = out.stdout.split()
    assert cls == "GeoNgram" and int(u) <= int(a) and int(rows) > 1000
    print(out.stdout)
