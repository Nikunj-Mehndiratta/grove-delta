"""Tests for gpt2/ultrafast.py's Ultrafast+ switches: causality, identity at initialisation, and the 16M size match.
    python -m pytest gpt2/test_ultrafast_plus.py -q        (from gdelta/)"""
import importlib
import os
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GD = os.path.dirname(HERE)
sys.path.insert(0, GD)


def fresh_ultrafast(pos, fb):
    os.environ["SIM_POS"], os.environ["SIM_FB"] = ("1" if pos else ""), ("1" if fb else "")
    import gpt2.ultrafast as U
    return importlib.reload(U)


def text(B=2, T=160):
    s = (b"The cat sat on the mat. The cat sat on the hat!\nA dog ran far, far away from the cat. ") * 4
    x = torch.tensor(list(s[: B * T]), dtype=torch.long).view(B, T)
    x[1] = x[1].roll(11)
    return x


@pytest.mark.parametrize("pos,fb", [(True, False), (False, True), (True, True)])
def test_causal(pos, fb):
    U = fresh_ultrafast(pos, fb)
    torch.manual_seed(0)
    net = U.GroveDeltaRecallUFPlus(d=32, layers=2, heads=2, ngram_rows=512).eval()
    for p in net.parameters():                                   # make every new part matter
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.2)
    x = text()
    y = x.clone()
    y[:, 90:] = (y[:, 90:] * 7 + 3) % 256                         # change everything from position 90 on
    with torch.no_grad():
        a, b = net(x), net(y)
    assert (a[:, :90] - b[:, :90]).abs().max() < 1e-5             # earlier predictions do not see later bytes
    assert (a[:, 90:] - b[:, 90:]).abs().max() > 1e-3


def test_identity_at_init():
    U = fresh_ultrafast(True, True)
    torch.manual_seed(1)
    plus = U.GroveDeltaRecallUFPlus(d=32, layers=2, heads=2, ngram_rows=512).eval()
    base = U.GroveDeltaRecallUF(d=32, layers=2, heads=2, ngram_rows=512).eval()
    base.load_state_dict({k: v for k, v in plus.state_dict().items() if k in base.state_dict()})
    x = text()
    with torch.no_grad():
        assert (plus(x) - base(x)).abs().max() < 1e-5


def test_patch_offsets():
    U = fresh_ultrafast(False, False)
    bnd = torch.tensor([[0, 0, 1, 0, 1, 1, 0, 0]], dtype=torch.bool)
    assert U.patch_offsets(bnd).tolist() == [[0, 1, 2, 0, 1, 0, 0, 1]]


SIZE_ENV = dict(SIM_SOURCE="owt", SIM_TOKENIZER="gpt2", SIM_WIN="1024", SIM_MATCH="total", SIM_D="256", SIM_A_HEADS="4",
                SIM_B_HEADS="2", SIM_NGRAM_K="4", SIM_NGRAM_MODE="cat", SIM_VOCAB="50257")


@pytest.mark.parametrize("extra", [{}, {"SIM_B_LAYERS": "4", "SIM_FIT_ROWS": "1"}, {"SIM_B_LAYERS": "2", "SIM_NGRAM_DIM": "128"},
                                   {"SIM_B_LAYERS": "2", "SIM_POS": "1", "SIM_FB": "1"}])
def test_16m_variants_fit_gpt2(extra, tmp_path):
    code = ("from gpt2 import sim; a = sim.make('A'); u = sim.make('U'); t = lambda n: sum(p.numel() for p in n.parameters());"
            "print(t(a), t(u), len(u.blocks), u.ngram.rows)")
    env = dict(os.environ, PYTHONPATH=GD, SIM_DIR=str(tmp_path), **SIZE_ENV, **extra)
    env.pop("SIM_POS", None) if "SIM_POS" not in extra else None
    env.pop("SIM_FB", None) if "SIM_FB" not in extra else None
    out = subprocess.run([sys.executable, "-c", code], cwd=GD, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    ta, tu, L, rows = map(int, out.stdout.split())
    # under GPT-2's total; the fitted variants fill it (plain arm U stops at the last whole block: ~95%)
    assert tu <= ta and tu > (0.99 if extra else 0.94) * ta, (ta, tu)
    if "SIM_B_LAYERS" in extra:
        assert L == int(extra["SIM_B_LAYERS"])
    print(extra, ta, tu, L, rows)
