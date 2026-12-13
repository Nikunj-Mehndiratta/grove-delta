"""Tests for gpt2/par.py (SIM_PAR): identity at initialisation, causality, and the 16M size fit.
    python -m pytest gpt2/test_par.py -q        (from gdelta/)"""
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GD = os.path.dirname(HERE)
sys.path.insert(0, GD)

from gpt2.par import ParallelStage  # noqa: E402


def test_identity_then_causal():
    torch.manual_seed(0)
    st = ParallelStage(32, 2, 6).eval()
    x = torch.randn(2, 40, 32)
    with torch.no_grad():
        assert (st(x) - x).abs().max() == 0                       # starts as a pass-through
        for b in st.branches:
            torch.nn.init.normal_(b.o.weight, std=0.2)
            torch.nn.init.normal_(b.mlp.w2.weight, std=0.2)
        y = x.clone()
        y[:, 25:] += 1.0
        a, c = st(x), st(y)
        assert (a[:, :25] - c[:, :25]).abs().max() < 1e-5        # patches only see earlier patches
        assert (a - x).abs().max() > 1e-3


def test_fits_16m(tmp_path):
    env = dict(os.environ, PYTHONPATH=GD, GPT2_SIZE="16m", SIM_SOURCE="owt", SIM_TOKENIZER="gpt2", SIM_WIN="1024",
               SIM_MATCH="total", SIM_D="256", SIM_A_HEADS="4", SIM_B_HEADS="2", SIM_NGRAM_K="4", SIM_NGRAM_MODE="cat",
               SIM_B_LAYERS="4", SIM_FIT_ROWS="1", SIM_NGRAM_DIM="128", SIM_POS="1", SIM_FB="1", SIM_PAR="6",
               SIM_VOCAB="50257", SIM_DIR=str(tmp_path))
    env.pop("SIM_GEO", None)
    code = ("from gpt2 import sim; a = sim.make('A'); u = sim.make('U'); t = lambda n: sum(p.numel() for p in "
            "n.parameters()); print(t(a), t(u), u.ngram.rows, len(u.blocks), len(u.blocks[-1].branches))")
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=GD, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    a, u, rows, nb, nbr = map(int, out.stdout.split())
    assert u <= a and rows > 1000 and nb == 5 and nbr == 6
    print(out.stdout)
