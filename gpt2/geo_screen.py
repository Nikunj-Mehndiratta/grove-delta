"""
geo_screen.py - CPU screen (2026-12-13) of two additions to ultrafast+ Grove, at the 16M fair shapes:

  geo   gpt2/geo.py: learned 3D maps read when the hashed tables are unclear (SIM_GEO=1)
  par6  gpt2/par.py: a stage of 6 side-by-side delta-rule blocks on top of the 4 stacked ones (SIM_PAR=6)
  both  geo + par6

against the same model without them (base = the fair test's ultrafast+ settings: 4 blocks, 128-wide cells, position,
feedback, Muon + table optimiser). Every variant is refitted to the same total (GPT-2's 16M with a 50,257 vocabulary),
so the additions come out of the hash-table rows. Clean enwik8 (gpt2/sim_v3), 16 x 256-token windows, lr 4e-3,
seed 0. Writes gpt2/sim_v3/geo_screen.md as it goes.

    python -m gpt2.geo_screen [--steps 600]         (from gdelta/)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GD = Path(__file__).resolve().parents[1]
OUT = GD / "gpt2" / "sim_v3"
REPORT = OUT / "geo_screen.md"
BASE = dict(SIM_DIR=str(OUT), SIM_SIZE_VOCAB="50257", SIM_D="256", SIM_A_HEADS="4", SIM_B_HEADS="2",
            SIM_NGRAM_K="4", SIM_NGRAM_MODE="cat", SIM_LR="4e-3", SIM_MUON_REL="5", SIM_TABLE_WD="0",
            SIM_TABLE_LR="3", SIM_B_LAYERS="4", SIM_FIT_ROWS="1", SIM_NGRAM_DIM="128", SIM_POS="1", SIM_FB="1")
VARIANTS = {"base": {}, "geo": {"SIM_GEO": "1"}, "par6": {"SIM_PAR": "6"}, "both": {"SIM_GEO": "1", "SIM_PAR": "6"}}
lines: list[str] = []


def note(s):
    lines.append(s)
    print(s, flush=True)
    REPORT.write_text("# Geometry + parallel-stage screen (CPU)\n\n" + __doc__.split("\n\n", 1)[1].split("    python")[0]
                      + "\n" + "\n".join(lines) + "\n", encoding="utf-8")


def run(name, steps, threads):
    res = OUT / f"U_geo_{name}_s0.json"
    if res.exists():
        return json.loads(res.read_text())
    env = dict(os.environ, PYTHONPATH=str(GD), SIM_STEPS=str(steps), **BASE, **VARIANTS[name])
    for k in ("SIM_GEO", "SIM_PAR"):
        if k not in VARIANTS[name]:
            env.pop(k, None)
    t0 = time.time()
    with open(OUT / f"log_geo_{name}.txt", "w") as f:
        p = subprocess.run([sys.executable, "-m", "gpt2.sim", "run", "--arm", "U", "--seed", "0", "--tag", f"_geo_{name}",
                            "--threads", str(threads)], cwd=GD, env=env, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0 or not res.exists():
        note(f"- **{name} failed** (exit {p.returncode}); see sim_v3/log_geo_{name}.txt")
        return None
    r = json.loads(res.read_text())
    note(f"- done {name}: {r['test_bpb']:.4f} bpb, {r['total_params']:,} params, {(time.time() - t0) / 60:.0f} min")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    note(f"started {time.strftime('%Y-%m-%d %H:%M')}, {a.steps} steps, {a.slots} runs at a time x {a.threads} threads\n")
    with ThreadPoolExecutor(a.slots) as ex:
        res = dict(zip(VARIANTS, ex.map(lambda n: run(n, a.steps, a.threads), VARIANTS)))
    b = res.get("base")
    note("\n| Variant | Held-out bpb | vs base | Total params |\n|---|---|---|---|")
    for n, r in res.items():
        if r:
            d = f"{r['test_bpb'] - b['test_bpb']:+.4f}" if b else ""
            note(f"| {n} | {r['test_bpb']:.4f} | {d} | {r['total_params']:,} |")


if __name__ == "__main__":
    main()
