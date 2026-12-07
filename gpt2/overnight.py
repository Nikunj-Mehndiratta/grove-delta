"""
overnight.py - screen the gpt2/improve.py ideas on the CPU sim, combine the ones that help, and check the combination
over more seeds and a longer run. Writes gpt2/sim_v3/overnight_results.md as it goes (safe to read mid-run).

Baseline: the current best Grove, arm K (recall layer) + 4 concatenated hashed tables, lr 4e-3, d=128, matched to
GPT-2's total parameters (tables counted), clean enwik8, 8K BPE, 600 steps of 16 x 256-token windows.

  phase 1  one change at a time, seed 0: DeltaProduct core, multi-byte prediction, table optimiser, Muon, one wider
           state head; plus GPT-2 (arm A) at the same learning rate as the reference
  phase 2  every change that beat the baseline by >= 0.01 bpb, together ("combo"): seeds 0-2; baseline seeds 1-2
  phase 3  longer (1,000 steps, about one pass over the training text, so no repeats), seed 0: GPT-2, baseline, combo - do the gains last?

    python -m gpt2.overnight          (from gdelta/, PYTHONPATH=.)
"""
from __future__ import annotations

import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

GD = Path(__file__).resolve().parents[1]
OUT = GD / "gpt2" / "sim_v3"
REPORT = OUT / "overnight_results.md"
SLOTS, THREADS = 3, 4
BASE_ENV = dict(SIM_DIR=str(OUT), SIM_STEPS="600", SIM_NGRAM_K="4", SIM_NGRAM_MODE="cat", SIM_LR="4e-3")
IDEAS = {                                     # name -> (switches, what it is)
    "dprod": ({"SIM_DPROD": "2"}, "DeltaProduct core: 2 delta-rule writes per patch"),
    "mtp": ({"SIM_MTP": "0.5"}, "multi-byte prediction (byte t+2, weight 0.5, training only)"),
    "tables": ({"SIM_TABLE_WD": "0", "SIM_TABLE_LR": "3"}, "tables: no weight decay, 3x learning rate"),
    "muon": ({"SIM_MUON": "0.02"}, "Muon for hidden matrices (lr 0.02)"),
    "heads1": ({"SIM_B_HEADS": "1"}, "one 128x128 state per block instead of two 64x64"),
}
WIN_MARGIN = 0.01
log_lines: list[str] = []


def note(s=""):
    log_lines.append(s)
    print(s, flush=True)


def run(name, arm="K", seed=0, extra=None, steps=None):
    """One sim run; returns its results dict (reuses a finished results file)."""
    res = OUT / f"{arm}_{name}_s{seed}.json"
    if res.exists():
        return json.loads(res.read_text())
    env = dict(os.environ, PYTHONPATH=str(GD), **BASE_ENV, **(extra or {}))
    if steps:
        env["SIM_STEPS"] = str(steps)
    t0 = time.time()
    with open(OUT / f"log_{arm}_{name}_s{seed}.txt", "w") as f:
        p = subprocess.run([sys.executable, "-m", "gpt2.sim", "run", "--arm", arm, "--seed", str(seed),
                            "--tag", f"_{name}", "--threads", str(THREADS)], cwd=GD, env=env, stdout=f,
                           stderr=subprocess.STDOUT)
    if p.returncode != 0 or not res.exists():
        note(f"- **{arm}_{name} s{seed} failed** (exit {p.returncode}); see log_{arm}_{name}_s{seed}.txt")
        return None
    r = json.loads(res.read_text())
    note(f"- done {arm}_{name} s{seed}: {r['test_bpb']:.4f} bpb, {r['total_params']:,} params, "
         f"{(time.time() - t0) / 60:.0f} min")
    return r


def batch(jobs):
    with ThreadPoolExecutor(SLOTS) as ex:
        return list(ex.map(lambda j: run(**j), jobs))


def gap_row(c, base):
    n = len(base)
    sm = lambda v, i: float(np.mean(v[max(0, i - 19): i + 1]))           # noqa: E731
    return " / ".join(f"{sm(c, int(n * f) - 1) - sm(base, int(n * f) - 1):+.3f}" for f in (0.1, 0.25, 0.5, 0.75, 1.0))


def write(tables):
    REPORT.write_text("# Overnight Grove improvement screen (CPU sim)\n\n" + __doc__.split("\n\n", 1)[1].split("    python")[0]
                      + "\n" + "\n\n".join(tables) + "\n\n## Log\n\n" + "\n".join(log_lines) + "\n", encoding="utf-8")


def main():
    t_start = time.time()
    tables = []
    note(f"started {time.strftime('%Y-%m-%d %H:%M')}")
    # phase 1
    jobs = [dict(name="base")] + [dict(name=k, extra=v[0]) for k, v in IDEAS.items()] + [dict(name="gpt2", arm="A")]
    r1 = dict(zip([j["name"] for j in jobs], batch(jobs)))
    base = r1["base"]
    if base is None:
        note("baseline failed; stopping")
        write(tables)
        return
    rows = ["## Phase 1: one change at a time (seed 0, 600 steps)", "",
            "| Arm | Change | Params | Held-out bpb | vs baseline | Paired train gap to baseline at 10/25/50/75/100% |",
            "|---|---|---|---|---|---|"]
    winners = []
    for name, r in r1.items():
        if r is None:
            rows.append(f"| {name} | failed | | | | |")
            continue
        what = "current best Grove (K + 4 concat tables)" if name == "base" else \
            "GPT-2 (arm A), same lr" if name == "gpt2" else IDEAS[name][1]
        d = r["test_bpb"] - base["test_bpb"]
        gaps = "" if name in ("base",) or r["arm"].startswith("A") else gap_row(r["train_curve"], base["train_curve"])
        rows.append(f"| {name} | {what} | {r['total_params']:,} | {r['test_bpb']:.4f} | {d:+.4f} | {gaps} |")
        if name in IDEAS and d <= -WIN_MARGIN:
            winners.append(name)
    tables.append("\n".join(rows))
    note(f"phase 1 winners (>= {WIN_MARGIN} bpb better): {winners or 'none'}")
    write(tables)
    if not winners:                                     # still take the single best idea forward if it helps at all
        best = min((n for n in IDEAS if r1.get(n)), key=lambda n: r1[n]["test_bpb"], default=None)
        if best and r1[best]["test_bpb"] < base["test_bpb"]:
            winners = [best]
            note(f"no clear winner; taking the best single idea forward: {best}")
    if not winners:
        note("nothing beat the baseline; stopping after phase 1")
        write(tables)
        return
    combo_env = {}
    for w in winners:
        combo_env.update(IDEAS[w][0])
    # phase 2
    jobs = [dict(name="combo", seed=s, extra=combo_env) for s in (0, 1, 2)] + [dict(name="base", seed=s) for s in (1, 2)]
    if len(winners) == 1:
        jobs = [dict(name=winners[0], seed=s, extra=combo_env) for s in (1, 2)] + [dict(name="base", seed=s) for s in (1, 2)]
    batch(jobs)
    cname = "combo" if len(winners) > 1 else winners[0]
    get = lambda n, s: json.loads((OUT / f"K_{n}_s{s}.json").read_text()) if (OUT / f"K_{n}_s{s}.json").exists() else None  # noqa: E731
    B = [r for r in (get("base", s) for s in (0, 1, 2)) if r]
    C = [r for r in (get(cname, s) for s in (0, 1, 2)) if r]
    vb, vc = np.array([r["test_bpb"] for r in B]), np.array([r["test_bpb"] for r in C])
    sd = lambda v: v.std(ddof=1) if len(v) > 1 else float("nan")          # noqa: E731
    paired = [c["test_bpb"] - b["test_bpb"] for b, c in zip(B, C)]
    tables.append("\n".join([
        f"## Phase 2: {' + '.join(winners)} together, over seeds", "",
        "| Arm | Seeds | Params | Held-out bpb (mean ± sd) | vs baseline |", "|---|---|---|---|---|",
        f"| baseline | {len(vb)} | {B[0]['total_params']:,} | {vb.mean():.4f} ± {sd(vb):.4f} | 0 |",
        f"| {cname} | {len(vc)} | {C[0]['total_params']:,} | {vc.mean():.4f} ± {sd(vc):.4f} | {vc.mean() - vb.mean():+.4f} |",
        "", f"Per-seed paired differences ({cname} − baseline): " + ", ".join(f"{p:+.4f}" for p in paired)]))
    write(tables)
    # phase 3
    L = 1000
    batch([dict(name="gpt2_long", arm="A", steps=L), dict(name="base_long", steps=L),
           dict(name=f"{cname}_long", extra=combo_env, steps=L)])
    ga = json.loads((OUT / "A_gpt2_long_s0.json").read_text()) if (OUT / "A_gpt2_long_s0.json").exists() else None
    gb, gc = get("base_long", 0), get(f"{cname}_long", 0)
    rows = [f"## Phase 3: {L} steps (one pass over the training text), seed 0", "", "| Arm | Params | Held-out bpb | vs GPT-2 | vs baseline |",
            "|---|---|---|---|---|"]
    for lab, r in (("GPT-2", ga), ("baseline Grove", gb), (cname, gc)):
        if not r:
            rows.append(f"| {lab} | failed | | | |")
            continue
        vs_a = f"{r['test_bpb'] - ga['test_bpb']:+.4f}" if ga else ""
        vs_b = f"{r['test_bpb'] - gb['test_bpb']:+.4f}" if gb else ""
        rows.append(f"| {lab} | {r['total_params']:,} | {r['test_bpb']:.4f} | {vs_a} | {vs_b} |")
    if gb and gc:
        rows += ["", f"Paired training gap {cname} − baseline at 10/25/50/75/100%: {gap_row(gc['train_curve'], gb['train_curve'])}"]
    tables.append("\n".join(rows))
    note(f"finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t_start) / 3600:.1f} h)")
    write(tables)


if __name__ == "__main__":
    main()
