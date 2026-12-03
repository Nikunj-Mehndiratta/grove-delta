"""
sim_scaling_plot.py - the measured sim scaling sweep (colab_sim_scaling.ipynb, Colab T4, 2026-12-03), one seed per
point: held-out bits per byte on clean enwik8 prose vs total parameters (lookup tables included), with a power-law
fit per model and a rough extension to 1B (dashed).

    python gdelta/gpt2/sim_scaling_plot.py   -> gdelta/gpt2/sim_scaling.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = {   # (total parameters, held-out bpb) at widths d = 64, 128, 192, 256
    "GPT-2": [(737_856, 2.7473), (1_868_928, 2.3193), (3_393_216, 2.0881), (5_310_720, 1.9370)],
    "Grove, 1 table per order": [(712_200, 2.9115), (1_719_440, 2.3147), (2_948_376, 2.0861), (4_521_888, 1.9561)],
    "Grove, 4 concatenated tables": [(712_200, 2.7877), (1_719_440, 2.2102), (2_948_376, 2.0129), (4_521_888, 1.9017)],
}
COLOR = {"GPT-2": "#257de0", "Grove, 1 table per order": "#f47230", "Grove, 4 concatenated tables": "#00b894"}
STYLE = {"GPT-2": "-", "Grove, 1 table per order": "--", "Grove, 4 concatenated tables": "-"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
fig.patch.set_facecolor("white")
xs = np.logspace(np.log10(6e5), 9, 200)
fits = {}
for name, pts in DATA.items():
    n, y = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts])
    s, c = np.polyfit(np.log(n), np.log(y), 1)
    fits[name] = (s, c)
    ax.plot(xs, np.exp(c) * xs ** s, ":", color=COLOR[name], lw=1.2, alpha=0.7)
    ax.plot(n, y, STYLE[name], marker="o", ms=7, mec="white", mew=1.5, color=COLOR[name], lw=2,
            label=f"{name}  (bpb ∝ N^{s:.3f})")
ax.axvspan(6.5e5, 5.5e6, color="#888", alpha=0.07, zorder=0)
ax.annotate("measured\n(0.7M-5.3M)", (1.9e6, 1.1), ha="center", fontsize=8, color=MUTED)
OFF = {"GPT-2": 0, "Grove, 1 table per order": 7, "Grove, 4 concatenated tables": -7}
for name, (s, c) in fits.items():
    y1 = np.exp(c) * 1e9 ** s
    ax.annotate(f"{y1:.2f}", (1e9, y1), xytext=(5, OFF[name]), textcoords="offset points", va="center", fontsize=8,
                color=COLOR[name] if False else INK)
ax.set_xscale("log")
ax.set_xticks([1e6, 1e7, 1e8, 1e9])
ax.set_xticklabels(["1M", "10M", "100M", "1B"])
ax.set_xlim(5.5e5, 1.6e9)
ax.set_ylim(0.5, 3.1)
ax.set_xlabel("total parameters (lookup tables included)", color=INK)
ax.set_ylabel("held-out bits per byte (lower is better)", color=INK)
ax.set_title("Sim scaling: GPT-2 vs Grove-Delta (measured in the sim; dotted = rough extrapolation)",
             color=INK, fontsize=10.5, loc="left", pad=10)
ax.grid(True, axis="y", color=GRID, lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#bdbdbd")
ax.tick_params(colors=MUTED, labelsize=8.5)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
fig.text(0.01, 0.01, "Sim: clean enwik8 prose, matched total parameters, ~1.25 tokens/parameter, one seed per point "
         "(spread ~0.002-0.01).\nNot yet calibrated against the GPU runs; the 1B values are a rough extrapolation.",
         fontsize=7, color=MUTED)
plt.tight_layout(rect=(0, 0.05, 0.95, 1))
out = Path(__file__).with_name("sim_scaling.png")
plt.savefig(out, facecolor="white")
for name, (s, c) in fits.items():
    print(f"{name:30} slope {s:+.3f}   124M {np.exp(c) * 124e6 ** s:.3f}   1B {np.exp(c) * 1e9 ** s:.3f}")
print("wrote", out)
