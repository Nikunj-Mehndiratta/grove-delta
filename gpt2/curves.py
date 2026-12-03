"""
curves.py - learning-curve prediction for the ladder runs, backtested on the curves we have measured.

Model (Tissue et al. 2024, "Scaling Law with Learning Rate Annealing", arXiv:2408.11029): the loss after step s of a
run with learning-rate schedule lr_1..lr_s is

    L(s) = L0 + A * S1(s)^(-alpha) - C * S2(s)
    S1(s) = sum_{i<=s} lr_i / lr_max                                 (forward area: how far training has gone)
    S2(s) = sum_{i<=s} sum_{k<=i} (lr_{k-1} - lr_k) / lr_max * lam^(i-k)   (annealing area: the extra drop as lr decays)

4 parameters per arm; the schedule is the pipeline's (warmup min(700, steps/10), cosine 6e-4 -> 6e-5). Fitting it on
the first part of a curve predicts the rest, including the final drop from the cosine decay.

Backtest: for each measured arm, fit on the points up to 25 / 40 / 60 % of the run, predict the last logged steps, and
compare with what the run measured (mean of the last 3 logged points, since a single logged batch is noisy by about
+-0.01). Also: the "shape transfer" method, which takes alpha and C/A from GPT-2's full curve at the same size and fits
only L0 and A on the early part of the other arm's curve.

    python -m gpt2.curves            (from gdelta/; numbers are train bpb on single logged batches)
"""
from __future__ import annotations

import json, math, sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

LR, MIN_LR, STEPS = 6e-4, 6e-5, 1017
MIN_STEP = 150          # fits use steps >= 150 (after warmup's fast phase); L0 is bounded to 0.8-1.6 bpb

# train bpb on the logged batches (Kaggle notebooks 57444379ed and 5a6256f502; results_ladder_session2.md)
CURVES = {
    "A_16m": {50: 2.7800, 120: 2.1534, 190: 1.9852, 260: 1.9104, 340: 1.8504, 410: 1.8032, 480: 1.7831, 550: 1.7496,
              630: 1.7204, 700: 1.6943, 770: 1.6879, 840: 1.6541, 920: 1.6487, 990: 1.6351},
    "A_30m": {80: 2.2018, 130: 2.0434, 180: 1.9435, 240: 1.8756, 290: 1.8425, 350: 1.7762, 400: 1.7355, 450: 1.7173,
              510: 1.6404, 560: 1.6253, 610: 1.6108, 670: 1.5981, 720: 1.5698, 770: 1.5715, 830: 1.5522, 880: 1.5471,
              920: 1.5235},
    "B_30m": {50: 4.2347, 100: 3.1120, 150: 2.3942, 200: 2.1549, 250: 2.0868, 300: 2.0157, 350: 1.9596, 400: 1.9213,
              450: 1.9023, 500: 1.8614, 550: 1.8344, 580: 1.8183, 600: 1.8258, 620: 1.7927, 640: 1.7852, 660: 1.8038,
              680: 1.7850, 700: 1.7782, 720: 1.7695, 740: 1.7785, 760: 1.7719, 780: 1.7641, 800: 1.7702, 820: 1.7621,
              840: 1.7408, 860: 1.7481, 880: 1.7610, 900: 1.7284, 920: 1.7353, 940: 1.7263, 960: 1.7352, 980: 1.7495,
              1000: 1.7371, 1010: 1.7409},
    "G_30m": {60: 3.9267, 110: 2.9167, 160: 2.3340, 210: 2.1543, 260: 2.0457, 310: 1.9873, 360: 1.9355, 410: 1.8949,
              460: 1.8569, 510: 1.8324, 560: 1.8199, 610: 1.8072, 660: 1.8041, 710: 1.7683, 760: 1.7723, 810: 1.7626,
              860: 1.7486, 910: 1.7527, 960: 1.7356, 990: 1.7203},
}
FINAL_VAL = {"A_16m": 1.6547, "B_30m": 1.7442, "G_30m": 1.7451}      # OWT validation bpb after training


def schedule(steps=STEPS):
    wu = min(700, max(1, steps // 10))
    lr = np.array([LR * (i + 1) / (wu + 1) if i < wu else
                   MIN_LR + 0.5 * (1 + math.cos(math.pi * (i - wu) / max(1, steps - wu))) * (LR - MIN_LR)
                   for i in range(steps + 1)])
    return lr / LR


def areas(steps=STEPS, lam=0.999):
    lr = schedule(steps)
    s1 = np.cumsum(lr)
    drop = np.r_[0.0, np.maximum(0.0, lr[:-1] - lr[1:])]          # warmup increases count as no annealing
    m, s2 = 0.0, np.zeros_like(lr)
    acc = 0.0
    for i, d in enumerate(drop):
        m = lam * m + d
        acc += m
        s2[i] = acc
    return s1, s2


S1, S2 = areas()


def law(step, L0, A, alpha, C):
    i = np.asarray(step, dtype=int) - 1
    return L0 + A * S1[i] ** (-alpha) - C * S2[i]


def fit(points, fixed=None):
    """points {step: bpb}. fixed: (alpha, c_over_a) to fit only L0 and A (shape transfer)."""
    x = np.array(sorted(points), dtype=float)
    y = np.array([points[int(s)] for s in x])
    w = x >= MIN_STEP                                               # the early fast phase is not in the law
    x, y = x[w], y[w]
    if fixed:
        alpha, ca = fixed
        f = lambda s, L0, A: law(s, L0, A, alpha, ca * A)           # noqa: E731
        p, _ = curve_fit(f, x, y, p0=[1.5, 5.0], maxfev=20000)
        return (p[0], p[1], alpha, ca * p[1])
    p, _ = curve_fit(law, x, y, p0=[1.2, 2.0, 0.5, 1e-3], bounds=([0.8, 0, 0.1, 0], [1.6, 50, 2, 1]), maxfev=40000)
    return tuple(p)


def target(points, k=3):
    last = sorted(points)[-k:]
    return float(np.mean([points[s] for s in last])), last


def main():
    out = {"model": "Tissue et al. 2024, L = L0 + A*S1^-alpha - C*S2", "full_fit": {}, "backtest": [],
           "shape_transfer": []}
    for name, pts in CURVES.items():
        p = fit(pts)
        res = np.array([pts[s] - law(s, *p) for s in sorted(pts) if s >= MIN_STEP])
        out["full_fit"][name] = {"L0": p[0], "A": p[1], "alpha": p[2], "C": p[3], "residual_sd": float(res.std()),
                                 "predicted_step_1017": float(law(STEPS, *p))}
    print("Full-curve fits (residual sd = scatter of single logged batches around the fitted curve):")
    for name, f in out["full_fit"].items():
        print(f"  {name}: L0 {f['L0']:.3f}  alpha {f['alpha']:.2f}  residual sd {f['residual_sd']:.4f}  "
              f"predicted bpb at step 1017 {f['predicted_step_1017']:.4f}")
    print("\nBacktest: fit on the first part of each curve, predict the mean of its last 3 logged points")
    print(f"  {'arm':6} {'fit on':>8} {'points':>6} {'predicted':>9} {'measured':>9} {'error':>7}")
    for name, pts in CURVES.items():
        meas, last = target(pts)
        steps = max(pts)
        for frac in (0.25, 0.4, 0.6):
            part = {s: v for s, v in pts.items() if s <= frac * STEPS}
            if len([s for s in part if s >= MIN_STEP]) < 4:
                continue
            try:
                p = fit(part)
            except Exception as e:                                   # noqa: BLE001
                print(f"  {name:6} {frac:>7.0%} fit failed: {e}")
                continue
            pred = float(np.mean([law(s, *p) for s in last]))
            out["backtest"].append({"arm": name, "fit_fraction": frac, "points": len(part), "predicted": pred,
                                    "measured": meas, "error": pred - meas})
            print(f"  {name:6} {frac:>8.0%} {len(part):>6} {pred:9.4f} {meas:9.4f} {pred - meas:+7.4f}")
    print("\nShape transfer: alpha and C/A from GPT-2's full curve at 30M, only L0 and A fitted on the early arm")
    a = out["full_fit"]["A_30m"]
    shape = (a["alpha"], a["C"] / a["A"])
    for name in ("B_30m", "G_30m"):
        pts = CURVES[name]
        meas, last = target(pts)
        for frac in (0.25, 0.4, 0.6):
            part = {s: v for s, v in pts.items() if s <= frac * STEPS}
            p = fit(part, fixed=shape)
            pred = float(np.mean([law(s, *p) for s in last]))
            out["shape_transfer"].append({"arm": name, "fit_fraction": frac, "predicted": pred, "measured": meas,
                                          "error": pred - meas})
            print(f"  {name:6} {frac:>8.0%} {pred:9.4f} {meas:9.4f} {pred - meas:+7.4f}")
    print("\nPaired gap: arm's final = GPT-2's curve at the last steps + the arm's gap to GPT-2 measured early (both "
          "arms read the same batches; GPT-2 is cheap, so its full curve is available first)")
    out["paired_gap"] = []
    A = CURVES["A_30m"]
    for name in ("B_30m", "G_30m"):
        pts = CURVES[name]
        both = sorted(set(A) & set(pts)) or None
        fa = lambda s: float(np.interp(s, sorted(A), [A[k] for k in sorted(A)]))   # noqa: E731
        end = [s for s in sorted(pts) if s <= max(A)][-3:]
        meas = float(np.mean([pts[s] - fa(s) for s in end]))           # final gap (mean of the last 3 points)
        for frac in (0.25, 0.4, 0.6):
            win = [s for s in pts if (frac - 0.1) * STEPS <= s <= frac * STEPS and s >= min(A)]
            if not win:
                continue
            gap = float(np.mean([pts[s] - fa(s) for s in win]))
            out["paired_gap"].append({"arm": name, "fit_fraction": frac, "predicted_gap": gap, "measured_gap": meas,
                                      "error": gap - meas})
            print(f"  {name:6} gap over steps {min(win)}-{max(win)}: {gap:.4f}  final gap {meas:.4f}  error {gap - meas:+.4f}")
    errs = {f: [abs(r["error"]) for r in out["backtest"] if r["fit_fraction"] == f] for f in (0.25, 0.4, 0.6)}
    print("\nMean absolute error of the own-curve fit: " +
          ", ".join(f"{f:.0%} of the run -> {np.mean(v):.4f} bpb (worst {max(v):.4f})" for f, v in errs.items() if v))
    Path(__file__).with_name("curves_backtest.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
