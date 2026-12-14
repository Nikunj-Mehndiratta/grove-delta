"""
fair.py - the fair GPT-2 vs Grove test: the same rules for both models, nothing left uncounted.

  models    A GPT-2 (models.GPT) and K Grove-Delta + recall layer with 4 concatenated hashed tables per order (the best
            Grove so far), at two sizes, each matched on TOTAL parameters, lookup tables included:
              16m  GPT-2 d256, 4 layers (16.29M)       Grove d256, tables as big as GPT-2's token table, 3 layers (16.17M)
              32m  GPT-2 d384, 7 layers (32.10M)       Grove d256, 65,536-row tables, 16 layers (31.44M)
  data      OpenWebText (the ladder's seeded parquet files), GPT-2's tokenizer, 1,024-token windows, batch 16, the
            same batches in the same order for both; Grove reads the same windows as bytes. Scored in bits per byte.
  tuning    each model gets its own learning rate from the same sweep (1e-3, 2e-3, 4e-3; widened by a factor of 2 when
            the best is at an edge, up to twice), 600 steps (~10M tokens), chosen on held-out windows 1500-1799, which
            the final score never uses
  long run  6,000 steps (~98M tokens) at each model's chosen rate, seeds 0-2 (16m) and 0-1 (32m), scored on held-out
            windows 0-999, with a held-out score every 1,000 steps
  + Muon    AM GPT-2 and KM Grove with the CPU screen's winners (see ARMS); 16m only by default (--scales 16m,32m)
  recipe    AdamW (0.9, 0.95), weight decay 0.1, clip 1.0, warmup 10% then cosine to 10%; float16 for both models only
            if a 100-step check shows it changes neither (|difference| <= 0.03 bpb) and it is at least 10% faster;
            otherwise float32 for both

    python -m gpt2.fair run --data DIR [--stop-hours 11.3]    (schedules every run over the GPUs; resumes)
    python -m gpt2.fair summary --data DIR                    (tables; writes fair_results.md / .json)

Every run checkpoints every 200 steps, so a session that ends (Kaggle's 12 hours, a Colab disconnect) loses at most
200 steps: rerun the same command with the same DIR and it continues. Results are sim.py's JSON files in DIR.
"""
from __future__ import annotations

import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAUSED = 3                                     # sim.py's exit code for a run paused at SIM_STOP_AT

COMMON = dict(SIM_SOURCE="owt", SIM_TOKENIZER="gpt2", SIM_WIN="1024", SIM_BATCH="16", SIM_MICRO="4",
              SIM_MATCH="total", SIM_CKPT_EVERY="200", SIM_TRAIN_MB="500", SIM_VAL_DOCS="3000")
GROVE = dict(SIM_B_HEADS="2", SIM_NGRAM_K="4", SIM_NGRAM_MODE="cat")
SCALES = {   # both arms of a size share one environment: Grove's size limit is computed from GPT-2's shape
    "16m": dict(SIM_D="256", SIM_A_HEADS="4", **GROVE),
    "32m": dict(SIM_D="256", SIM_A_D="384", SIM_A_LAYERS="7", SIM_A_HEADS="6", SIM_NGRAM_ROWS="65536", **GROVE),
}
# arm -> (sim.py model, tag prefix, extra settings). The "+ Muon" arms add the 2026-12-07 CPU screen's winners
# (gpt2/improve.py): Muon on the hidden matrices at 5x the AdamW learning rate, so the sweep tunes both; Grove also
# gets its table optimiser fix (no weight decay on the hashed tables, 3x their learning rate). GPT-2 gets Muon too,
# so any gain that is only the optimiser shows up on both sides.
MUON = dict(SIM_MUON_REL="5")
ARMS = {"A": ("A", "", {}), "AM": ("A", "_muon", MUON),
        "K": ("K", "", {}), "KM": ("K", "_muon", dict(MUON, SIM_TABLE_WD="0", SIM_TABLE_LR="3")),
        # ultrafast Grove (gpt2/ultrafast.py, the default Grove from 2026-12-09): convolutions instead of per-byte
        # minGRUs, with the T4 profile's speed settings (whole batch per pass, torch.compile; same maths)
        "UM": ("U", "_muon", dict(MUON, SIM_TABLE_WD="0", SIM_TABLE_LR="3", SIM_MICRO="16", SIM_FAST="bucket,compile")),
        # Ultrafast+ (2026-12-12 screen winner): 4 delta-rule blocks with the tables refitted to 16M, 128-wide table cells,
        # position within the patch, and feedback of the model's own previous prediction (gpt2/ultrafast.py)
        "XM": ("U", "_plus", dict(MUON, SIM_TABLE_WD="0", SIM_TABLE_LR="3", SIM_MICRO="16", SIM_FAST="bucket,compile",
                                  SIM_B_LAYERS="4", SIM_FIT_ROWS="1", SIM_NGRAM_DIM="128", SIM_POS="1", SIM_FB="1")),
        # Equal-time test (2026-12-13; rerun 2026-12-14 as _plusf2: v1 scored nan, so its sweep fell back to 1e-3). XF = XM with byte windows padded to 512 and the whole forward compiled (T4: 0.294
        # s/step vs GPT-2's 0.271; same model). AT = AM given the extra steps that time buys: 6,000 x 0.294 / 0.271.
        "XF": ("U", "_plusf2", dict(MUON, SIM_TABLE_WD="0", SIM_TABLE_LR="3", SIM_MICRO="16", SIM_FAST="bucket,compile_all",
                                   SIM_BYTE_BUCKET="512", SIM_B_LAYERS="4", SIM_FIT_ROWS="1", SIM_NGRAM_DIM="128",
                                   SIM_POS="1", SIM_FB="1")),
        "AT": ("A", "_muon_t", MUON)}
LONG_STEPS_ARM = {"AT": 6510}                  # long-run steps where they differ from LONG_STEPS
NAMES = {"A": "GPT-2", "AM": "GPT-2 + Muon", "K": "Grove (recall + 4 concat tables)",
         "KM": "Grove + Muon + table optimiser", "UM": "Grove ultrafast + Muon + table optimiser",
         "XM": "Grove ultrafast+ (4 blocks, wide cells, position, feedback) + Muon",
         "XF": "Grove ultrafast+ + Muon, fast compile (6,000 steps)",
         "AT": "GPT-2 + Muon, equal time (6,510 steps)"}
GAPS = (("K", "A"), ("KM", "AM"), ("KM", "K"), ("AM", "A"), ("UM", "AM"), ("UM", "KM"), ("XM", "AM"), ("XM", "UM"), ("XF", "AT"), ("XF", "AM"), ("AT", "AM"))           # (model, reference) pairs in the summary
LRS = (1e-3, 2e-3, 4e-3)
MAX_EXTEND = 2
SWEEP_STEPS, LONG_STEPS = 600, 6000
SEEDS = {"16m": (0, 1, 2), "32m": (0, 1)}
DEFAULT_ARMS = "XF"                            # equal-time rerun of Grove only: GPT-2 (AT) finished on 2026-12-14
#                                                (1.4304 / 1.4367 / 1.4298, seeds 0-2, commit 1c56cc5); --arms AT,XF runs both
DEFAULT_SCALES = "16m"                         # 32m with four arms does not fit one 12-hour Kaggle session
SELECT = dict(SIM_EVAL="300", SIM_EVAL_FROM="1500")                     # learning-rate choice
FINAL = dict(SIM_EVAL="1000", SIM_EVAL_FROM="0", SIM_EVAL_EVERY="1000", SIM_EVAL_MID="200")
AMP_STEPS, AMP_TOL, AMP_SPEEDUP = 100, 0.03, 0.9
AMP_CHECK = (("16m", "A"), ("16m", "K"), ("32m", "K"))


def lr_name(lr: float) -> str:
    s = f"{lr:.1e}".replace(".0e", "e").replace("e-0", "e-")
    return s


class Job:
    def __init__(self, arm, scale, kind, seed=0, lr=None, steps=None, extra=None):
        self.arm, self.scale, self.kind, self.seed, self.lr = arm, scale, kind, seed, lr
        self.steps = steps or {"sweep": SWEEP_STEPS, "long": LONG_STEPS, "amp32": AMP_STEPS, "amp16": AMP_STEPS}[kind]
        self.extra = dict(ARMS[arm][2], **(extra or {}))
        self.tries = 0

    @property
    def sim_arm(self):
        return ARMS[self.arm][0]

    @property
    def tag(self):
        return (f"{ARMS[self.arm][1]}_{self.scale}_{self.kind}"
                + (f"_lr{lr_name(self.lr)}" if self.kind == "sweep" else ""))

    @property
    def name(self):
        return f"{self.sim_arm}{self.tag}_s{self.seed}"

    def __repr__(self):
        return self.name


class Plan:
    """Every run of the test, in priority order; what is ready depends on the results files already in DIR."""

    def __init__(self, data: Path, scales, steps_scale=1.0, amp_check=True, overrides=None, arms=None):
        self.data, self.scales, self.amp_check = data, scales, amp_check
        self.arms = [x for x in (arms or list(ARMS)) if x]
        self.overrides = overrides or {}                             # (local tests: --set SIM_WIN=128 ...)
        self.k = steps_scale                                         # (local tests shrink every run)
        self.jobs = []
        if amp_check:
            for scale, arm in AMP_CHECK:
                if scale in scales:
                    self.jobs += [Job(arm, scale, "amp32", steps=self.n(AMP_STEPS)),
                                  Job(arm, scale, "amp16", steps=self.n(AMP_STEPS))]
        for scale in scales:
            for arm in self.arms:
                self.jobs += [Job(arm, scale, "sweep", lr=lr, steps=self.n(SWEEP_STEPS)) for lr in LRS]
            for seed in SEEDS[scale]:
                for arm in self.arms:
                    self.jobs.append(Job(arm, scale, "long", seed=seed, steps=self.n(LONG_STEPS_ARM.get(arm, LONG_STEPS))))

    def n(self, steps):
        return max(2, int(round(steps * self.k)))

    def result(self, job):
        p = self.data / f"{job.name}.json"
        r = json.loads(p.read_text()) if p.exists() else None
        if r is not None and not math.isfinite(r.get("test_bpb", float("nan"))):
            return None                                              # a nan score is a failed run, never a result
        return r

    def sweep(self, arm, scale):
        """{lr: selection bpb} of the finished sweep runs, and whether the sweep is complete (no widening left)."""
        jobs = [j for j in self.jobs if j.kind == "sweep" and j.arm == arm and j.scale == scale]
        got = {j.lr: r["test_bpb"] for j in jobs if (r := self.result(j))}
        if len(got) < len(jobs):
            return got, False
        lrs = sorted(got)
        best = min(got, key=got.get)
        if not math.isfinite(got[best]):
            return got, True
        n_ext = len(lrs) - len(LRS)
        if n_ext < MAX_EXTEND and best in (lrs[0], lrs[-1]):      # best at an edge of the grid: widen it
            new = best * 2 if best == lrs[-1] else best / 2
            pos = self.jobs.index(jobs[-1]) + 1
            self.jobs.insert(pos, Job(arm, scale, "sweep", lr=new, steps=self.n(SWEEP_STEPS)))
            return got, False
        return got, True

    def best_lr(self, arm, scale):
        got, complete = self.sweep(arm, scale)
        return min(got, key=got.get) if complete and got else None

    def amp(self):
        """True/False once the float16 check has finished, None while it runs."""
        if not self.amp_check:
            return False
        p = self.data / "amp_check.json"
        if p.exists():
            return json.loads(p.read_text())["use_fp16"]
        checks = [j for j in self.jobs if j.kind.startswith("amp")]
        res = {j.name: self.result(j) for j in checks}
        if any(r is None for r in res.values()):
            return None
        rows, t32, t16, ok = [], 0.0, 0.0, True
        for scale, arm in AMP_CHECK:
            if scale not in self.scales:
                continue
            a = res[Job(arm, scale, "amp32").name]
            b = res[Job(arm, scale, "amp16").name]
            d = b["test_bpb"] - a["test_bpb"]
            ok &= math.isfinite(b["test_bpb"]) and abs(d) <= AMP_TOL
            t32 += a["seconds"]
            t16 += b["seconds"]
            rows.append(dict(arm=arm, scale=scale, fp32=a["test_bpb"], fp16=b["test_bpb"], diff=d,
                             s32=a["seconds"], s16=b["seconds"]))
        use = bool(ok and t16 <= AMP_SPEEDUP * t32)
        (self.data / "amp_check.json").write_text(json.dumps({"use_fp16": use, "rows": rows,
                                                              "fp32_s": t32, "fp16_s": t16}, indent=1))
        print(f"float16 check: {'use float16 for both' if use else 'float32 for both'} "
              f"(same result: {ok}; time {t16:.0f} s vs {t32:.0f} s)", flush=True)
        for r in rows:
            print(f"  {r['arm']} {r['scale']}: fp32 {r['fp32']:.4f}  fp16 {r['fp16']:.4f}  ({r['diff']:+.4f})  "
                  f"{r['s32']:.0f} s vs {r['s16']:.0f} s", flush=True)
        return use

    def env(self, job):
        e = dict(COMMON, **SCALES[job.scale], SIM_STEPS=str(job.steps))
        if job.kind.startswith("amp"):
            e.update(SELECT, SIM_LR="2e-3", SIM_AMP="fp16" if job.kind == "amp16" else "", SIM_CKPT_EVERY="0")
        else:
            lr = job.lr if job.kind == "sweep" else self.best_lr(job.arm, job.scale)
            e.update(SELECT if job.kind == "sweep" else FINAL, SIM_LR=repr(lr),
                     SIM_AMP="fp16" if self.amp() else "")
        e.update(self.overrides)
        e.update(job.extra)
        return e

    def ready(self, job, busy):
        if job.name in busy or self.result(job) is not None:
            return False
        if job.kind.startswith("amp"):
            return True
        if self.amp() is None:
            return False
        if job.kind == "sweep":
            return True
        return self.best_lr(job.arm, job.scale) is not None

    def next(self, busy, skip):
        for scale in self.scales:                                    # (widen sweeps that finished at an edge)
            for arm in self.arms:
                self.sweep(arm, scale)
        for j in self.jobs:
            if j.name not in skip and self.ready(j, busy):
                return j
        return None


def gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    return list(range(sum(1 for line in out.splitlines() if line.startswith("GPU "))))


def cmd_run(a):
    data = Path(a.data)
    logs = data / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    plan = Plan(data, a.scales.split(","), a.steps_scale, not a.no_amp_check, overrides(a), a.arms.split(","))
    t_start = time.time()
    stop_at = t_start + a.stop_hours * 3600
    slots = gpus() or [None]                                         # None: one CPU run at a time (local test)
    print(f"{len(plan.jobs)} runs planned; devices: {slots}; pausing at {a.stop_hours} h", flush=True)
    running, skip, last_note = {}, set(), time.time()
    while True:
        for slot in slots:
            if slot in running or time.time() > stop_at - a.start_margin:
                continue
            job = plan.next({j.name for _, j, _ in running.values()}, skip)
            if job is None:
                break
            env = dict(os.environ, PYTHONPATH=str(REPO), SIM_DIR=str(data), SIM_STOP_AT=str(stop_at),
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **plan.env(job))
            if slot is None:
                env["SIM_DEVICE"] = "cpu"
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(slot)
            log = open(logs / f"{job.name}.log", "a")
            cmd = [sys.executable, "-m", "gpt2.sim", "run", "--arm", job.sim_arm, "--seed", str(job.seed),
                   "--threads", str(a.threads), "--tag", job.tag]
            running[slot] = (subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT), job, log)
            print(f"{(time.time() - t_start) / 3600:5.2f} h  start {job.name} on {slot if slot is not None else 'cpu'}"
                  f" (lr {env['SIM_LR']}, {job.steps} steps{', float16' if env.get('SIM_AMP') else ''})", flush=True)
        if not running:
            break
        time.sleep(a.poll)
        for slot, (p, job, log) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[slot]
            log.close()
            tail = (logs / f"{job.name}.log").read_text(errors="ignore").strip().splitlines()[-1:] or ["(no output)"]
            h = (time.time() - t_start) / 3600
            if plan.result(job) is not None:
                print(f"{h:5.2f} h  done  {job.name}: {tail[0]}", flush=True)
            elif rc == PAUSED:
                print(f"{h:5.2f} h  paused {job.name} (session time limit; rerun to continue)", flush=True)
                skip.add(job.name)
            else:
                job.tries += 1
                micro = int(plan.env(job)["SIM_MICRO"])
                print(f"{h:5.2f} h  FAILED {job.name} (exit {rc}): "
                      + " | ".join((logs / f"{job.name}.log").read_text(errors="ignore").strip().splitlines()[-4:]),
                      flush=True)
                if job.tries < 2 and micro > 1:                      # most likely out of memory: smaller micro-batches
                    job.extra["SIM_MICRO"] = str(micro // 2)           # (the same gradient; resumes its checkpoint)
                else:
                    skip.add(job.name)
        if time.time() - last_note > a.note_every:
            last_note = time.time()
            for slot, (p, job, log) in running.items():
                t = (logs / f"{job.name}.log").read_text(errors="ignore").strip().splitlines()[-1:] or ["(starting)"]
                print(f"{(time.time() - t_start) / 3600:5.2f} h  ... {job.name}: {t[0]}", flush=True)
    left = [j.name for j in plan.jobs if plan.result(j) is None]
    print(f"\n{len(plan.jobs) - len(left)} of {len(plan.jobs)} runs finished"
          + (f"; left for the next session: {', '.join(left)}" if left else "; the test is complete"), flush=True)


def mean_sd(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else float("nan")
    return m, sd


def cmd_summary(a):
    data = Path(a.data)
    plan = Plan(data, a.scales.split(","), a.steps_scale, not a.no_amp_check, overrides(a), a.arms.split(","))
    for scale in plan.scales:                                        # (adds any widened sweep runs to the plan)
        for arm in plan.arms:
            for _ in range(MAX_EXTEND + 1):
                plan.sweep(arm, scale)
    out, md = {"amp": None, "sweep": {}, "long": {}}, []
    p = data / "amp_check.json"
    if p.exists():
        out["amp"] = json.loads(p.read_text())
        diffs = ", ".join("%s %s %+.4f" % (r["arm"], r["scale"], r["diff"]) for r in out["amp"]["rows"])
        prec = "float16" if out["amp"]["use_fp16"] else "float32"
        md.append(f"Precision: {prec} for both models (100-step check, fp16 - fp32: {diffs})\n")
    md.append("## Learning-rate sweep (600 steps, held-out windows 1500-1799; lower is better)\n")
    all_lrs = sorted({j.lr for j in plan.jobs if j.kind == "sweep"})
    md.append("| Size | Model | " + " | ".join(lr_name(lr) for lr in all_lrs) + " | Chosen |")
    md.append("|---|---|" + "---|" * len(all_lrs) + "---|")
    for scale in plan.scales:
        for arm in plan.arms:
            got, _ = plan.sweep(arm, scale)
            best = plan.best_lr(arm, scale)
            out["sweep"][f"{arm}_{scale}"] = {lr_name(k): v for k, v in got.items()}
            cells = [f"{got[lr]:.4f}" if lr in got else "" for lr in all_lrs]
            edge = best is not None and best in (min(got), max(got))
            md.append(f"| {scale} | {NAMES[arm]} | " + " | ".join(cells) + f" | {lr_name(best) if best else '-'}"
                      + (" (edge of the widened grid)" if edge else "") + " |")
    md.append("\n## Long runs (6,000 steps, ~98M tokens, unless the model name says otherwise; held-out windows 0-999)\n")
    md.append("| Size | Model | Total params | Layers | lr | Seeds | Held-out bpb per seed | Mean +- sd | Minutes per run |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    gaps = []
    for scale in plan.scales:
        res = {arm: [plan.result(j) for j in plan.jobs if j.kind == "long" and j.arm == arm and j.scale == scale]
               for arm in plan.arms}
        for arm in plan.arms:
            rs = [r for r in res[arm] if r]
            m, sd = mean_sd([r["test_bpb"] for r in rs])
            out["long"][f"{arm}_{scale}"] = rs and {"bpb": [r["test_bpb"] for r in rs], "seeds": [r["seed"] for r in rs],
                                                    "mean": m, "sd": sd, "total_params": rs[0]["total_params"],
                                                    "layers": rs[0]["layers"], "lr": rs[0]["lr"],
                                                    "evals": [r["evals"] for r in rs],
                                                    "hours": sum(r["seconds"] for r in rs) / 3600}
            if rs:
                per = ", ".join("%.4f" % r["test_bpb"] for r in rs)
                r0 = rs[0]
                mins = sum(r["seconds"] for r in rs) / len(rs) / 60
                md.append(f"| {scale} | {NAMES[arm]} | {r0['total_params']:,} | {r0['layers']} | "
                          f"{lr_name(r0['lr'])} | {len(rs)} | {per} | {m:.4f} +- {sd:.4f} | {mins:.1f} |")
        for x, y in GAPS:
            if x not in res or y not in res:
                continue
            px = {r["seed"]: r["test_bpb"] for r in res[x] if r}
            py = {r["seed"]: r["test_bpb"] for r in res[y] if r}
            both = sorted(set(px) & set(py))
            if not both:
                continue
            m, sd = mean_sd([px[s] - py[s] for s in both])
            out["long"][f"gap_{x}_vs_{y}_{scale}"] = {"mean": m, "sd": sd, "seeds": both}
            verdict = f"{NAMES[x]} better" if m < 0 else f"{NAMES[y]} better"
            gaps.append(f"\n**{scale}: {NAMES[x]} - {NAMES[y]} = {m:+.4f} bpb** (paired by seed, sd {sd:.4f}, "
                        f"{len(both)} seeds): {verdict}.")
    md += gaps
    curves = [(k, v) for k, v in out["long"].items() if isinstance(v, dict) and v.get("evals")]
    if curves:
        md.append("\n## Held-out curve (200 windows, every 1,000 steps; seed 0)\n")
        for k, v in curves:
            md.append(f"- {k}: " + ", ".join(f"{s}: {b:.4f}" for s, b in v["evals"][0]))
    text = "\n".join(md)
    print(text)
    (data / "fair_results.md").write_text("# Fair GPT-2 vs Grove test\n\n" + text + "\n", encoding="utf-8")
    (data / "fair_results.json").write_text(json.dumps(out, indent=1))


OWT_BASE = "https://huggingface.co/datasets/Skylion007/openwebtext/resolve/main/plain_text"


def cmd_prep(a):
    """OpenWebText in the ladder's seeded file order (training: the first two files, ~950 MB of text, of which 500 MB
    are kept; validation: the last file's first 3,000 documents), tokenized with GPT-2's tokenizer, once."""
    data, raw = Path(a.data), Path(a.raw)
    if (data / "test_tok.npy").exists():
        print("data ready:", data)
        return
    import urllib.request
    import numpy as np
    raw.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(2357).permutation(80)
    for name, i in (("owt_train-0.parquet", order[0]), ("owt_train-1.parquet", order[1]),
                    ("owt_val.parquet", order[-1])):
        if not (raw / name).exists():
            urllib.request.urlretrieve(f"{OWT_BASE}/train-{i:05d}-of-00080.parquet", raw / f"{name}.part")
            os.replace(raw / f"{name}.part", raw / name)
            print("downloaded OpenWebText file", i, "as", name, flush=True)
    t = time.time()
    env = dict(os.environ, PYTHONPATH=str(REPO), SIM_DIR=str(data), SIM_DATA=str(raw), **COMMON, **overrides(a))
    r = subprocess.run([sys.executable, "-m", "gpt2.sim", "prep"], cwd=REPO, env=env, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-3000:], flush=True)
    if r.returncode:
        raise RuntimeError("sim prep failed")
    print(f"data ready in {(time.time() - t) / 60:.1f} min", flush=True)


def overrides(a):
    return dict(kv.split("=", 1) for kv in a.set)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prep", "run", "summary"):
        s = sub.add_parser(c)
        s.add_argument("--data", required=True, help="sim data folder (after `sim prep`); results go here too")
        if c == "prep":
            s.add_argument("--raw", required=True, help="where the OpenWebText parquet files are downloaded")
        s.add_argument("--scales", default=DEFAULT_SCALES)
        s.add_argument("--arms", default=DEFAULT_ARMS, help="comma list of ARMS keys")
        s.add_argument("--steps-scale", type=float, default=1.0, help="shrink every run (local tests)")
        s.add_argument("--no-amp-check", action="store_true", help="float32 for both, no float16 check")
        s.add_argument("--set", action="append", default=[], help="override a sim setting, e.g. SIM_WIN=128 (tests)")
        if c == "run":
            s.add_argument("--stop-hours", type=float, default=11.3)
            s.add_argument("--threads", type=int, default=2)
            s.add_argument("--poll", type=float, default=10)
            s.add_argument("--start-margin", type=float, default=600, help="no new run this close to the pause (s)")
            s.add_argument("--note-every", type=float, default=600)
    a = ap.parse_args(argv)
    {"prep": cmd_prep, "run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
