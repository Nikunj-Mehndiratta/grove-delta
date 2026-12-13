"""
profile_t4.py - where does a training step go on the GPU? Grove (the fair test's "Grove + Muon + table optimiser" arm)
vs GPT-2 (+ Muon), at the fair test's 16M settings: OpenWebText, 1,024-token windows (Grove reads their ~4,400 bytes),
batch 16 in micro-batches of 4, float16 autocast, lr 4e-3. Same code path as the fair test (gpt2/sim.py).

  1. seconds per step, split into forward / backward / optimiser (CUDA-synchronised), for each variant below
  2. forward time per part of Grove and of GPT-2 (torch.profiler regions, CUDA time)
  3. the top CUDA kernels over whole training steps

Grove variants, each timed separately (the speed ideas to test; the first is exactly what the fair test ran):
  base        the fair test
  micro16     the whole batch of 16 in one forward pass (same gradient; fewer, larger kernels)
  compile     torch.compile on the delta-rule blocks and byte-level layers (gpt2/models.py apply_fast "compile")
  m16c        micro16 + compile
  m16fla      micro16 + flash-linear-attention's fused kernels: chunk_gated_delta_rule (float16 inputs) for the delta
              rule and chunk_hgrn for the minGRU scans (installs fla-core)
  m16flac     m16fla + compile
  hgrn, no_recall   (v1 only) the fla scans alone; the recall search skipped (attribution, changes the model)
Every variant starts from the same weights and data; the first batch's bits per byte before training and after the
timed steps show whether a variant changed the maths (micro16 / compile should match base to rounding; fla runs the
delta rule in float16, so expect small differences).
GPT-2 variants: base, micro16. Arm U = Grove with convolutions instead of per-byte minGRUs (gpt2/ultrafast.py);
a "_wppN" suffix puts N words in each patch (e.g. U:m16c_wpp2). --quality trains the listed variants for 600 steps.

    python -m gpt2.profile_t4 --data /kaggle/working/fair/data          (after: python -m gpt2.fair prep ...)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NAMES = {"A": "GPT-2", "K": "Grove", "U": "Grove ultrafast"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=10, help="timed steps per variant (after 3 warm-up steps)")
    ap.add_argument("--variants", default="A:base,K:base,K:micro16,K:m16c,K:m16fla,K:m16flac,U:m16c,K:m16c_wpp2,"
                                           "U:m16c_wpp2")
    ap.add_argument("--set", action="append", default=[], help="override a sim setting (local tests)")
    ap.add_argument("--out", default="profile_t4.json")
    ap.add_argument("--quality", default="K:m16c,K:m16fla,U:m16c,K:m16c_wpp2,U:m16c_wpp2", help="also train these variants 600 steps and score them, e.g. "
                    "K:m16c,U:m16c,K:m16c_wpp2 (the fair test's sweep setting at lr 4e-3)")
    a = ap.parse_args(argv)
    results = {}
    for v in [x for x in a.variants.split(",") if x]:
        arm, var = v.split(":")
        env = dict(os.environ, PYTHONPATH=str(REPO), PROFILE_ARM=arm, PROFILE_VAR=var, PROFILE_STEPS=str(a.steps),
                   PROFILE_SET=json.dumps(dict(kv.split("=", 1) for kv in a.set)), SIM_DIR=str(a.data))
        t = time.time()
        r = subprocess.run([sys.executable, "-m", "gpt2.profile_t4_worker"], cwd=REPO, env=env, capture_output=True,
                           text=True)
        out = r.stdout.strip().splitlines()
        res = next((json.loads(line[7:]) for line in out if line.startswith("RESULT ")), None)
        if res is None:
            print(f"== {v}: FAILED (exit {r.returncode}) after {time.time() - t:.0f} s\n" + "\n".join(out[-5:])
                  + "\n" + r.stderr[-1500:], flush=True)
            continue
        results[v] = res
        print(f"== {v}: {res['s_step']:.3f} s/step (fwd {res['s_fwd']:.3f}, bwd {res['s_bwd']:.3f}, "
              f"opt {res['s_opt']:.3f}); peak memory {res['mem_gb']:.1f} GB", flush=True)
        for line in out:
            if not line.startswith("RESULT "):
                print("   " + line, flush=True)
    print("\n## Seconds per training step (batch 16, float16)\n")
    print("| Model | Variant | s/step | forward | backward | optimiser | vs fair-test GPT-2 | peak GB | first-batch bpb: start / after |")
    print("|---|---|---|---|---|---|---|---|---|")
    ref = results.get("A:base", {}).get("s_step")
    for v, r in results.items():
        rel = f"{r['s_step'] / ref:.2f}x" if ref else ""
        print(f"| {NAMES.get(v[0], v[0])} | {v[2:]} | {r['s_step']:.3f} | {r['s_fwd']:.3f} | "
              f"{r['s_bwd']:.3f} | {r['s_opt']:.3f} | {rel} | {r['mem_gb']:.1f} | "
              f"{r.get('loss0', float('nan')):.5f} / {r.get('loss_after', float('nan')):.5f} |")
    if a.quality:
        results["quality"] = quality(a)
    Path(a.out).write_text(json.dumps(results, indent=1))


def sim_env(var: str) -> dict:
    """sim.py settings for a variant name like m16c_wpp2 / m16fla / base (see the worker)."""
    from gpt2.fair import COMMON, SCALES, SELECT
    tok = var.split("_")
    e = dict(COMMON, **SCALES["16m"], **SELECT, SIM_STEPS="600", SIM_LR="4e-3", SIM_AMP="fp16", SIM_MUON_REL="5",
             SIM_TABLE_WD="0", SIM_TABLE_LR="3", SIM_CKPT_EVERY="0")
    fast = []
    if tok[0].startswith("m16") or tok[0] == "micro16":
        e["SIM_MICRO"] = "16"
    if tok[0].endswith("c") or tok[0] == "compile":
        fast += ["bucket", "compile"]
    if "fla" in tok[0]:
        fast += ["fla", "hgrn"]
    e["SIM_FAST"] = ",".join(fast)
    for t in tok[1:]:   # _wppN, _LN (N blocks, tables fitted), _w128, _pos, _fb, _sN (N steps), _xm (= _L4_w128_pos_fb),
        #                   _bN (byte windows padded to N), _ca (compile the whole forward), _ro (CUDA graphs),
        #                   _h1 (one delta-rule head: a dh=256 state), _dp2 (DeltaProduct, 2 writes per patch),
        #                   _geo (3D maps beside the tables), _parN (N parallel blocks on top)
        if t == "xm":
            e.update(SIM_B_LAYERS="4", SIM_FIT_ROWS="1", SIM_NGRAM_DIM="128", SIM_POS="1", SIM_FB="1")
        elif t == "ca":
            e["SIM_FAST"] = e["SIM_FAST"].replace("compile", "compile_all") if "compile" in e["SIM_FAST"] else "bucket,compile_all"
        elif t == "ro":
            e["SIM_COMPILE_MODE"] = "reduce-overhead"
        elif t == "h1":
            e["SIM_B_HEADS"] = "1"
        elif t == "dp2":
            e["SIM_DPROD"] = "2"
        elif t == "geo":                                       # gpt2/geo.py: 3D maps read when hash rows are crowded
            e["SIM_GEO"] = "1"
        elif t.startswith("par") and t[3:].isdigit():          # gpt2/par.py: a stage of N side-by-side blocks on top
            e["SIM_PAR"] = t[3:]
        elif t.startswith("b") and t[1:].isdigit():
            e["SIM_BYTE_BUCKET"] = t[1:]
        elif t.startswith("wpp"):
            e["SIM_WPP"] = t[3:]
        elif t.startswith("L"):
            e.update(SIM_B_LAYERS=t[1:], SIM_FIT_ROWS="1")
        elif t.startswith("w"):
            e["SIM_NGRAM_DIM"] = t[1:]
        elif t == "pos":
            e["SIM_POS"] = "1"
        elif t == "fb":
            e["SIM_FB"] = "1"
        elif t.startswith("s"):
            e["SIM_STEPS"] = t[1:]
    return e


def quality(a) -> dict:
    """600-step runs (the fair test's learning-rate sweep length, held-out windows 1500-1799), two at a time on the
    two GPUs. Fair test reference at the same setting: Grove + Muon (arm K) 1.6717, GPT-2 + Muon 1.8283."""
    jobs = a.quality.split(",")
    n_gpu = max(1, int(subprocess.run(["bash", "-c", "nvidia-smi -L | wc -l"], capture_output=True, text=True).stdout
                       .strip() or 1))
    data, out, running = Path(a.data), {}, {}
    pending = list(jobs)
    t0 = time.time()
    while pending or running:
        for gpu in range(n_gpu):
            if gpu in running or not pending:
                continue
            v = pending.pop(0)
            arm, var = v.split(":")
            se = sim_env(var)
            se.update(dict(kv.split("=", 1) for kv in a.set))
            env = dict(os.environ, PYTHONPATH=str(REPO), SIM_DIR=str(data), CUDA_VISIBLE_DEVICES=str(gpu), **se)
            log = open(data / f"quality_{arm}_{var}.log", "w")
            running[gpu] = (subprocess.Popen([sys.executable, "-m", "gpt2.sim", "run", "--arm", arm, "--tag",
                                              f"_q_{var}", "--threads", "2"], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT),
                            v, log)
            print(f"{(time.time() - t0) / 60:5.1f} min  start quality run {v} on GPU {gpu}", flush=True)
        time.sleep(5)
        for gpu, (proc, v, log) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[gpu]
            arm, var = v.split(":")
            res = data / f"{arm}_q_{var}_s0.json"
            if res.exists():
                r = json.loads(res.read_text())
                out[v] = {k: r[k] for k in ("test_bpb", "seconds", "total_params", "layers")}
                print(f"{(time.time() - t0) / 60:5.1f} min  done {v}: held-out {r['test_bpb']:.4f} bpb, "
                      f"{r['total_params']:,} params, {r['layers']} layers, {r['seconds'] / 60:.1f} min", flush=True)
            else:
                tail = (data / f"quality_{arm}_{var}.log").read_text(errors="ignore").strip().splitlines()[-6:]
                print(f"quality run {v} FAILED: " + " | ".join(tail), flush=True)
    print("\n## Quality check (lr 4e-3, Muon, float16; held-out windows 1500-1799; 600 steps unless _sN)\n")
    print("Fair-test reference at this setting: Grove + Muon 1.6717, GPT-2 + Muon 1.8283 "
          "(micro-batches of 4, no compile)\n")
    print("| Model | Variant | Held-out bpb | Minutes | Params | Delta-rule blocks |")
    print("|---|---|---|---|---|---|")
    for v, r in out.items():
        print(f"| {NAMES.get(v[0], v[0])} | {v[2:]} | {r['test_bpb']:.4f} | {r['seconds'] / 60:.1f} | {r['total_params']:,} | {r['layers']} |")
    return out


if __name__ == "__main__":
    main()
