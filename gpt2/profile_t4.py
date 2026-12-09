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
GPT-2 variants: base, micro16.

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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=10, help="timed steps per variant (after 3 warm-up steps)")
    ap.add_argument("--variants", default="A:base,A:micro16,K:base,K:micro16,K:compile,K:m16c,K:m16fla,K:m16flac")
    ap.add_argument("--set", action="append", default=[], help="override a sim setting (local tests)")
    ap.add_argument("--out", default="profile_t4.json")
    a = ap.parse_args(argv)
    results = {}
    for v in a.variants.split(","):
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
        print(f"| {'GPT-2' if v[0] == 'A' else 'Grove'} | {v[2:]} | {r['s_step']:.3f} | {r['s_fwd']:.3f} | "
              f"{r['s_bwd']:.3f} | {r['s_opt']:.3f} | {rel} | {r['mem_gb']:.1f} | "
              f"{r.get('loss0', float('nan')):.5f} / {r.get('loss_after', float('nan')):.5f} |")
    Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
