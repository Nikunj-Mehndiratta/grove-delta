"""
modal_gpt2.py - GPT-2 small (arm A) vs Grove-Delta at ~124M dense parameters (arm B, no counters) on Modal, same
OpenWebText. The counters arm C (Grove-Delta + Grove-CM) is kept as an option (--grove C), off by default: rule K1
fired at 8M (C 0.620 vs B 0.601 held-out bpb, gdelta/results/analysis.md).

    pip install modal && modal token new                      # once (the token step signs in through the browser)
    modal run gdelta/gpt2/modal_gpt2.py::check                # ~10 min on one A100, ~$0.50: tiny end-to-end run with
                                                              # the real tokeniser and OpenAI weights, fla kernel
                                                              # check, full-size A and B step timing
    modal deploy gdelta/gpt2/modal_gpt2.py                    # free; makes the functions callable by name
    python gdelta/gpt2/modal_gpt2.py launch --tokens 1.7e9 --max-usd 25            # prints the estimate only
    python gdelta/gpt2/modal_gpt2.py launch --tokens 1.7e9 --max-usd 25 --confirm  # starts the paid run
    modal volume get gdelta-gpt2 w/gpt2_results.zip gdelta/gpt2/results.zip      # when it has finished

Chain (each step spawns the next, so no single call has to outlive Modal's 24-hour limit):
    prep_data (16 CPU, ~1 h)  --> train_arm("A") on an A100-40GB  --\
                              --> train_arm("B") on an A100-40GB  --> finish (summary, zip)
With --grove C the second branch is prep_cm (Grove-CM dumps, CPU, ~8-9 h) --> train_arm("C"), and finish also scores
Grove-CM alone (D). The two arms run at the same time on two A100s. Every training call checkpoints every 30 minutes
on the volume and is retried up to 3 times, resuming from the newest checkpoint. A budget guard in each arm projects
the arm's full cost after 25 steps and stops (checkpoint kept, no retry) if it would pass the arm's cap.
"""
from __future__ import annotations

import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import costs  # noqa: E402  (no torch; safe on the laptop)

APP = "gdelta-gpt2"
SRC, W = "/root/src", "/work/w"
SMOKE_W = "/work/smoke"
OWT_SHARD = "https://huggingface.co/datasets/Skylion007/openwebtext/resolve/main/plain_text/train-00000-of-00080.parquet"

try:
    import modal
except ImportError:                                   # lets `python modal_gpt2.py --help` explain what is missing
    modal = None

if modal is not None:
    ROOT = HERE.parents[1]
    ign = ["**/__pycache__/**", "**/_smoke*", "**/*.zip"]
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("g++")
        .pip_install("torch==2.6.0", "numpy", "tiktoken", "datasets", "pandas", "pyarrow")
        .env({"GPT2_MODAL_GPU": costs.MODAL_GPU})              # the cost guard prices the GPU actually used
        .add_local_dir(str(ROOT / "gdelta" / "gdelta"), f"{SRC}/gdelta/gdelta", ignore=ign)
        .add_local_dir(str(ROOT / "gdelta" / "gpt2"), f"{SRC}/gdelta/gpt2", ignore=ign)
        .add_local_file(str(ROOT / "gdelta" / "engine" / "gcm_dump.cpp"), f"{SRC}/gdelta/engine/gcm_dump.cpp")
        .add_local_file(str(ROOT / "gcm" / "engine" / "gcm_cm.cpp"), f"{SRC}/gcm/engine/gcm_cm.cpp")
    )
    app = modal.App(APP, image=image)
    try:
        vol = modal.Volume.from_name(APP, create_if_missing=True, version=2)    # v2: large files, many writers
    except TypeError:
        vol = modal.Volume.from_name(APP, create_if_missing=True)
    ENGINE_SRC = f"{SRC}/gdelta/engine/gcm_dump.cpp"
    HOURS = 3600
    gpu_kw = dict(gpu=costs.MODAL_GPU, cpu=costs.TRAIN_CPU, memory=costs.TRAIN_MEM * 1024, volumes={"/work": vol},
                  timeout=24 * HOURS, retries=modal.Retries(max_retries=3, initial_delay=30.0))

    # Fairness: float16 for every arm on every platform (Kaggle's T4s have no bfloat16), the same speed options that
    # compute the same model as on Kaggle, and a byte budget per pass that fits an A100-40GB.
    FAIR = {"GPT2_DTYPE": "fp16", "GPT2_FAST": "hgrn,pool,bucket", "GPT2_BYTE_BUDGET": "65536",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

    def _env(**extra):
        return {**os.environ, "PYTHONPATH": f"{SRC}/gdelta", "GPT2_TMP": "/tmp/gpt2", "HF_HOME": "/tmp/hf", **FAIR,
                **{k: str(v) for k, v in extra.items()}}

    def _run(work: str, *args, log: str | None = None, commit_every: float = 600, **env) -> int:
        """Run one pipeline command; stream it to a log on the volume and commit the volume every 10 minutes so
        checkpoints and finished dump pieces survive a preemption."""
        Path(work).mkdir(parents=True, exist_ok=True)
        logf = open(Path(work) / (log or f"{args[0]}.log"), "a")
        p = subprocess.Popen([sys.executable, "-m", "gpt2.pipeline", *args, "--work", work], env=_env(**env),
                             stdout=logf, stderr=subprocess.STDOUT, cwd=f"{SRC}/gdelta")
        last = time.time()
        while p.poll() is None:
            time.sleep(15)
            if time.time() - last > commit_every:
                vol.commit()
                last = time.time()
                lines = (Path(work) / (log or f"{args[0]}.log")).read_text(errors="ignore").splitlines()
                print(lines[-1] if lines else "(no output yet)", flush=True)
        logf.close()
        vol.commit()
        print("\n".join((Path(work) / (log or f"{args[0]}.log")).read_text(errors="ignore").splitlines()[-15:]),
              flush=True)
        return p.returncode

    def _fresh_engine(work: str):
        """Compile the engine in every container (g++ -O2 -ffp-contract=off -std=c++17, as gdelta/gdelta/run.py)."""
        Path(work, "gcm_dump").unlink(missing_ok=True)

    def _fla(work: str) -> str:
        """Install flash-linear-attention without touching torch, then compare its kernel with the recurrence."""
        for pkgs in (["flash-linear-attention", "einops"], ["fla-core"]):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *pkgs], timeout=900)
        rc = _run(work, "kernel-check", log="kernel_check.log")
        kc = json.loads((Path(work) / "kernel_check.json").read_text()) if rc == 0 else {}
        use = "1" if kc.get("use_fla") else "0"
        print("delta rule:", "flash-linear-attention chunk kernel" if use == "1" else "plain PyTorch recurrence", kc,
              flush=True)
        return use

    @app.function(cpu=costs.PREP_CPU, memory=costs.PREP_MEM * 1024, volumes={"/work": vol}, timeout=24 * HOURS,
                  retries=modal.Retries(max_retries=2, initial_delay=30.0))
    def prep_data(tokens: float, shards: int, cap_a: float, cap_g: float, g_micro: int = 8, grove: str = "B"):
        # the same 0.5B tokens as the Kaggle runs: OpenWebText's parquet files in the seeded order, 4,000 validation
        # documents from a file training never reads (prep-data --owt-parquet); C still needs the warm-up text
        extra = [] if grove == "C" else ["--owt-parquet", "4000", "--warm-bytes", "0"]
        if _run(W, "prep-data", "--tokens", str(tokens), *extra, GPT2_PROCS=costs.PREP_CPU):
            raise RuntimeError("prep-data failed (see w/prep-data.log)")
        train_arm.spawn("A", cap_a, g_micro)
        if grove == "C":
            (prep_cm if shards == 1 else prep_cm_wide).spawn(shards, cap_g, g_micro)
        else:
            train_arm.spawn("B", cap_g, g_micro)

    def _prep_cm(shards: int, cap_c: float, c_micro: int, cpus: int):
        vol.reload()
        _fresh_engine(W)
        if _run(W, "prep-cm", "--engine-src", ENGINE_SRC, "--shards", str(shards), "--procs", str(cpus),
                commit_every=300, GPT2_PROCS=cpus):
            raise RuntimeError("prep-cm failed (see w/prep-cm.log)")
        train_arm.spawn("C", cap_c, c_micro)

    cm_kw = dict(volumes={"/work": vol}, timeout=24 * HOURS, retries=modal.Retries(max_retries=3, initial_delay=30.0))

    @app.function(cpu=costs.CM_NARROW[0], memory=costs.CM_NARROW[1] * 1024, **cm_kw)
    def prep_cm(shards: int, cap_c: float, c_micro: int = 8):
        """One Grove-CM learner over all the training text, as the 8M run (resumable piece by piece)."""
        _prep_cm(1, cap_c, c_micro, costs.CM_NARROW[0])

    @app.function(cpu=costs.CM_WIDE[0], memory=costs.CM_WIDE[1] * 1024, **cm_kw)
    def prep_cm_wide(shards: int, cap_c: float, c_micro: int = 8):
        """2-8 learners, each from the same warm model over its own contiguous part of the text (faster, a
        deviation: each learner sees only its part)."""
        _prep_cm(min(8, shards), cap_c, c_micro, costs.CM_WIDE[0] - 1)

    @app.function(**gpu_kw)
    def train_arm(arm: str, cap_usd: float, c_micro: int = 8):
        vol.reload()
        fla = _fla(W) if arm in "BC" else "0"
        fast = FAIR["GPT2_FAST"]
        if arm == "B":                              # the speed options must give the same model here, else drop them
            _run(W, "fastcheck", "--arm", "B", "--out", "fastcheck.json", log="fastcheck.log", GDELTA_FLA=fla)
            fc = Path(W) / "fastcheck.json"
            ok = fc.exists() and json.loads(fc.read_text()).get("ok")
            fast = fast if ok else ""
            print("speed options:", fast or "off (check failed)", flush=True)
        rc = _run(W, "train", "--arm", arm, "--cap-usd", str(cap_usd), log=f"train_{arm}.log",
                  GDELTA_FLA=fla, GPT2_C_MICRO=c_micro, GPT2_FAST=fast)
        status = {0: "trained", 3: "stopped: spent its cap", 4: "stopped: projected cost above its cap"}.get(rc)
        if status is None:
            raise RuntimeError(f"training {arm} failed (exit {rc}); retrying resumes from the checkpoint")
        (Path(W) / f"status_{arm}.json").write_text(json.dumps({"arm": arm, "status": status, "cap_usd": cap_usd}))
        if rc == 0:
            for e in ([arm, "R"] if arm == "A" else [arm]):
                if _run(W, "evaluate", "--arm", e, log=f"eval_{e}.log", GDELTA_FLA=fla, GPT2_FAST=fast):
                    raise RuntimeError(f"evaluate {e} failed")
        vol.commit()
        finish.spawn()
        return status

    @app.function(cpu=2, memory=16384, volumes={"/work": vol}, timeout=2 * HOURS)
    def finish():
        """D (Grove-CM alone, only with arm C) evaluation, summary and results zip. Called by each arm; the last one
        completes it."""
        vol.reload()
        w = Path(W)
        if (w / "hellaswag_cm.npy").exists() and not (w / "eval_D.json").exists():
            _run(W, "evaluate", "--arm", "D", log="eval_D.log")
        _run(W, "summary", log="summary.log")
        import zipfile
        with zipfile.ZipFile(w / "gpt2_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(w.iterdir()):
                if f.suffix in (".json", ".md", ".log"):
                    z.write(f, f.name)
        vol.commit()
        done = [a for a in "ABC" if (w / f"status_{a}.json").exists()]
        print(f"summary written; arms finished: {done}; results in w/gpt2_results.zip", flush=True)

    @app.function(gpu=costs.MODAL_GPU, cpu=4, memory=32768, volumes={"/work": vol}, timeout=1 * HOURS)
    def check(bench_steps: int = 5, micro_steps: int = 12, with_c: bool = False):
        """Paid but short (~10 min): (1) the whole pipeline at smoke size with the real tokeniser and the real OpenAI
        weights, on 2,000 OpenWebText documents; (2) fla's kernel check; (3) full-size A and B optimiser steps on
        synthetic data, giving measured throughput and a projected cost. with_c=True (`modal run ...::check
        --with-c`) adds the counters arm: the native Grove-CM engine and serve loop, arms C and D, C's timing."""
        import urllib.request
        import pandas as pd
        sw = Path(SMOKE_W)
        sw.mkdir(parents=True, exist_ok=True)
        src = sw / "owt_sample.txt"
        if not src.exists():
            urllib.request.urlretrieve(OWT_SHARD, "/tmp/owt0.parquet")
            docs = pd.read_parquet("/tmp/owt0.parquet")["text"].tolist()[:2000]
            src.write_text("<|endoftext|>".join(docs), encoding="utf-8")
        smoke = dict(GDELTA_SMOKE="1", GPT2_PROCS=4)
        arms = "ABC" if with_c else "AB"
        steps = [("prep-data", "--local-text", str(src), "--tokens", "1536", "--warm-bytes", "2000000")]
        if with_c:
            _fresh_engine(SMOKE_W)
            steps.append(("prep-cm", "--engine-src", ENGINE_SRC, "--mem", "256", "--piece-bytes", "200000"))
        steps += [("train", "--arm", x) for x in arms]
        steps += [("evaluate", "--arm", x) for x in arms + ("D" if with_c else "") + "R"]   # R: real OpenAI weights
        steps.append(("summary",))
        for s in steps:
            if _run(SMOKE_W, *s, log="smoke.log", **smoke):
                raise RuntimeError(f"smoke step failed: {s} (see smoke/smoke.log)")
        fla = _fla(W)
        _run(W, "bench", "--arms", arms, "--steps", str(bench_steps), "--micro-steps", str(micro_steps),
             log="bench.log", GDELTA_FLA=fla)
        b = json.loads((Path(W) / "bench.json").read_text())
        print(json.dumps(b, indent=1))
        return b

    @app.local_entrypoint()
    def main():
        print(costs.table())
        print("\nThe paid run is started with `python gdelta/gpt2/modal_gpt2.py launch ... --confirm` after "
              "`modal deploy gdelta/gpt2/modal_gpt2.py`; `modal run gdelta/gpt2/modal_gpt2.py::check` first.")


def launch(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Print the cost estimate and (with --confirm) start the deployed run.")
    ap.add_argument("cmd", choices=["launch", "estimate"])
    ap.add_argument("--tokens", type=float, default=1.7e9, help="GPT-2 tokens per arm (the same text for both)")
    ap.add_argument("--grove", default="B", choices=["B", "C"],
                    help="Grove-Delta arm: B = no counters (default), C = with Grove-CM counters (adds the CPU dumps)")
    ap.add_argument("--shards", type=int, default=1, choices=range(1, 9), metavar="1-8",
                    help="arm C only: parallel Grove-CM learners (1 = one learner, as the 8M run)")
    ap.add_argument("--max-usd", type=float, default=25.0)
    ap.add_argument("--cap-a", type=float, default=0.0, help="override arm A's cap in dollars")
    ap.add_argument("--cap-g", "--cap-c", dest="cap_g", type=float, default=0.0,
                    help="override the Grove-Delta arm's cap in dollars")
    ap.add_argument("--g-micro", "--c-micro", dest="g_micro", type=int, default=8,
                    help="Grove-Delta windows per forward pass (memory)")
    ap.add_argument("--no-bench", action="store_true", help="allow --confirm without `check`'s measured speeds")
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args(argv)
    g = a.grove
    print(costs.table(a.tokens, a.shards, grove=g))
    bench = None
    if modal is not None:
        try:
            v = modal.Volume.from_name(APP)
            bench = json.loads(b"".join(v.read_file("w/bench.json")))
        except Exception:
            bench = None
    measured = bool(bench and "A" in bench and g in bench)
    if measured:
        a_tok_s = bench["A"]["tokens_per_s"]
        rel = bench["A"]["tokens_per_s"] / bench[g]["tokens_per_s"]
        e = costs.estimate(a.tokens, a_tok_s, rel, a.shards, grove=g)
        fits = costs.tokens_for_budget(a.max_usd, a_tok_s, rel, a.shards, grove=g)
        print(f"\nMeasured by `check` (fla: {bench.get('fla')}): A {a_tok_s:,.0f} tokens/s -> {e['a_hours']:.1f} h; "
              f"{g} {rel:.2f}x A's time -> {e['g_hours']:.1f} h. Projected total ${e['total_usd']:.2f}, wall "
              f"~{e['wall_hours']:.0f} h. Tokens per arm that fit ${a.max_usd:.0f}: {fits / 1e9:.2f}B.")
    else:
        print("\n(no `check` results on the volume yet: the table above is assumptions only; using the middle row)")
        e = costs.estimate(a.tokens, *costs.MIDDLE, a.shards, grove=g)
    rem = max(0.0, a.max_usd - e["fixed_usd"])
    share_a = e["a_usd"] / (e["a_usd"] + e["g_usd"])
    cap_a = a.cap_a or rem * share_a
    cap_g = a.cap_g or rem * (1 - share_a)
    print(f"\nBudget ${a.max_usd:.2f}: CPU prep and summary ~${e['fixed_usd']:.2f}; arm caps A ${cap_a:.2f}, "
          f"{g} ${cap_g:.2f} (each arm stops itself, checkpoint kept, if its projected cost passes its cap).")
    if a.cmd != "launch" or not a.confirm:
        print("Not launched. Add --confirm to `launch` to start the paid run (after `modal deploy`).")
        return
    if modal is None:
        raise SystemExit("modal is not installed: pip install modal && modal token new")
    if not measured and not a.no_bench:
        raise SystemExit("Not launched: run `modal run gdelta/gpt2/modal_gpt2.py::check` first so the token budget "
                         "rests on measured speeds (or pass --no-bench).")
    if measured and e["total_usd"] > a.max_usd:
        raise SystemExit(f"Not launched: the measured projection ${e['total_usd']:.2f} is above --max-usd "
                         f"{a.max_usd:.0f}; use --tokens {fits:.3g} or raise --max-usd.")
    fn = modal.Function.from_name(APP, "prep_data")
    call = fn.spawn(a.tokens, a.shards, cap_a, cap_g, a.g_micro, g)
    print(f"Launched: prep_data call {call.object_id} (arms A and {g}). Follow it at https://modal.com/apps (app "
          f"{APP}); logs are also written to the volume ({APP}:/w/*.log).")


if __name__ == "__main__":
    launch()
