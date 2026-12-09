"""One profile_t4.py variant in its own process (so settings read at import time, compile caches and memory peaks
do not leak between variants). Prints a few report lines and one 'RESULT {json}' line."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ARM, VAR = os.environ["PROFILE_ARM"], os.environ["PROFILE_VAR"]
STEPS = int(os.environ.get("PROFILE_STEPS", "10"))

from gpt2.fair import COMMON, SCALES  # noqa: E402  (plain dicts; importing fair runs nothing)

env = dict(COMMON, **SCALES["16m"], SIM_AMP="fp16", SIM_LR="4e-3", SIM_MUON_REL="5", SIM_TABLE_WD="0",
           SIM_TABLE_LR="3", SIM_CKPT_EVERY="0")
TOK = VAR.split("_")                     # e.g. "m16c_wpp2": whole batch + compile, two words per patch
if TOK[0] == "micro16" or TOK[0].startswith("m16"):
    env["SIM_MICRO"] = "16"
for t in TOK[1:]:
    if t.startswith("wpp"):
        env["SIM_WPP"] = t[3:]
env.update(json.loads(os.environ.get("PROFILE_SET", "{}")))
os.environ.update(env)

USE_FLA = VAR == "hgrn" or "fla" in TOK[0]
if USE_FLA:                                   # flash-linear-attention: the kernels live in the fla-core package
    def _have():
        try:
            import fla.ops.gated_delta_rule  # noqa: F401
            import fla.ops.hgrn  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False
    if not _have():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "fla-core", "flash-linear-attention"])
    if not _have():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fla-core"])
    print("fla available:", _have(), flush=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile, record_function  # noqa: E402

from gpt2 import improve, sim  # noqa: E402

DEV = sim.DEV
CUDA = DEV.type == "cuda"
sync = torch.cuda.synchronize if CUDA else (lambda: None)

torch.manual_seed(0)                                                 # the same weights in every variant
net = sim.make(ARM).to(DEV)
if ARM != "A":
    from gdelta import fast, model as M
    from gpt2.models import apply_fast
    import gpt2.recall as R
    COMPILE = TOK[0] == "compile" or TOK[0].endswith("c")
    flags = {"pool"} | ({"bucket", "compile"} if COMPILE else set()) | ({"hgrn"} if USE_FLA else set())
    apply_fast(net, flags)
    if "fla" in TOK[0]:                                                  # fla's fused delta-rule kernel (float16 on a T4)
        from gpt2.models import enable_fla
        enable_fla()                                                  # model.gated_delta_rule dispatches to it
    else:
        M.gated_delta_rule = lambda q, k, v, g, beta, chunk=64: fast.gdr_chunk(q, k, v, g, beta)[0]   # as sim.py
    if VAR == "no_recall":
        def _none(x, orders=R.ORDERS):
            return torch.full((*x.shape, len(orders)), R.NONE, dtype=torch.long, device=x.device)
        R.match_predictions = _none
opt = improve.make_optimizer(net, sim.LR)
scaler = torch.amp.GradScaler("cuda") if sim.AMP else None
train = sim.Data("train")
order = np.random.default_rng(1337).permutation(train.n)
B, MICRO = sim.BATCH, sim.MICRO or sim.BATCH


def step(i, times=None):
    ks = order[(i * B) % train.n: (i * B) % train.n + B]
    nb = train.target_bytes(ks)
    opt.zero_grad(set_to_none=True)
    for j in range(0, len(ks), MICRO):
        sync(); t = time.perf_counter()
        with record_function("phase:forward"):
            loss = sim.bits(net, ARM, train, ks[j:j + MICRO]) / nb
        sync(); t2 = time.perf_counter()
        with record_function("phase:backward"):
            (scaler.scale(loss) if scaler is not None else loss).backward()
        sync(); t3 = time.perf_counter()
        if times is not None:
            times["fwd"] += t2 - t; times["bwd"] += t3 - t2
    sync(); t = time.perf_counter()
    with record_function("phase:optimiser"):
        subs = getattr(opt, "opts", [opt])
        if scaler is not None:
            for o in subs:
                scaler.unscale_(o)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if scaler is not None:
            for o in subs:
                scaler.step(o)
            scaler.update()
        else:
            opt.step()
    sync()
    if times is not None:
        times["opt"] += time.perf_counter() - t


# the same first batch and weights in every variant: its loss shows whether a speed change also changed the maths
with torch.no_grad():
    ks0 = order[:B]
    loss0 = sum(sim.bits(net, ARM, train, ks0[j:j + 4]).item() for j in range(0, B, 4)) / train.target_bytes(ks0)
print(f"first-batch bpb with the initial weights: {loss0:.6f}", flush=True)


def first_batch_bpb():
    with torch.no_grad():
        return sum(sim.bits(net, ARM, train, ks0[j:j + 4]).item() for j in range(0, B, 4)) / train.target_bytes(ks0)


for i in range(3):                                                  # warm-up (and compilation)
    step(i)
if CUDA:
    torch.cuda.reset_peak_memory_stats()
times = {"fwd": 0.0, "bwd": 0.0, "opt": 0.0}
sync(); t0 = time.perf_counter()
for i in range(3, 3 + STEPS):
    step(i, times)
sync()
s_step = (time.perf_counter() - t0) / STEPS
loss_after = first_batch_bpb()                                       # after 3 + STEPS training steps
print(f"first-batch bpb after {3 + STEPS} steps: {loss_after:.6f}", flush=True)
res = {"loss0": loss0, "loss_after": loss_after, "s_step": s_step, "s_fwd": times["fwd"] / STEPS, "s_bwd": times["bwd"] / STEPS, "s_opt": times["opt"] / STEPS,
       "mem_gb": torch.cuda.max_memory_allocated() / 1e9 if CUDA else 0.0,
       "params": sum(p.numel() for p in net.parameters()), "micro": MICRO}

# regions: forward time per part (only for the two base variants)
if VAR == "base":
    def wrap(obj, attr, name):
        f = getattr(obj, attr)

        def w(*a, **k):
            with record_function(name):
                return f(*a, **k)
        setattr(obj, attr, w)
    if ARM == "A":
        for name, mod in net.named_modules():
            last = name.split(".")[-1]
            if last in ("attn", "mlp", "lm_head", "wte", "wpe", "ln_f"):
                wrap(mod, "forward", f"part:{last}")
    else:
        for name in ("emb", "ngram", "enc", "enc_out", "ctx", "head", "core_in", "core_out"):
            wrap(getattr(net, name), "forward", f"part:{name}")
        for i, mod in enumerate(net.dec):
            wrap(mod, "forward", "part:dec_minGRU")
        for blk in net.blocks:
            wrap(blk.mlp, "forward", "part:block_mlp")
        wrap(M, "gated_delta_rule", "part:delta_rule")
        wrap(R, "match_predictions", "part:recall_match")
        wrap(fast, "_pool", "part:patch_pool")
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if CUDA else [])
    with profile(activities=acts) as prof:
        for i in range(3 + STEPS, 5 + STEPS):
            step(i)
    ka = prof.key_averages()
    dev_t = lambda e: getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0) or 0  # noqa: E731
    cpu_t = lambda e: e.cpu_time_total                                                               # noqa: E731
    pick = dev_t if CUDA else cpu_t
    rows = sorted(((e.key, pick(e) / 2e3) for e in ka if e.key.startswith(("part:", "phase:"))), key=lambda r: -r[1])
    res["regions_ms_per_step"] = {k: round(v, 2) for k, v in rows}
    print("time per step by region (ms, " + ("CUDA" if CUDA else "CPU") + "):")
    for k, v in rows:
        print(f"  {k:24s} {v:9.2f}")
    try:
        table = ka.table(sort_by="self_cuda_time_total" if CUDA else "self_cpu_time_total", row_limit=15)
    except Exception:  # noqa: BLE001
        table = ka.table(sort_by="self_device_time_total" if CUDA else "self_cpu_time_total", row_limit=15)
    print("top kernels over 2 steps:")
    print(table)

print("RESULT " + json.dumps(res), flush=True)
