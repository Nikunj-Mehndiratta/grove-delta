"""
costs.py - Modal cost estimate for the GPT-2-small vs Grove-Delta run (no torch needed, so the launcher can print it).

Prices: https://modal.com/pricing, read 2026-11-24: A100 40 GB $0.000583/s, CPU $0.0000131 per physical core per
second, memory $0.00000222 per GiB per second; Volumes free up to 1 TiB/month; Starter plan $30/month free credit.

Throughput assumptions (replaced by `check`'s measured numbers once it has run, see README):
  arm A  nanoGPT's README: GPT-2 124M on "a single 8XA100 40GB node in about 4 days" for 600,000 iterations of
         491,520 tokens (config/train_gpt2.py: "total number of tokens be 300B") -> 300e9 / (4 * 86400 * 8)
         = about 108k tokens/s per A100-40GB. That is the slow end; current PyTorch (flash attention in SDPA) is
         usually faster, so 170k tokens/s is used as the fast end (an assumption, not a published number).
  arm B  (Grove-Delta, no counters; the default) time for the same text relative to arm A. Measured at 8M on a
         Kaggle T4 with fla's kernel (gdelta/results/analysis.md): 105 KB/s against A's 362 KB/s, 3.45x slower.
         At 124M the matmuls are a larger share of the work and per-step FLOPs are close to A's (about 250 GFLOP
         per 1024-token chunk for both, counted by hand), so the gap should shrink: 1.5x / 2.5x / 3.5x are used.
  arm C  (optional, counters) the same as B plus the Grove-CM dump on CPU (441 KB/s measured on this laptop,
         gcm/results/cm_profile_timing.json; 350 KB/s assumed on Modal), which C has to wait for.
"""
from __future__ import annotations

GPU_S = {"A100-40GB": 0.000583, "A100-80GB": 0.000694, "H100": 0.001097, "T4": 0.000164, "L4": 0.000222}
import os
MODAL_GPU = os.environ.get("GPT2_MODAL_GPU", "A100-40GB")     # GPU type for the Modal training functions
CPU_CORE_S = 0.0000131
MEM_GIB_S = 0.00000222
BYTES_PER_TOKEN = 4.3          # OpenWebText with GPT-2 BPE (prep measures the real value)

# container shapes used by modal_gpt2.py
PREP_CPU, PREP_MEM = 16, 32
CM_NARROW = (2, 8)               # prep_cm: one learner (cores, GiB)
CM_WIDE = (9, 24)                # prep_cm_wide: up to 8 learners in parallel
TRAIN_CPU, TRAIN_MEM = 4, 32

SCENARIOS = [("fast (A 170k tok/s, G = 1.5x A)", 170e3, 1.5), ("middle (A 140k, G = 2.5x A)", 140e3, 2.5),
             ("slow (A 108k, G = 3.5x A as at 8M)", 108e3, 3.5)]
MIDDLE = SCENARIOS[1][1:]


def container_usd_per_hour(cpu: float, mem_gib: float, gpu: str | None = None) -> float:
    return 3600 * (cpu * CPU_CORE_S + mem_gib * MEM_GIB_S + (GPU_S[gpu] if gpu else 0.0))


def train_usd_per_hour(gpu: str = MODAL_GPU) -> float:
    return container_usd_per_hour(TRAIN_CPU, TRAIN_MEM, gpu)


def estimate(tokens: float = 2.5e9, a_tok_s: float = 140e3, g_rel: float = 2.5, shards: int = 1,
             cm_bytes_s: float = 350e3, gpu: str = MODAL_GPU, prep_hours: float = 1.0, grove: str = "B") -> dict:
    """grove: "B" (no counters, the default) or "C" (with Grove-CM counters, which adds the CPU dump step)."""
    nbytes = tokens * BYTES_PER_TOKEN
    a_train_h = tokens / a_tok_s / 3600
    a_h = a_train_h + 0.35                                            # compile, eval, OpenAI reference eval
    g_h = a_train_h * g_rel + 0.4                                     # kernel check, eval
    rows = {"prep_data (16 CPU)": (prep_hours, container_usd_per_hour(PREP_CPU, PREP_MEM) * prep_hours)}
    cm_h = 0.0
    if grove == "C":
        cm_h = nbytes / cm_bytes_s / 3600 / shards + 0.4             # + warm-up, frozen and eval-set dumps
        rows[f"prep_cm ({shards} shard(s))"] = (cm_h, container_usd_per_hour(*(CM_NARROW if shards == 1 else
                                                                                 CM_WIDE)) * cm_h)
    rows[f"arm A on {gpu}"] = (a_h, train_usd_per_hour(gpu) * a_h)
    rows[f"arm {grove} on {gpu}"] = (g_h, train_usd_per_hour(gpu) * g_h)
    rows["summary (CPU)"] = (0.2, container_usd_per_hour(2, 8) * 0.2)
    total = sum(v[1] for v in rows.values())
    wall = prep_hours + max(a_h, cm_h + g_h) + 0.2
    fixed = sum(v[1] for k, v in rows.items() if not k.startswith("arm "))
    return {"rows": rows, "total_usd": total, "wall_hours": wall, "tokens": tokens, "bytes": nbytes,
            "a_tok_s": a_tok_s, "g_rel": g_rel, "grove": grove, "a_usd": rows[f"arm A on {gpu}"][1],
            "g_usd": rows[f"arm {grove} on {gpu}"][1], "fixed_usd": fixed,
            "a_hours": a_h, "g_hours": g_h}


def table(tokens: float = 2.5e9, shards: int = 1, gpu: str = MODAL_GPU, grove: str = "B") -> str:
    extra = f", Grove-CM dump in {shards} shard(s)" if grove == "C" else ""
    lines = [f"Estimated Modal cost for {tokens / 1e9:.2f}B GPT-2 tokens per arm (~{tokens * BYTES_PER_TOKEN / 1e9:.1f}"
             f" GB of text), arms A + {grove}{extra}, {gpu}:",
             f"  scenario                              arm A h  arm {grove} h  total $   wall h"]
    for name, a, g in SCENARIOS:
        e = estimate(tokens, a, g, shards, gpu=gpu, grove=grove)
        lines.append(f"  {name:38s}{e['a_hours']:7.1f}  {e['g_hours']:7.1f}  {e['total_usd']:7.2f}  "
                     f"{e['wall_hours']:7.1f}")
    lines.append(f"  GPU container rate: ${train_usd_per_hour(gpu):.3f}/h ({TRAIN_CPU} CPU + {TRAIN_MEM} GiB + {gpu}).")
    return "\n".join(lines)


def tokens_for_budget(usd: float, a_tok_s: float = MIDDLE[0], g_rel: float = MIDDLE[1], shards: int = 1,
                      grove: str = "B") -> float:
    lo, hi = 1e7, 1e11
    for _ in range(60):
        mid = (lo + hi) / 2
        ok = estimate(mid, a_tok_s, g_rel, shards, grove=grove)["total_usd"] <= usd
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo


if __name__ == "__main__":
    for tok in (1.7e9, 2.5e9):
        print(table(tok), "\n")
    for usd in (25, 30):
        fits = [f"{tokens_for_budget(usd, a, g) / 1e9:.2f}B" for _, a, g in SCENARIOS]
        print(f"tokens per arm that fit ${usd} (fast / middle / slow): {' / '.join(fits)}")
    print("\nFor reference, the optional counters arm C instead of B, 2.5B tokens:")
    print(table(2.5e9, grove="C"))
