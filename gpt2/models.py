"""
models.py - the two arms of the GPT-2-small same-data comparison, plus a loader for OpenAI's GPT-2 weights.

  Arm A  GPT        GPT-2 small as nanoGPT trains it (https://github.com/karpathy/nanoGPT, model.py + train.py):
                    12 layers, 12 heads, n_embd 768, block 1024, vocab 50304 (50257 padded to a multiple of 64),
                    learned position embeddings, LayerNorm and Linear without bias (train.py: bias = False),
                    GELU MLP of width 4*n_embd, dropout 0, token embedding tied to the output head, weights
                    initialised N(0, 0.02) and the two residual projections N(0, 0.02 / sqrt(2 * n_layer)).
  Arm B  GroveDelta(counters=False) from gdelta/gdelta/model.py, imported unchanged, at d=768, 15 layers, 6 heads
                    (head size 128): 120.5M dense parameters against GPT-2 small's 124.4M (16 layers would be
                    128.2M, 3% above A; 15 layers is 3% below, so B is never given more weights than A). The
                    default Grove-Delta arm, since rule K1 fired at 8M (C 0.620 vs B 0.601 bpb).
  Arm C  GroveDelta(counters=True), the same size plus Grove-CM features and the bitwise mixer. Optional, off by
                    default; it needs the Grove-CM dumps (prep-cm).
  Ref    GPT(bias=True, vocab 50257) loaded from openai-community/gpt2's model.safetensors (MIT licence) - not a
                    trained arm, a calibration row scored by exactly the same evaluation code.

Everything else comes from gdelta.model (counter features, bit terms, the delta rule and its fla hook).
"""
from __future__ import annotations

import json, math, os, struct, time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gdelta import model as M

SMOKE = os.environ.get("GDELTA_SMOKE") == "1"
LN2 = M.LN2


def amp_dtype() -> torch.dtype:
    """nanoGPT train.py's rule: bfloat16 where the GPU has it, else float16 (with a GradScaler). GPT2_DTYPE=bf16|fp16
    overrides. Native bfloat16 needs compute capability 8.0 (A100); a T4 is 7.5. torch.cuda.is_bf16_supported() is
    not used because recent PyTorch also says yes to emulated bfloat16."""
    v = os.environ.get("GPT2_DTYPE", "auto")
    if v in ("bf16", "fp16"):
        return torch.bfloat16 if v == "bf16" else torch.float16
    ok = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if ok else torch.float16


# ---------------------------------------------------------------------------------------------------------------
# Arm A: GPT-2 small (nanoGPT's architecture, re-implemented with the same parameter names so OpenAI weights map 1:1)
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class GPTConfig:
    block_size: int = 1024          # nanoGPT train.py: block_size = 1024
    vocab_size: int = 50304         # nanoGPT model.py GPTConfig: 50257 padded up to a multiple of 64
    n_layer: int = 12               # train.py: n_layer = 12
    n_head: int = 12                # train.py: n_head = 12
    n_embd: int = 768               # train.py: n_embd = 768
    bias: bool = False              # train.py: bias = False ("a bit better and faster", model.py comment)


def gpt_config() -> GPTConfig:
    if SMOKE:
        return GPTConfig(block_size=64, vocab_size=50304, n_layer=2, n_head=2, n_embd=32)   # real GPT-2 ids fit
    return SIZES[SIZE][0]


class LayerNorm(nn.Module):
    def __init__(self, d: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c_attn = nn.Linear(c.n_embd, 3 * c.n_embd, bias=c.bias)
        self.c_proj = nn.Linear(c.n_embd, c.n_embd, bias=c.bias)
        self.h = c.n_head

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(c.n_embd, 4 * c.n_embd, bias=c.bias)
        self.c_proj = nn.Linear(4 * c.n_embd, c.n_embd, bias=c.bias)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.ln_1, self.attn = LayerNorm(c.n_embd, c.bias), CausalSelfAttention(c)
        self.ln_2, self.mlp = LayerNorm(c.n_embd, c.bias), MLP(c)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, c: GPTConfig | None = None):
        super().__init__()
        self.config = c = c or gpt_config()
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(c.vocab_size, c.n_embd), wpe=nn.Embedding(c.block_size, c.n_embd),
            h=nn.ModuleList(Block(c) for _ in range(c.n_layer)), ln_f=LayerNorm(c.n_embd, c.bias)))
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight          # weight tying, as nanoGPT model.py
        self.apply(self._init_weights)
        for n, p in self.named_parameters():
            if n.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def dense_params(self) -> int:
        return sum(p.numel() for p in self.parameters())             # tied weights counted once

    def non_embedding_params(self) -> int:
        """What nanoGPT prints as 'number of parameters' (position embeddings subtracted)."""
        return self.dense_params() - self.transformer.wpe.weight.numel()

    def forward(self, idx):
        T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for b in self.transformer.h:
            x = b(x)
        return self.lm_head(self.transformer.ln_f(x))


def adamw(net: nn.Module, lr: float, weight_decay: float, betas=(0.9, 0.95), device_type="cpu"):
    """nanoGPT configure_optimizers: every parameter with dim >= 2 decays, biases and norms do not; fused on CUDA.
    Used for both arms, so C's optimiser follows the same rule."""
    params = [p for p in net.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    other = [p for p in params if p.dim() < 2]
    kw = {"fused": True} if device_type == "cuda" else {}
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": other, "weight_decay": 0.0}], lr=lr, betas=betas, **kw)


# ---------------------------------------------------------------------------------------------------------------
# OpenAI GPT-2 small weights (reference row). The safetensors format is parsed directly: 8-byte header length,
# a JSON header, then raw little-endian tensors.
# ---------------------------------------------------------------------------------------------------------------

def read_safetensors(path) -> dict[str, torch.Tensor]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    dt = {"F32": np.float32, "F16": np.float16, "BF16": None}
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        buf = np.asarray(raw[base + s: base + e])
        if v["dtype"] == "BF16":
            t = torch.from_numpy(buf.view(np.int16).copy()).view(torch.bfloat16).float()
        else:
            t = torch.from_numpy(buf.view(dt[v["dtype"]]).copy()).float()
        out[k] = t.reshape(v["shape"])
    return out


def load_openai_gpt2(path) -> GPT:
    """nanoGPT from_pretrained's mapping: HF Conv1D weights are transposed relative to nn.Linear."""
    sd = {k.removeprefix("transformer."): v for k, v in read_safetensors(path).items()}
    n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("h."))
    vocab, d = sd["wte.weight"].shape
    c = GPTConfig(block_size=sd["wpe.weight"].shape[0], vocab_size=vocab, n_layer=n_layer, n_head=12 if d == 768 else
                  max(1, d // 64), n_embd=d, bias=True)
    net = GPT(c)
    own = net.state_dict()
    transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
    loaded = 0
    for k, v in sd.items():
        if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"):
            continue                                                  # causal-mask buffers
        key = "transformer." + k
        if key not in own:
            continue
        if k.endswith(transposed):
            v = v.t()
        assert own[key].shape == v.shape, (key, own[key].shape, v.shape)
        own[key].copy_(v)
        loaded += 1
    net.load_state_dict(own)
    expected = len([k for k in own if not k.startswith("lm_head")])
    assert loaded == expected, f"loaded {loaded} tensors, expected {expected}"
    return net


# ---------------------------------------------------------------------------------------------------------------
# Arms B and C: GroveDelta(counters=False / True), imported unchanged
# ---------------------------------------------------------------------------------------------------------------

G_SIZE = dict(d=768, layers=15, heads=6)                              # B 120.5M dense, C slightly more
C_SIZE = G_SIZE                                                       # old name

# The size ladder (GPT2_SIZE). A's shapes are GPT-2-style (head size 64); B keeps head size 128 and takes the most
# layers whose dense parameters stay at or below A's total, the same rule as at 124M. Dense parameters (A / B):
#   124m  124.37M / 120.52M     51m  51.45M / 51.21M     30m  30.33M / 30.29M     16m  16.29M / 15.53M
# A GPT-2 below ~16M is mostly its 50,304 x d token table (at d=128 the table alone is 6.4M of 7.4M), so 16m is
# the smallest rung. Non-embedding parameters (A without its token and position tables, B without its 256-row
# byte table) are reported too; see non_embedding().
SIZES = {
    "124m": (GPTConfig(), G_SIZE),
    "51m": (GPTConfig(n_layer=8, n_head=8, n_embd=512), dict(d=512, layers=14, heads=4)),
    "30m": (GPTConfig(n_layer=6, n_head=6, n_embd=384), dict(d=384, layers=15, heads=3)),
    "16m": (GPTConfig(n_layer=4, n_head=4, n_embd=256), dict(d=256, layers=17, heads=2)),
}
SIZE = os.environ.get("GPT2_SIZE", "124m")
assert SIZE in SIZES, f"GPT2_SIZE must be one of {list(SIZES)}"
TAG = "" if SIZE == "124m" else f"_{SIZE}"                            # file-name suffix: ckpt_A_30m.pt, eval_B_16m.json


S_SIZE = {"124m": dict(d=768, layers=14), "51m": dict(d=512, layers=13), "30m": dict(d=384, layers=13),
          "16m": dict(d=256, layers=16)}      # SpaceByte: L_local = L_global, dense <= GPT-2 (124.10M/51.27M/28.87M/15.81M)


def make_spacebyte():
    """Arm S: SpaceByte (gpt2/spacebyte.py) at GPT-2's width for this size."""
    from .spacebyte import SpaceByte
    if SMOKE:
        return SpaceByte(d=32, layers=2, head_dim=16)
    return SpaceByte(**S_SIZE[SIZE])


def non_embedding(net) -> int:
    """Kaplan et al.'s count: GPT without its token and position tables (the tied head is the token table), Grove-Delta
    without its byte table (its hashed n-gram rows are already outside dense_params())."""
    if isinstance(net, GPT):
        return net.dense_params() - net.transformer.wte.weight.numel() - net.transformer.wpe.weight.numel()
    return net.dense_params() - net.emb.weight.numel()          # Grove-Delta and SpaceByte: minus the byte table


def make_grove_delta(counters: bool = False) -> M.GroveDelta:
    if SMOKE:
        return M.GroveDelta(d=32, layers=2, heads=2, counters=counters, ngram_rows=256)
    return M.GroveDelta(counters=counters, **SIZES[SIZE][1])


def make_grove_mem(kind: str = "anchor"):
    """Arms M (kind 'anchor') and G (kind 'grid'): B plus a memory (gpt2/memory.py), at this size's B shape.
    GPT2_MEM_LAYERS / GPT2_MEM_SLOTS / GPT2_MEM_GRID override the defaults."""
    from .memory import GroveDeltaMem, mem_settings
    st = mem_settings()
    if SMOKE:
        return GroveDeltaMem(kind=kind, d=32, layers=st.get("layers", 2), heads=2, ngram_rows=256, slots=64, dk=16,
                             grid_heads=2, grid_side=6, dv=16)
    cfg = dict(SIZES[SIZE][1])
    cfg["layers"] = st.get("layers", cfg["layers"])
    return GroveDeltaMem(kind=kind, slots=st["slots"], grid_heads=st["grid_heads"], grid_side=st["grid_side"], **cfg)


def make_grove_recall():
    """Arm K: B plus the recall layer (gpt2/recall.py), at this size's B shape (3,078 extra parameters at 16m)."""
    from .recall import GroveDeltaRecall
    if SMOKE:
        return GroveDeltaRecall(d=32, layers=2, heads=2, ngram_rows=256)
    return GroveDeltaRecall(**SIZES[SIZE][1])


def make_grove_slots():
    """Arm P: arm K plus the hashed slot memory (gpt2/slots.py) after the middle delta-rule block."""
    from .slots import GroveDeltaSlots
    if SMOKE:
        return GroveDeltaSlots(d=32, layers=2, heads=2, ngram_rows=256, slot_dh=16)
    return GroveDeltaSlots(**SIZES[SIZE][1])


FAST = {x for x in os.environ.get("GPT2_FAST", "").split(",") if x}


def apply_fast(net, flags=None):
    """Speed options for the Grove-Delta arms (B, M, G), GPT2_FAST=comma list; the first three compute the same model:
      hgrn     minGRU scans through flash-linear-attention's fused HGRN kernel (gdelta/gdelta/fast.py; 8M: matches the
               log-space scan to 2.4e-4) instead of fp32 logcumsumexp
      pool     patch pooling by cumulative index instead of sorting every position (fast.py)
      bucket   patch count padded to a multiple of 64 (and byte windows to 512, in the pipeline) so compiled code sees
               few shapes; the padding sits after every real position, so causal blocks never let it reach one
      compile  torch.compile on the plain-PyTorch parts (embeddings, n-grams, projections, head, each delta-rule block);
               the modules keep their class, so checkpoints are unchanged
      mm       the delta rule as chunked matrix products on cuBLAS (fast.gdr_chunk, exact to 6.7e-8 at 8M) instead of
               flash-linear-attention's Triton kernels, which are tuned for newer GPUs than the T4
    """
    flags = FAST if flags is None else set(flags)
    if not flags or not isinstance(net, M.GroveDelta):
        return net
    from gdelta import fast
    if "bucket" in flags and not getattr(fast._pool, "bucketed", False):
        base_pool = fast._pool

        def bucketed(enc, bnd):
            pv, cum = base_pool(enc, bnd)
            P = pv.shape[1]
            Pb = max(64, (P + 63) // 64 * 64)
            return (F.pad(pv, (0, 0, 0, Pb - P)) if Pb > P else pv), cum
        bucketed.bucketed = True
        fast._pool = bucketed
    fast.enable(hgrn="hgrn" in flags, pool=bool({"pool", "bucket"} & flags))
    if "mm" in flags:
        M.FLA["fn"] = fast.mm_fn
    mode = os.environ.get("SIM_COMPILE_MODE") or None      # e.g. reduce-overhead (CUDA graphs)
    if "compile_all" in flags:                             # the whole forward as one compiled function (graph breaks at
        import torch._dynamo                               # the patch count); fuses the byte-level elementwise work
        torch._dynamo.config.cache_size_limit = 64
        net._eager_forward = net.forward                   # held-out scoring runs uncompiled (sim.evaluate): the
        net.forward = torch.compile(net.forward, mode=mode)  # compiled no-grad graph gave nan bpb on a T4 (fair v5)
    elif "compile" in flags:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = 64
        for name in ("emb", "ngram", "enc_out", "ctx", "head"):
            mod = getattr(net, name, None)
            if mod is not None:
                mod.forward = torch.compile(mod.forward, mode=mode)
        for blk in net.blocks:
            blk.forward = torch.compile(blk.forward, mode=mode)
    if mode == "reduce-overhead" and ({"compile", "compile_all"} & flags):
        inner = net.forward                                # CUDA graphs reuse their output buffers: start a new step

        def forward(*a, **k):                              # per forward, so the previous call's outputs are not
            torch.compiler.cudagraph_mark_step_begin()     # read after being overwritten (its backward runs first)
            return inner(*a, **k)
        net.forward = forward
    return net


def c_terms(net: M.GroveDelta, x: torch.Tensor, cm: torch.Tensor | None, tmask: torch.Tensor):
    """Arm B or C on padded windows. x [B,L] bytes, cm [B,L,8] Grove-CM p's for those bytes (None for arm B),
    tmask [B,L-1] marks which next-byte targets count (position j predicts byte j+1). Returns per-target loss bits
    (mixed for C; for B the network's own bits), network-only bits, the network logits and the targets (all for the
    masked positions only, flattened)."""
    feats = M.counter_features(x, cm) if net.counters else None
    logits = net(x[:, :-1], feats).reshape(-1, 256)
    sel = tmask.reshape(-1)
    lg = logits[sel].float()
    y = x[:, 1:].reshape(-1)[sel]
    if not net.counters:
        nn_bits = F.cross_entropy(lg, y, reduction="none") / LN2
        return nn_bits, nn_bits, lg, y
    cmn = cm[:, 1:].reshape(-1, 8)[sel]
    z, _ = net.bit_terms(lg, y, cmn)
    mixed = F.binary_cross_entropy_with_logits(z, M.byte_bits(y).float(), reduction="none").sum(-1) / LN2
    nn_bits = F.cross_entropy(lg, y, reduction="none") / LN2
    return mixed, nn_bits, lg, y


# ---------------------------------------------------------------------------------------------------------------
# flash-linear-attention's chunked gated delta rule, checked against the plain recurrence on this GPU
# ---------------------------------------------------------------------------------------------------------------

def enable_fla():
    """Route gdelta.model.gated_delta_rule to fla's chunk kernel, in the training's 16-bit type (bfloat16 on an A100,
    float16 on a T4, as the 8M Kaggle run)."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    dt = amp_dtype()

    def fn(q, k, v, g, beta, scale=1.0, output_final_state=False):
        q, k, v, beta = (t.to(dt).contiguous() for t in (q, k, v, beta))
        g = g.float().contiguous()
        try:                       # current fla: [B, T, H, D] is the only layout, and passing head_first raises
            return chunk_gated_delta_rule(q, k, v, g, beta, scale=scale, output_final_state=output_final_state)
        except Exception:          # older fla: head_first defaulted to True, so ask for [B, T, H, D] explicitly
            return chunk_gated_delta_rule(q, k, v, g, beta, scale=scale, output_final_state=output_final_state,
                                          head_first=False)
    M.FLA["fn"] = fn


def kernel_check(dev) -> dict:
    """Forward and gradients of fla's kernel against gdelta.model's recurrence (on the same 16-bit-rounded inputs), at
    the Grove-Delta arms' head size, plus the speed of both at a training-like length. Verdict: use fla only if it
    matches and is faster. Same idea as `kernel-check` in gdelta/gdelta/run.py, extended to gradients."""
    H, D = G_SIZE["heads"], G_SIZE["d"] // G_SIZE["heads"]
    torch.manual_seed(0)

    def inputs(B, T):
        q = F.normalize(torch.randn(B, T, H, D, device=dev), dim=-1) * D ** -0.5
        k = F.normalize(torch.randn(B, T, H, D, device=dev), dim=-1)
        v = torch.randn(B, T, H, D, device=dev)
        g = -torch.rand(B, T, H, device=dev) * 0.2
        beta = torch.rand(B, T, H, device=dev)
        r = lambda t: t.to(amp_dtype()).float()                      # noqa: E731
        return r(q), r(k), r(v), g, r(beta)

    out = {"fla_ok": False}
    q, k, v, g, beta = inputs(2, 256)
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    ref, _ = M.gdr_recurrent(*leaves, g, beta)
    ref.square().sum().backward()
    ref_grads = [t.grad.clone() for t in leaves]

    def timed(n=3, B=8, T=900):
        qq, kk, vv, gg, bb = inputs(B, T)
        ls = [t.clone().requires_grad_() for t in (qq, kk, vv)]
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            o = M.gated_delta_rule(*ls, gg, bb)
            o.square().mean().backward()
        torch.cuda.synchronize()
        return (time.time() - t0) / n

    out["plain_seconds"] = timed(n=1)
    try:
        enable_fla()
        leaves2 = [t.clone().requires_grad_() for t in (q, k, v)]
        got = M.gated_delta_rule(*leaves2, g, beta)
        got.square().sum().backward()
        scale = ref.abs().max().item()
        out["fla_fwd_rel_err"] = (got - ref).abs().max().item() / scale
        out["fla_grad_rel_err"] = max((a.grad - b).abs().max().item() / max(b.abs().max().item(), 1e-6)
                                      for a, b in zip(leaves2, ref_grads))
        out["fla_seconds"] = timed()
        out["fla_ok"] = out["fla_fwd_rel_err"] < 2e-2 and out["fla_grad_rel_err"] < 5e-2
    except Exception as e:                                            # no fla, no kernel for this GPU, ...
        out["fla_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        M.FLA["fn"] = None
    out["use_fla"] = bool(out["fla_ok"] and out.get("fla_seconds", 9e9) < out["plain_seconds"])
    return out
