"""
model.py - the three learned arms of the Grove-Delta falsification run (reports/Grove native sequence model.md).

  GroveDelta(counters=False)  arm B: bytes -> hashed n-gram tables + 1 minGRU encoder -> patches (end at a space or
                              newline, at most 8 bytes) -> 8 gated delta-rule blocks once per patch -> 2 minGRU
                              decoder layers once per byte -> 256-way next byte
  GroveDelta(counters=True)   arm C: the same, plus Grove-CM's per-byte features as input, and the loss taken after a
                              small trainable mixer combines the network's bit predictions with Grove-CM's
  Transformer                 arm A: Llama-style BPE transformer (RMSNorm, RoPE, SwiGLU, tied embeddings)

Grove-CM's dump gives, for every bit, p = P(bit = 1) * 4096 predicted before the bit is seen (8 per byte, MSB first).
Everything here is plain PyTorch; the delta rule runs as a recurrence checkpointed in chunks, or through
flash-linear-attention's kernel when the notebook's kernel check says it matches.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

LN2 = math.log(2.0)
N_FEAT = 10
FLA = {"fn": None}                       # set by the notebook's kernel check to fla's chunk_gated_delta_rule


# ---------------------------------------------------------------------------------------------------------------
# Counter features and bit utilities
# ---------------------------------------------------------------------------------------------------------------

def stretch(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return torch.log(p) - torch.log1p(-p)


def byte_bits(x: torch.Tensor) -> torch.Tensor:
    """[..] bytes -> [.., 8] bits, most significant first."""
    shifts = torch.arange(7, -1, -1, device=x.device)
    return (x.unsqueeze(-1) >> shifts) & 1


def counter_features(x: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
    """Features for position t (which predicts byte t+1), from Grove-CM's dump. x [B,T+1] bytes, cm [B,T+1,8] 12-bit
    p's for those bytes. Uses only what is known after byte t: how well the counters predicted each bit of byte t,
    their surprisal on it, and their probability for the first bit of byte t+1 (predicted before any of it is seen)."""
    p = cm.float() / 4096.0
    bits = byte_bits(x)
    path = torch.where(bits == 1, p, 1 - p).clamp(1 / 4096, 1 - 1 / 4096)          # p of the actual bit
    cur = stretch(path[:, :-1]) / 8.0                                               # [B,T,8]
    surpr = (-torch.log2(path[:, :-1])).sum(-1, keepdim=True) / 8.0                 # [B,T,1]
    nxt = stretch(p[:, 1:, :1]) / 8.0                                               # [B,T,1]
    return torch.cat([cur, surpr, nxt], -1)


def bit_logits_from_bytes(logp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact conditional bit logits along each target byte's path. logp [N,256] log-probs, y [N] -> [N,8] (logit of
    bit = 1 given the earlier bits of the same byte)."""
    out = []
    for k in range(8):
        g = logp.view(-1, 1 << k, 2, 1 << (7 - k)).logsumexp(-1)                  # [N, 2^k, 2]
        pref = (y >> (8 - k)) if k else torch.zeros_like(y)
        pair = g.gather(1, pref.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)        # [N,2]
        out.append(pair[:, 1] - pair[:, 0])
    return torch.stack(out, -1)


def boundaries(x: torch.Tensor, max_patch: int = 8) -> torch.Tensor:
    """True where byte t ends a patch: a space or newline, or 8 bytes since the last one."""
    sp = (x == 32) | (x == 10)
    T = x.shape[-1]
    idx = torch.arange(T, device=x.device).expand_as(x)
    last = torch.where(sp, idx, torch.full_like(idx, -1)).cummax(-1).values
    run = idx - last
    return sp | ((last < 0) & ((idx + 1) % max_patch == 0)) | ((last >= 0) & (run % max_patch == 0) & (run > 0))


# ---------------------------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, 2 * hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        a, b = self.w1(x).chunk(2, -1)
        return self.w2(F.silu(a) * b)


class HashNgram(nn.Module):
    """BLT-style hashed byte n-gram embeddings: for each order n, a hash of the n bytes ending at t picks a row."""

    def __init__(self, orders=(3, 4, 5, 6), rows: int = 1 << 16, dim: int = 64, out: int = 256):
        super().__init__()
        self.orders, self.rows = tuple(orders), rows
        self.tables = nn.ModuleList(nn.Embedding(rows, dim) for _ in self.orders)
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.02)
        self.proj = nn.Linear(dim, out, bias=False)

    def forward(self, x):
        M, P = 2147483647, 1000003
        acc = torch.zeros_like(x)
        total = 0
        for n in range(1, max(self.orders) + 1):
            shifted = F.pad(x, (n - 1, 0), value=0)[:, : x.shape[1]] if n > 1 else x
            acc = (acc * P + shifted + 1) % M
            if n in self.orders:
                idx = ((acc + n * 104729) * 2654435761 % M) % self.rows
                total = total + self.tables[self.orders.index(n)](idx)
        return self.proj(total)


def _log_g(x):
    return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))


class MinGRU(nn.Module):
    """minGRU (Feng et al. 2024): h_t = (1 - z_t) h_{t-1} + z_t g(h~_t), computed with a log-space parallel scan."""

    def __init__(self, d_in: int, d: int):
        super().__init__()
        self.lin = nn.Linear(d_in, 2 * d)

    def forward(self, x):
        k, hh = self.lin(x).float().chunk(2, -1)
        log_a = -F.softplus(k)                       # log(1 - z)
        log_b = -F.softplus(-k) + _log_g(hh)         # log(z * g(h~))
        a_star = torch.cumsum(log_a, 1)
        h = torch.exp(a_star + torch.logcumsumexp(log_b - a_star, 1))
        return h.to(x.dtype)

    def reference(self, x):
        """Sequential version, for tests."""
        k, hh = self.lin(x).float().chunk(2, -1)
        z = torch.sigmoid(k)
        g = torch.where(hh >= 0, hh + 0.5, torch.sigmoid(hh))
        h = torch.zeros_like(z[:, 0])
        out = []
        for t in range(x.shape[1]):
            h = (1 - z[:, t]) * h + z[:, t] * g[:, t]
            out.append(h)
        return torch.stack(out, 1)


# ---------------------------------------------------------------------------------------------------------------
# Gated delta rule (Gated DeltaNet, Yang et al. ICLR 2025), in fla's convention
# ---------------------------------------------------------------------------------------------------------------

def gdr_recurrent(q, k, v, g, beta, S=None):
    """q, k [B,T,H,dk]; v [B,T,H,dv]; g [B,T,H] log decay (<= 0); beta [B,T,H]. Returns o [B,T,H,dv], final S."""
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    if S is None:
        S = q.new_zeros(B, H, dk, dv, dtype=torch.float32)
    outs = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kt, vt = k[:, t].float(), v[:, t].float()
        v_new = (vt - torch.einsum("bhkv,bhk->bhv", S, kt)) * beta[:, t].float()[..., None]
        S = S + torch.einsum("bhk,bhv->bhkv", kt, v_new)
        outs.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t].float()))
    return torch.stack(outs, 1), S


def gated_delta_rule(q, k, v, g, beta, chunk: int = 64):
    """The recurrence, checkpointed every `chunk` steps so memory holds only chunk-boundary states; or fla's kernel."""
    if FLA["fn"] is not None and q.is_cuda:
        o, _ = FLA["fn"](q, k, v, g.float(), beta, scale=1.0, output_final_state=False)
        return o.float()
    B, T, H, _ = k.shape
    S, outs = None, []
    for s in range(0, T, chunk):
        sl = slice(s, min(T, s + chunk))
        args = (q[:, sl], k[:, sl], v[:, sl], g[:, sl], beta[:, sl])
        if torch.is_grad_enabled() and q.requires_grad:
            if S is None:
                S = q.new_zeros(B, H, k.shape[-1], v.shape[-1], dtype=torch.float32)
            o, S = checkpoint(gdr_recurrent, *args, S, use_reentrant=False)
        else:
            o, S = gdr_recurrent(*args, S)
        outs.append(o)
    return torch.cat(outs, 1)


class ShortConv(nn.Module):
    """Causal depthwise convolution (kernel 4), as in Gated DeltaNet's q/k/v paths."""

    def __init__(self, d: int, k: int = 4):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, groups=d, padding=k - 1)

    def forward(self, x):
        return self.conv(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)


class GDNBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.convs = nn.ModuleList(ShortConv(d) for _ in range(3))
        self.ab = nn.Linear(d, 2 * heads)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, heads)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.linspace(0.001, 0.1, heads))))
        self.gate = nn.Linear(d, d, bias=False)
        self.onorm = RMSNorm(self.dh)
        self.o = nn.Linear(d, d, bias=False)
        self.mlp = SwiGLU(d, ((8 * d // 3) + 63) // 64 * 64)

    def forward(self, x):
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = (F.silu(c(t)) for c, t in zip(self.convs, self.qkv(h).chunk(3, -1)))
        q = F.normalize(q.float().view(B, T, self.h, self.dh), dim=-1) * self.dh ** -0.5
        k = F.normalize(k.float().view(B, T, self.h, self.dh), dim=-1)
        v = v.float().view(B, T, self.h, self.dh)
        a, b = self.ab(h).float().chunk(2, -1)
        g = -self.A_log.exp() * F.softplus(a + self.dt_bias)          # log decay per head and step
        beta = torch.sigmoid(b)
        o = gated_delta_rule(q, k, v, g, beta)
        o = self.onorm(o).reshape(B, T, D).to(x.dtype) * F.silu(self.gate(h))
        x = x + self.o(o)
        return x + self.mlp(self.n2(x))


# ---------------------------------------------------------------------------------------------------------------
# Arms B and C
# ---------------------------------------------------------------------------------------------------------------

class GroveDelta(nn.Module):
    def __init__(self, d: int = 256, layers: int = 8, heads: int = 4, counters: bool = False, max_patch: int = 8,
                 ngram_rows: int = 1 << 16):
        super().__init__()
        self.counters, self.max_patch = counters, max_patch
        self.emb = nn.Embedding(256, d)
        self.ngram = HashNgram(rows=ngram_rows, out=d)
        self.feat = nn.Linear(N_FEAT, d) if counters else None
        self.enc = MinGRU(d, d)
        self.enc_out = nn.Linear(d, d)
        self.core_in = RMSNorm(d)
        self.blocks = nn.ModuleList(GDNBlock(d, heads) for _ in range(layers))
        self.core_out = RMSNorm(d)
        self.ctx = nn.Linear(d, d, bias=False)
        self.dec = nn.ModuleList(MinGRU(d, d) for _ in range(2))
        self.dec_norm = nn.ModuleList(RMSNorm(d) for _ in range(3))
        self.head = nn.Linear(d, 256)
        if counters:
            # trainable copy of the final mixer: weights for [stretch(p_cm), network bit logit, bias], one set per
            # bit position x network-confidence bucket (4), like Grove-CM's weight-set selection
            w = torch.tensor([0.6, 0.4, 0.0]).repeat(32, 1)
            self.mix = nn.Parameter(w)

    def dense_params(self) -> int:
        sparse = sum(t.weight.numel() for t in self.ngram.tables)
        return sum(p.numel() for p in self.parameters()) - sparse

    def forward(self, x, feats=None):
        """x [B,T] bytes; feats [B,T,N_FEAT] (arm C). Returns next-byte logits [B,T,256] (position t predicts t+1)."""
        B, T = x.shape
        e = self.emb(x) + self.ngram(x)
        if self.counters:
            e = e + self.feat(feats.to(e.dtype))
        enc = e + self.enc_out(self.enc(e))
        # patches: the encoder state at each patch's last byte
        bnd = boundaries(x, self.max_patch)
        n = bnd.sum(1)
        P = int(n.max().item()) if T else 0
        pos = torch.where(bnd, torch.arange(T, device=x.device).expand(B, T), torch.full_like(x, T))
        pos = pos.sort(1).values[:, :P]                                             # [B,P], padded with T
        pv = enc.gather(1, pos.clamp(max=T - 1).unsqueeze(-1).expand(-1, -1, enc.shape[-1]))
        h = self.core_in(pv)
        for blk in self.blocks:
            h = blk(h)
        h = self.core_out(h)
        # each byte sees the last patch that ended at or before it
        cum = bnd.long().cumsum(1) - 1                                              # [B,T], -1 before the first end
        c = h.gather(1, cum.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        c = torch.where((cum >= 0).unsqueeze(-1), c, torch.zeros_like(c))
        z = e + self.ctx(c)
        for i, layer in enumerate(self.dec):
            z = z + layer(self.dec_norm[i](z))
        return self.head(self.dec_norm[2](z))

    def bit_terms(self, logits, y, cm_next, mix=None):
        """Per-bit mixed logits for target bytes y [N] given network logits [N,256] and Grove-CM's p's for y [N,8].
        mix overrides the mixer weights (the online-mixer evaluation)."""
        nn_bits = bit_logits_from_bytes(F.log_softmax(logits.float(), -1), y)
        cm_bits = stretch(cm_next.float() / 4096.0)
        conf = nn_bits.abs()
        bucket = (conf > 1.0).long() + (conf > 2.5).long() + (conf > 5.0).long()
        idx = torch.arange(8, device=y.device) * 4 + bucket
        w = (self.mix if mix is None else mix)[idx]                                 # [N,8,3]
        z = w[..., 0] * cm_bits + w[..., 1] * nn_bits + w[..., 2]
        return z, nn_bits

    def loss(self, x, cm=None):
        """Mean bits per byte on x [B,T+1] (and cm [B,T+1,8] for arm C). Returns (loss, stats)."""
        inp, y = x[:, :-1], x[:, 1:]
        feats = counter_features(x, cm) if self.counters else None
        logits = self(inp, feats).reshape(-1, 256)
        yf = y.reshape(-1)
        nn_bpb = F.cross_entropy(logits.float(), yf) / LN2
        if not self.counters:
            return nn_bpb, {"bpb": nn_bpb.item()}
        z, _ = self.bit_terms(logits, yf, cm[:, 1:].reshape(-1, 8))
        bits = byte_bits(yf).float()
        mixed = F.binary_cross_entropy_with_logits(z, bits, reduction="none").sum(-1).mean() / LN2
        return mixed, {"bpb": mixed.item(), "nn_bpb": nn_bpb.item()}

    @torch.no_grad()
    def mixed_byte_dist(self, logits, cm_dist):
        """Generation: mix the network's 256-way distribution with Grove-CM's full one through the same bitwise mixer,
        node by node down the byte tree. logits [N,256], cm_dist [N,256] probabilities -> [N,256] probabilities."""
        lp_nn = F.log_softmax(logits.float(), -1)
        lp_cm = cm_dist.float().clamp_min(1e-12).log()
        N = logits.shape[0]
        out = torch.zeros(N, 1, device=logits.device)                               # log prob of each prefix
        for k in range(8):
            gn = lp_nn.view(N, 1 << k, 2, 1 << (7 - k)).logsumexp(-1)
            gc = lp_cm.view(N, 1 << k, 2, 1 << (7 - k)).logsumexp(-1)
            nn_l = gn[..., 1] - gn[..., 0]
            cm_l = gc[..., 1] - gc[..., 0]
            bucket = (nn_l.abs() > 1.0).long() + (nn_l.abs() > 2.5).long() + (nn_l.abs() > 5.0).long()
            w = self.mix[k * 4 + bucket]
            z = w[..., 0] * cm_l + w[..., 1] * nn_l + w[..., 2]
            out = torch.stack([out + F.logsigmoid(-z), out + F.logsigmoid(z)], -1).reshape(N, -1)
        return out.exp()


# ---------------------------------------------------------------------------------------------------------------
# Arm A
# ---------------------------------------------------------------------------------------------------------------

def rope(x, base: float = 10000.0):
    B, T, H, D = x.shape
    inv = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device).float() / D))
    f = torch.outer(torch.arange(T, device=x.device).float(), inv)
    cos, sin = f.cos()[None, :, None, :], f.sin()[None, :, None, :]
    x1, x2 = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2).to(x.dtype)


class TBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.mlp = SwiGLU(d, ((8 * d // 3) + 63) // 64 * 64)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).unbind(2)
        q, k = rope(q), rope(k)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class Transformer(nn.Module):
    def __init__(self, vocab: int = 4096, d: int = 256, layers: int = 8, heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(TBlock(d, heads) for _ in range(layers))
        self.norm = RMSNorm(d)

    def dense_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, t):
        x = self.emb(t)
        for b in self.blocks:
            x = b(x)
        return self.norm(x) @ self.emb.weight.t()

    def loss(self, t, n_bytes=None):
        """Mean nats per token on t [B,T+1]; with n_bytes, also bits per byte."""
        logits = self(t[:, :-1])
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), t[:, 1:].reshape(-1))
        return nll, {"nats_per_token": nll.item()}
