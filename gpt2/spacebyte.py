"""
spacebyte.py - arm S: SpaceByte (Slagle, NeurIPS 2024, arXiv:2404.14408; reference code github.com/kjslag/spacebyte),
re-implemented from the paper and the reference implementation's description, as the closest published baseline to
Grove-Delta B (both cut patches at word boundaries; SpaceByte keeps attention, B uses none).

What follows the paper / reference code:
  - patch starts: the first byte of every run of "spacelike" bytes (not a letter, digit or UTF-8 continuation byte;
    ASCII 0-47, 58-64, 91-96, 123-127 and lead bytes >= 0xC0), plus the window's first byte (SpaceByte's BOS)
  - local blocks at width D_local = D/2, half before and half after the global blocks, with causal sliding-window
    attention of width W_local = D_local bytes
  - global blocks at width D over the patch starts only (causal attention among them); inputs are the local
    activations at the patch starts, zero-padded on the left from D_local to D; the last D_local channels of the
    global output are added back into the local stream at the same positions
  - pre-LayerNorm without biases, RoPE in every attention, QK-layernorm, MLP expansion 4, final LayerNorm, an untied
    256-way byte head; L_local = L_global (the paper's rule)
What differs (stated so the comparison stays honest):
  - no cap on global positions: every patch start in a window gets a global slot (padded to the batch maximum), so no
    target bytes are dropped and S trains on exactly the same bytes as every other arm (SpaceByte drops targets past
    its T_global cap)
  - RoPE only: the learned absolute position embeddings SpaceByte also adds are left out, because our windows vary
    in length up to 16 KB
  - GELU in the MLP (the paper does not name its activation) and head size 64 (inferred from its key dimension 64)
  - sized like every other arm: D = GPT-2's width at that size, and the most layers (local = global) whose dense
    parameters stay at or below GPT-2's; SpaceByte itself was sized by FLOP matching, so FLOPs are reported per arm
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def spacelike(x: torch.Tensor) -> torch.Tensor:
    """Bytes that are not a letter, a digit or a UTF-8 continuation byte."""
    return ((x < 48) | ((x > 57) & (x < 65)) | ((x > 90) & (x < 97)) | ((x > 122) & (x < 128)) | (x >= 192))


def patch_starts(x: torch.Tensor) -> torch.Tensor:
    """[B,T] bytes -> [B,T] bool: first byte of each run of spacelike bytes, and position 0."""
    s = spacelike(x)
    prev = F.pad(s[:, :-1], (1, 0), value=False)
    out = s & ~prev
    out[:, 0] = True
    return out


class LayerNormNoBias(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.layer_norm(x, (x.shape[-1],), self.weight, None, 1e-5)


def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """x [B,H,T,dh], pos [T] or [B,T] positions -> rotary-embedded x."""
    dh = x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh))
    ang = pos.float().unsqueeze(-1) * inv                              # [..,T,dh/2]
    if ang.dim() == 2:
        ang = ang[None, None]
    else:
        ang = ang[:, None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x.float()[..., 0::2], x.float()[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
    return out.to(x.dtype)


class Block(nn.Module):
    """Pre-LN Transformer block (no biases) with QK-layernorm and RoPE; `window` > 0 means causal sliding-window."""

    def __init__(self, d: int, window: int = 0, head_dim: int = 64):
        super().__init__()
        self.h, self.dh, self.window = max(1, d // head_dim), min(head_dim, d), window
        self.ln1, self.ln2 = LayerNormNoBias(d), LayerNormNoBias(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.qn, self.kn = LayerNormNoBias(self.dh), LayerNormNoBias(self.dh)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)

    def attend(self, q, k, v):
        if not self.window:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        B, H, T, dh = q.shape
        W = self.window
        n = (T + W - 1) // W
        pad = n * W - T
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        qb = q.view(B, H, n, W, dh)
        kb, vb = k.view(B, H, n, W, dh), v.view(B, H, n, W, dh)
        kp = torch.cat([F.pad(kb, (0, 0, 0, 0, 1, 0))[:, :, :-1], kb], 3)   # previous block + this block
        vp = torch.cat([F.pad(vb, (0, 0, 0, 0, 1, 0))[:, :, :-1], vb], 3)
        i = torch.arange(W, device=q.device)[:, None]
        j = torch.arange(2 * W, device=q.device)[None]
        allow = (j <= i + W) & (j > i)                                   # keys p with t-W < p <= t
        first = torch.zeros(n, 1, 1, dtype=torch.bool, device=q.device)
        first[0] = True                                                  # block 0 has no previous block
        mask = allow[None] & ~(first & (j < W)[None])
        o = F.scaled_dot_product_attention(qb, kp, vp, attn_mask=mask[None, None])
        return o.reshape(B, H, n * W, dh)[:, :, :T]

    def forward(self, x, pos):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, -1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        q, k = rope(self.qn(q), pos), rope(self.kn(k), pos)
        o = self.attend(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(o)
        return x + self.fc2(F.gelu(self.fc(self.ln2(x))))


class SpaceByte(nn.Module):
    def __init__(self, d: int = 768, layers: int = 14, head_dim: int = 64):
        super().__init__()
        self.d, self.dl = d, d // 2
        self.counters = False                                            # (the pipeline's byte-arm interface)
        n_first = layers // 2
        self.emb = nn.Embedding(256, self.dl)
        self.local1 = nn.ModuleList(Block(self.dl, window=self.dl, head_dim=head_dim) for _ in range(n_first))
        self.glob = nn.ModuleList(Block(d, head_dim=head_dim) for _ in range(layers))
        self.local2 = nn.ModuleList(Block(self.dl, window=self.dl, head_dim=head_dim) for _ in range(layers - n_first))
        self.ln_f = LayerNormNoBias(self.dl)
        self.head = nn.Linear(self.dl, 256, bias=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("fc2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * (2 * layers)))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def dense_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, feats=None):
        """x [B,T] bytes -> next-byte logits [B,T,256] (position t predicts t+1)."""
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        h = self.emb(x)
        for blk in self.local1:
            h = blk(h, pos)
        st = patch_starts(x)
        n = st.sum(1)
        P = int(n.max().item())
        idx = torch.where(st, pos.expand(B, T), torch.full_like(x, T)).sort(1).values[:, :P]   # [B,P], pad = T
        valid = idx < T
        g = h.gather(1, idx.clamp(max=T - 1).unsqueeze(-1).expand(-1, -1, self.dl))
        g = F.pad(g, (self.d - self.dl, 0))                              # zero-pad D_local -> D on the left
        gpos = torch.arange(P, device=x.device)
        for blk in self.glob:
            g = blk(g, gpos)
        add = (g[..., -self.dl:] * valid.unsqueeze(-1)).to(h.dtype)
        h = h.scatter_add(1, idx.clamp(max=T - 1).unsqueeze(-1).expand(-1, -1, self.dl), add)
        for blk in self.local2:
            h = blk(h, pos)
        return self.head(self.ln_f(h))
