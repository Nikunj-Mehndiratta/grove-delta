"""
slots.py - arm P: Grove-Delta with both retrieval paths, "pseudo attention plus instant memory retrieval".

  instant retrieval  the recall layer of arm K (recall.py): exact in-context matches at the byte level, O(1) per byte
  pseudo attention   a hashed slot memory in the middle of the patch-level core (this file): soft, learned,
                     content-based retrieval of earlier patches at a cost that does not grow with the context

The slot memory, per head (2 heads, 64 numbers each, 4,096 slots):
  write  every patch p stores its key k_p and value v_p in ONE slot, chosen by a fixed random hash of k_p: the
         argmax of two random projections of its two halves (64 x 64 = 4,096 slots, a cross-polytope-style LSH), so
         keys that point the same way tend to share a slot. A slot holds its most recent writer.
  read   patch t hashes its query q_t the same way but takes the top 4 of each half: 16 candidate slots near q_t.
         For each it takes the most recent writer p < t (strictly earlier patches only), then a softmax over those at
         most 16 entries plus a learned "nothing" option, on cosine(q_t, k_p) times a learned sharpness, and reads
         the weighted values. The result goes through a zero-initialised projection into the residual stream.

So it is attention-like in its read (a softmax over retrieved entries) but not a transformer: the candidates come
from hash slots, at most 16 per query, never a softmax over all past positions. Keys, queries and values are learned
through that small softmax; the hashing itself has no learned parts. The zero output projection means an untrained P
computes exactly K. Extra parameters over K: 4 * d * 128 + 3 (131,331 at 16m; below GPT-2 at 16m and 124m, 0.5% above it at 30m).
"""
from __future__ import annotations

import math, os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import record_function

from gdelta import model as M
from .recall import GroveDeltaRecall


@torch.no_grad()
def latest_before(ws: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """ws [B,P,H] slot written by each patch; cand [B,P,H,C] slots each patch reads. Returns [B,P,H,C]: for patch t
    and candidate slot c, the largest p < t with ws[b,p,h] == c, or -1."""
    B, P, H = ws.shape
    C = cand.shape[-1]
    S = int(max(ws.max().item(), cand.max().item())) + 1 if ws.numel() else 1
    dev = ws.device
    bh = (torch.arange(B, device=dev).view(B, 1, 1) * H + torch.arange(H, device=dev).view(1, 1, H))   # [B,1,H]
    pos = torch.arange(P, device=dev).view(1, P, 1)
    kw = ((bh * S + ws) * P + pos).reshape(-1)
    sw, _ = kw.sort()
    kq = ((bh.unsqueeze(-1) * S + cand) * P + pos.unsqueeze(-1)).reshape(-1)       # strictly before t: key < (.., t)
    i = torch.searchsorted(sw, kq) - 1
    ic = i.clamp(min=0)
    hit = (i >= 0) & (sw[ic] // P == kq // P)
    return torch.where(hit, sw[ic] % P, torch.full_like(ic, -1)).view(B, P, H, C)


class SlotMemory(nn.Module):
    def __init__(self, d: int, heads: int = 2, dh: int = 64, side: int = 64, topk: int = 4, seed: int = 1234):
        super().__init__()
        self.h, self.dh, self.side, self.topk = heads, dh, side, topk
        self.norm = M.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * heads * dh, bias=False)
        self.o = nn.Linear(heads * dh, d, bias=False)
        nn.init.zeros_(self.o.weight)
        self.sharp = nn.Parameter(torch.tensor(math.log(10.0)))            # cosine -> logit scale (learned)
        self.null = nn.Parameter(torch.zeros(heads))                       # logit of reading nothing
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("R", torch.randn(heads, 2, dh // 2, side, generator=g))   # fixed hash directions
        self.last_use = torch.tensor(0.0)                                  # mean weight not on "nothing"

    def _halves(self, x):
        """x [B,P,H,dh] -> per-half hash scores [B,P,H,side] x 2."""
        a, b = x.split(self.dh // 2, -1)
        return (torch.einsum("bphd,hds->bphs", a, self.R[:, 0]), torch.einsum("bphd,hds->bphs", b, self.R[:, 1]))

    def forward(self, h):
        B, P, _ = h.shape
        H, dh, S = self.h, self.dh, self.side
        with torch.autocast(device_type=h.device.type, enabled=False):
            q, k, v = self.qkv(self.norm(h).float()).view(B, P, 3, H, dh).unbind(2)
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            with torch.no_grad():
                k1, k2 = self._halves(k)
                ws = k1.argmax(-1) * S + k2.argmax(-1)                     # [B,P,H]
                q1, q2 = self._halves(q)
                t1, t2 = q1.topk(self.topk, -1).indices, q2.topk(self.topk, -1).indices
                cand = (t1.unsqueeze(-1) * S + t2.unsqueeze(-2)).flatten(-2)   # [B,P,H,C]
                idx = latest_before(ws, cand)                              # [B,P,H,C]
            C = idx.shape[-1]
            gi = idx.clamp(min=0).permute(0, 1, 3, 2).reshape(B, P * C, H, 1).expand(-1, -1, -1, dh)
            kc = k.gather(1, gi).view(B, P, C, H, dh).transpose(2, 3)      # [B,P,H,C,dh]
            vc = v.gather(1, gi).view(B, P, C, H, dh).transpose(2, 3)
            s = (q.unsqueeze(-2) * kc).sum(-1) * self.sharp.exp()          # [B,P,H,C]
            s = s.masked_fill(idx < 0, float("-inf"))
            s = torch.cat([s, self.null.view(1, 1, H, 1).expand(B, P, H, 1)], -1)
            w = torch.softmax(s, -1)
            self.last_use = (1 - w[..., -1]).mean().detach()
            r = (w[..., :C].unsqueeze(-1) * vc).sum(-2).reshape(B, P, H * dh)
            out = self.o(r)
        return h + out.to(h.dtype)


class GroveDeltaSlots(GroveDeltaRecall):
    """Arm P: arm K plus the slot memory after the middle delta-rule block."""

    def __init__(self, slot_heads: int = 2, slot_dh: int = 64, **kw):
        super().__init__(**kw)
        self.slots = SlotMemory(self.emb.weight.shape[1], heads=slot_heads, dh=slot_dh)
        self.slot_after = int(os.environ.get("GPT2_SLOT_AFTER", len(self.blocks) // 2))

    def _core(self, h, n_patches):
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i + 1 == self.slot_after:
                with record_function("mod:slots"):
                    h = self.slots(h)
        return h
