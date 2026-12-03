"""
recall.py - arm K: Grove-Delta B plus a recall layer, an exact in-context match model (as in Grove-CM and the PAQ
family of compressors) read by learned gates. Attention-free: no query-key products and no softmax over past positions.

Why. B's delta-rule core keeps a fixed-size state, so text from earlier in the window survives only in compressed
form. A transformer keeps every past token and can copy any of them exactly (names, numbers, rare words). At 30M B
sits a constant ~0.2 bpb behind GPT-2 after the first quarter of training; exact in-context recall is the largest
thing attention gives that B lacks.

What it computes, for every byte position t (which predicts byte t+1), for each order n in ORDERS:
  the most recent earlier position j < t whose last n bytes equal the last n bytes at t (rolling hash, then a check of
  the first and last byte of the n-gram), and the byte that followed it, x[j+1] (256 = no match). Everything used is
  at or before t, so nothing about byte t+1 leaks. Cost: one sort of the window's hashes per order, no learned part.

How the model reads it (both paths start at zero, so an untrained K computes exactly B):
  input   z += sum_n  gate_in[n] * emb(pred_n)      before the byte decoder (B's own byte table, no new table), so
          the decoder's recurrence sees what each order proposes and can learn when matches are reliable
  output  logits[pred_n] += s_n, with s_n = (W z_final)[n] + b_n: a learned per-order bonus for the proposed byte,
          from the decoder's final state, so a confident long match can put probability on the copy directly

Extra parameters: 2 * len(ORDERS) * d + len(ORDERS) (3,078 at d=256), counted in dense_params().
Built on GroveDelta from gdelta/gdelta/model.py, unchanged.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import record_function

from gdelta import model as M

ORDERS = tuple(int(v) for v in os.environ.get("GPT2_RECALL_ORDERS", "4,6,8,12,16,32").split(","))
NONE = 256                                   # "no match" (one past the byte range)
_MOD, _P, _PAD = 2147483647, 1000003, 257    # rolling hash modulus and base; pad symbol outside the byte range


@torch.no_grad()
def match_predictions(x: torch.Tensor, orders=ORDERS) -> torch.Tensor:
    """x [B,T] bytes (long) -> [B,T,len(orders)] long: for position t and order n, the byte that followed the most
    recent earlier occurrence of x[t-n+1..t] in the same row, or NONE. Uses only bytes at positions <= t."""
    B, T = x.shape
    out = torch.full((B, T, len(orders)), NONE, dtype=torch.long, device=x.device)
    if T < 2:
        return out
    x = x.long()
    pos = torch.arange(T, device=x.device)
    row = torch.arange(B, device=x.device).unsqueeze(1)
    span = T + 1
    acc = torch.zeros_like(x)
    want = sorted(set(orders))
    for n in range(1, max(want) + 1):
        sh = F.pad(x, (n - 1, 0), value=_PAD)[:, :T] if n > 1 else x          # byte t-n+1 at position t
        acc = (acc * _P + sh + 1) % _MOD
        if n not in want:
            continue
        key = ((row * _MOD + acc) * span + pos).reshape(-1)                  # unique: (row, hash, position)
        sk, order = key.sort()
        grp = sk // span
        prev = torch.full_like(sk, -1)
        same = grp[1:] == grp[:-1]
        prev[1:] = torch.where(same, sk[:-1] % span, torch.full_like(sk[:-1], -1))
        j = torch.empty_like(prev)
        j[order] = prev
        j = j.view(B, T)
        ok = (j >= 0) & (pos >= n - 1)
        jc = j.clamp(min=0)
        ok &= x.gather(1, jc) == x                                          # last byte of the n-gram agrees
        first_t, first_j = (pos - n + 1).clamp(min=0).expand(B, T), (jc - n + 1).clamp(min=0)
        ok &= x.gather(1, first_j) == x.gather(1, first_t)                  # first byte agrees (hash collisions)
        nxt = x.gather(1, (jc + 1).clamp(max=T - 1))                       # j < t, so j + 1 <= t: already seen
        k = orders.index(n)
        out[..., k] = torch.where(ok, nxt, torch.full_like(nxt, NONE))
    return out


class RecallLayer(nn.Module):
    def __init__(self, d: int, orders=ORDERS):
        super().__init__()
        self.orders = tuple(orders)
        K = len(self.orders)
        self.gate_in = nn.Parameter(torch.zeros(K, d))
        self.score = nn.Linear(d, K)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        self.last_hit = torch.tensor(0.0)                                   # share of positions with any match

    def inputs(self, pred: torch.Tensor, emb: nn.Embedding) -> torch.Tensor:
        """[B,T,K] predictions -> [B,T,d] decoder input."""
        has = (pred != NONE).unsqueeze(-1)
        e = emb(pred.clamp(max=255)) * has                                   # [B,T,K,d]
        self.last_hit = has.any(-2).float().mean().detach()
        return (e * self.gate_in.to(e.dtype)).sum(-2)

    def bonus(self, logits: torch.Tensor, zf: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        """Add each order's learned score to the logit of the byte it proposes."""
        s = self.score(zf).to(logits.dtype) * (pred != NONE).to(logits.dtype)    # [B,T,K]
        return logits.scatter_add(-1, pred.clamp(max=255), s)


_B_FORWARD = M.GroveDelta.forward                       # the unpatched forward (fast.enable(pool=True) replaces it)


class GroveDeltaRecall(M.GroveDelta):
    """GroveDelta(counters=False) with the recall layer at the byte decoder."""

    def __init__(self, orders=ORDERS, **kw):
        super().__init__(counters=False, **kw)
        self.recall = RecallLayer(self.emb.weight.shape[1], orders)

    def _core(self, h, n_patches):
        """The delta-rule blocks over the patch sequence (arm P inserts its slot memory here)."""
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward(self, x, feats=None):
        B, T = x.shape
        e = self.emb(x) + self.ngram(x)
        enc = e + self.enc_out(self.enc(e))
        bnd = M.boundaries(x, self.max_patch)
        if M.GroveDelta.forward is not _B_FORWARD:              # GPT2_FAST pool/bucket: fast.py's sort-free pooling
            from gdelta import fast
            pv, cum = fast._pool(enc, bnd)
        else:
            n = bnd.sum(1)
            P = int(n.max().item()) if T else 0
            pos = torch.where(bnd, torch.arange(T, device=x.device).expand(B, T), torch.full_like(x, T))
            pos = pos.sort(1).values[:, :P]
            pv = enc.gather(1, pos.clamp(max=T - 1).unsqueeze(-1).expand(-1, -1, enc.shape[-1]))
            cum = bnd.long().cumsum(1)
        h = self.core_out(self._core(self.core_in(pv), cum[:, -1] if T else cum.sum(1)))
        idx = cum - 1
        c = h.gather(1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        c = torch.where((idx >= 0).unsqueeze(-1), c, torch.zeros_like(c))
        with record_function("mod:recall"):
            pred = match_predictions(x, self.recall.orders)
            z = e + self.ctx(c) + self.recall.inputs(pred, self.emb).to(e.dtype)
        for i, layer in enumerate(self.dec):
            z = z + layer(self.dec_norm[i](z))
        zf = self.dec_norm[2](z)
        with record_function("mod:recall"):
            return self.recall.bonus(self.head(zf), zf, pred)
