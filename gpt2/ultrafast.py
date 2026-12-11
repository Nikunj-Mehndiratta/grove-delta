"""
ultrafast.py - Grove with no recurrence at the byte level ("arm U"). Same as arm K (gpt2/recall.py: recall layer,
hashed n-gram tables, delta-rule blocks once per patch), except the three per-byte minGRU layers, which the T4 profile
found to be ~21% of the forward pass and most of the logcumsumexp scan time, become causal convolutions:

  encoder      minGRU            ->  silu(causal depthwise conv, 8 bytes) then a linear map
  decoder 1    minGRU            ->  the same
  decoder 2    minGRU            ->  SwiGLU feed-forward (per byte, no mixing across bytes)

Long-range context still comes from the patch-level delta-rule memory and the recall layer; the convolutions only see
the last 8 bytes. Built from gdelta/gdelta/fast.py's GroveDeltaUF idea, keeping arm K's recall layer and interfaces
(enc / dec[i] map [B,T,d] -> [B,T,d]), so GroveDeltaRecall.forward runs unchanged.

SIM_WPP=w (sim.py) keeps every w-th patch boundary: w words per patch, so the core runs about 1/(5.5 w) times per byte.
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from gdelta import model as M
from gpt2.recall import GroveDeltaRecall


class ConvMix(nn.Module):
    """silu(causal depthwise conv over the last k bytes) -> linear."""

    def __init__(self, d: int, k: int = 8):
        super().__init__()
        self.conv = M.ShortConv(d, k)
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        return self.lin(F.silu(self.conv(x)))


class GroveDeltaRecallUF(GroveDeltaRecall):
    def __init__(self, conv_k: int = 8, **kw):
        super().__init__(**kw)
        d = self.emb.weight.shape[1]
        self.enc = ConvMix(d, conv_k)
        self.dec = nn.ModuleList([ConvMix(d, conv_k), M.SwiGLU(d, 2 * d)])


# ---------------------------------------------------------------------------------------------------------------
# Ultrafast+ (2026-12-11): position within the patch and feedback of the model's own previous prediction
# ---------------------------------------------------------------------------------------------------------------

import os  # noqa: E402

import torch  # noqa: E402

from gpt2 import recall as R  # noqa: E402

POS = os.environ.get("SIM_POS", "") == "1"      # byte position within its patch (0, 1, 2, ... capped at 15)
FB = os.environ.get("SIM_FB", "") == "1"        # feed back the model's own prediction for this byte


def patch_offsets(bnd: torch.Tensor, cap: int = 15) -> torch.Tensor:
    """bnd [B,T] (True where a patch ends) -> how many bytes of the current patch come before byte t (0 = first byte).
    Uses only boundaries at positions < t, so it is causal."""
    T = bnd.shape[1]
    idx = torch.arange(T, device=bnd.device).expand_as(bnd)
    last = torch.where(bnd, idx, torch.full_like(idx, -1)).cummax(1).values           # last end at <= t
    prev = torch.cat([torch.full_like(last[:, :1], -1), last[:, :-1]], 1)            # last end at < t
    return (idx - prev - 1).clamp(max=cap)


def feedback_features(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """What the model predicted for byte t at position t-1, now that byte t is known: log p of the actual byte, the
    entropy, whether its top guess was right, and its top log p (all from detached logits). [B,T,4]; zeros at t=0."""
    lp = torch.log_softmax(logits.detach().float(), -1)[:, :-1]                     # predictions for bytes 1..T-1
    y = x[:, 1:]
    got = lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    ent = -(lp.exp() * lp).sum(-1)
    top, arg = lp.max(-1)
    f = torch.stack([got / 8, ent / 8, (arg == y).float(), top / 8], -1)
    return torch.cat([torch.zeros_like(f[:, :1]), f], 1)


class GroveDeltaRecallUFPlus(GroveDeltaRecallUF):
    """Arm U with SIM_POS / SIM_FB. Both new parts start at zero, so at initialisation the model equals arm U."""

    def __init__(self, **kw):
        super().__init__(**kw)
        d = self.emb.weight.shape[1]
        self.use_pos, self.use_fb = POS, FB
        if POS:
            self.pos_emb = nn.Embedding(16, d)
            nn.init.zeros_(self.pos_emb.weight)
        if FB:
            self.fb_in = nn.Linear(4, d)
            nn.init.zeros_(self.fb_in.weight)
            nn.init.zeros_(self.fb_in.bias)
            self.fb_norm = M.RMSNorm(d)
            self.fb_ff = M.SwiGLU(d, d)
            nn.init.zeros_(self.fb_ff.w2.weight)

    def forward(self, x, feats=None):
        e = self.emb(x) + self.ngram(x)
        bnd = M.boundaries(x, self.max_patch)
        if self.use_pos:
            e = e + self.pos_emb(patch_offsets(bnd)).to(e.dtype)
        enc = e + self.enc_out(self.enc(e))
        from gdelta import fast
        pv, cum = fast._pool(enc, bnd)                     # sort-free pooling (same values at every real patch)
        h =self.core_out(self._core(self.core_in(pv), cum[:, -1]))
        idx = cum - 1
        c = h.gather(1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        c = torch.where((idx >= 0).unsqueeze(-1), c, torch.zeros_like(c))
        pred = R.match_predictions(x, self.recall.orders)
        z = e + self.ctx(c) + self.recall.inputs(pred, self.emb).to(e.dtype)
        for i, layer in enumerate(self.dec):
            z = z + layer(self.dec_norm[i](z))
        zf = self.dec_norm[2](z)
        logits = self.recall.bonus(self.head(zf), zf, pred)
        if not self.use_fb:
            return logits
        z = z + self.fb_in(feedback_features(logits, x)).to(z.dtype)
        z = z + self.fb_ff(self.fb_norm(z))
        zf = self.dec_norm[2](z)
        return self.recall.bonus(self.head(zf), zf, pred)
