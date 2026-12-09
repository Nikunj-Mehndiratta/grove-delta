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
