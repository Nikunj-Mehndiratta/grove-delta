"""
par.py - SIM_PAR=n: one extra stage on top of the stacked delta-rule blocks, made of n blocks side by side.

User's design (2026-12-13): keep the 4 stacked blocks and add 6 parallel ones on top. Every parallel block reads the
same input (the 4th block's output) and their changes are added:  out = x + sum_i (block_i(x) - x).
Each is an ordinary GDNBlock (its own delta-rule memory, decay rates and feed-forward layer), so the stage holds n
independent memories of the same text that can specialise. Depth stays 5 stages; the n blocks do not wait on each
other, so on a GPU they can later be fused into one wide pass (the stage then costs about one block's latency).

Each parallel block's two output projections start at zero, so at initialisation the stage passes its input through
unchanged and the model computes exactly what the 4-block model did. Its parameters come out of the same 16M budget
(sim.py refits the table rows).
"""
from __future__ import annotations

import torch.nn as nn

from gdelta import model as M


class ParallelStage(nn.Module):
    def __init__(self, d: int, heads: int, n: int):
        super().__init__()
        self.h = heads
        self.branches = nn.ModuleList(M.GDNBlock(d, heads) for _ in range(n))
        for b in self.branches:
            nn.init.zeros_(b.o.weight)
            nn.init.zeros_(b.mlp.w2.weight)

    def forward(self, x):
        out = x
        for b in self.branches:
            out = out + (b(x) - x)
        return out
