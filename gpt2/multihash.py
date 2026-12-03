"""
multihash.py - hashed byte n-gram embeddings built from several smaller tables instead of one big table per order.

GroveDelta's HashNgram gives each order n (3-6) one table of R rows; an n-gram's hash picks one row, so two n-grams
that land on the same row share one vector outright (a collision). MultiHashNgram spends exactly the same number of
table entries on K smaller tables per order with independent hash functions, and combines the K rows:

  mode "sum"  K tables of R/K rows x 64, rows summed        -> (R/K)^K distinct combinations instead of R
  mode "cat"  K tables of R rows x 64/K, rows concatenated  -> R^K combinations, each table holding a slice

Two n-grams now share a whole vector only if they collide in every table. The capacity is the same number of
learned numbers, shared compositionally (hash embeddings, Svenstrup et al. 2017; Meta's compositional /
quotient-remainder embeddings). With K = 1 it is exactly HashNgram (same hash, same parameters).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_MULTS = (2654435761, 2246822519, 3266489917, 668265263, 374761393, 1597334677, 2869860233, 3812015801)


class MultiHashNgram(nn.Module):
    def __init__(self, orders=(3, 4, 5, 6), rows: int = 1 << 16, dim: int = 64, out: int = 256, k: int = 1,
                 mode: str = "sum"):
        super().__init__()
        assert mode in ("sum", "cat") and 1 <= k <= len(_MULTS)
        assert dim % k == 0 or mode == "sum"
        self.orders, self.k, self.mode = tuple(orders), k, mode
        self.rows = rows // k if mode == "sum" else rows
        width = dim if mode == "sum" else dim // k
        self.tables = nn.ModuleList(nn.Embedding(self.rows, width) for _ in range(len(self.orders) * k))
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.02 / (k ** 0.5 if mode == "sum" else 1.0))
        self.proj = nn.Linear(dim, out, bias=False)

    def forward(self, x):
        M, P = 2147483647, 1000003
        acc = torch.zeros_like(x)
        total = 0
        for n in range(1, max(self.orders) + 1):
            shifted = F.pad(x, (n - 1, 0), value=0)[:, : x.shape[1]] if n > 1 else x
            acc = (acc * P + shifted + 1) % M
            if n not in self.orders:
                continue
            o = self.orders.index(n)
            parts = []
            for j in range(self.k):
                idx = ((acc + n * 104729 + j * 7919) * _MULTS[j] % M) % self.rows
                parts.append(self.tables[o * self.k + j](idx))
            total = total + (sum(parts) if self.mode == "sum" else torch.cat(parts, -1))
        return self.proj(total)


def use_multihash(net, k: int, mode: str = "sum"):
    """Replace a GroveDelta's n-gram tables with MultiHashNgram at the same number of table entries."""
    old = net.ngram
    rows, dim = old.rows, old.tables[0].weight.shape[1]
    new = MultiHashNgram(old.orders, rows=rows, dim=dim, out=old.proj.out_features, k=k, mode=mode)
    if k == 1:
        new.load_state_dict(old.state_dict())
    net.ngram = new.to(old.proj.weight.device)
    return net
