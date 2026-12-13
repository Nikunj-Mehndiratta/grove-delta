"""
geo.py - SIM_GEO=1: a learned 3D map beside the hashed n-gram tables, read when the tables are unclear.

The idea (user, 2026-12-13): besides the parameters in the hash tables, keep a geometry where similar contexts sit
close together and different ones far apart, and let the model look there when its hash row is ambiguous (two or
more n-grams sharing one row, so they share one vector). Close relative: Instant-NGP's hashed grids (NVIDIA 2022).

  place   the last W=6 bytes at position t (only bytes <= t) -> small byte vectors (16 each) -> one linear map -> H
          points in a cube [0, G-1]^3, one per head. Similar spellings ("running", "runner") get similar inputs, so
          they land near each other; where things go is learned by gradient through the blend weights.
  read    each head blends the 8 grid cells around its point (trilinear), from a learned grid of G^3 cells x C
          numbers. The grids are tables: trained by gradient on the cells that are read, AdamW with the table
          settings (no weight decay, table learning rate).
  gate    how much the map counts, per head, from how crowded the position's hash rows are. Each order n keeps a
          fingerprint per row (a second hash of the last n-gram seen there) and a running share of visits where the
          fingerprint differed: 0 = one n-gram owns the row (trust the table), near 1 = many share it (unclear). A
          learned layer turns the 4 crowding numbers into a weight per head.
  out     sum of gated head reads -> a zero-initialised linear map to the model width, added to the n-gram vector.
          So at initialisation the model computes exactly what it did without the map.

No leakage: placement uses bytes <= t; the crowding statistics are read before they are updated, updated only in
training from detached data, and frozen in evaluation. The rows the crowding tracks use the first table's hash of
gpt2/multihash.py (or HashNgram's), so "crowded" means crowded in a table the model really reads.

Size: H * G^3 * C grid numbers + 256*16 + W*16*3H + 4H + H + H*C*d. Defaults H=4, G=16, C=32, at d=256: 0.56M.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

H = int(os.environ.get("SIM_GEO_H", "4"))          # heads (separate 3D maps)
G = int(os.environ.get("SIM_GEO_G", "16"))         # cells per side
C = int(os.environ.get("SIM_GEO_C", "32"))         # numbers per cell
W = int(os.environ.get("SIM_GEO_W", "6"))          # bytes used to place a position
EMA = 0.01                                         # running share of fingerprint mismatches per row
_M, _P = 2147483647, 1000003


def _corner_offsets(device):
    o = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], device=device)
    return o                                                                  # [8, 3]


class GeoNgram(nn.Module):
    """Wraps an n-gram module (HashNgram or MultiHashNgram) and adds the gated 3D map read to its output."""

    def __init__(self, base: nn.Module, d: int, heads: int = H, side: int = G, cell: int = C, window: int = W):
        super().__init__()
        self.base, self.h, self.g, self.c, self.w = base, heads, side, cell, window
        self.orders, self.rows = tuple(base.orders), base.rows
        self.geo_byte = nn.Embedding(256, 16)
        nn.init.normal_(self.geo_byte.weight, std=0.5)
        self.geo_place = nn.Linear(window * 16, 3 * heads)
        nn.init.normal_(self.geo_place.weight, std=0.5 / (window * 16) ** 0.5)
        nn.init.zeros_(self.geo_place.bias)
        self.grids = nn.ModuleList(nn.Embedding(side ** 3, cell) for _ in range(heads))
        for t in self.grids:
            nn.init.normal_(t.weight, std=0.02)
        self.geo_gate = nn.Linear(len(self.orders), heads)
        nn.init.zeros_(self.geo_gate.weight)
        nn.init.zeros_(self.geo_gate.bias)
        self.geo_out = nn.Linear(heads * cell, d, bias=False)
        nn.init.zeros_(self.geo_out.weight)
        K = len(self.orders)
        self.register_buffer("fp", torch.full((K, self.rows), -1, dtype=torch.long), persistent=True)
        self.register_buffer("crowd", torch.zeros(K, self.rows), persistent=True)
        self.last = {}

    @property
    def tables(self):                       # improve.py puts these on the table optimiser group
        return list(self.base.tables) + list(self.grids)

    @property
    def proj(self):
        return self.base.proj

    # -- hash-row crowding -------------------------------------------------------------------------------------
    def _rows_and_prints(self, x):
        """[B,T] -> rows [K,B,T] (the first table's hash per order) and fingerprints [K,B,T]."""
        acc = torch.zeros_like(x)
        rows, prints = [], []
        for n in range(1, max(self.orders) + 1):
            sh = F.pad(x, (n - 1, 0), value=0)[:, : x.shape[1]] if n > 1 else x
            acc = (acc * _P + sh + 1) % _M
            if n in self.orders:
                rows.append(((acc + n * 104729) * 2654435761 % _M) % self.rows)     # = HashNgram / multihash j=0
                prints.append((acc * 40503 + n * 7) % _M)
        return torch.stack(rows), torch.stack(prints)

    @torch.compiler.disable                               # statistics only: kept out of compiled graphs
    @torch.no_grad()
    def _update(self, rows, prints):
        for o in range(rows.shape[0]):
            r, p = rows[o].reshape(-1), prints[o].reshape(-1)
            miss = ((self.fp[o, r] >= 0) & (self.fp[o, r] != p)).float()
            # several positions can hit one row in a batch: average their mismatches, then one EMA step per row
            s = torch.zeros(self.rows, device=r.device).index_add_(0, r, miss)
            cnt = torch.zeros(self.rows, device=r.device).index_add_(0, r, torch.ones_like(miss))
            new = (1 - EMA) * self.crowd[o] + EMA * (s / cnt.clamp(min=1))
            self.crowd[o] = torch.where(cnt > 0, new, self.crowd[o])           # dense: no data-dependent shapes
            self.fp[o, r] = p

    # -- the map ---------------------------------------------------------------------------------------------------
    def geo(self, x, rows):
        B, T = x.shape
        win = torch.stack([F.pad(x, (k, 0), value=0)[:, :T] for k in range(self.w)], -1)   # bytes t, t-1, ... t-W+1
        z = self.geo_byte(win).reshape(B, T, self.w * 16)
        pt = (torch.sigmoid(self.geo_place(z)) * (self.g - 1)).view(B, T, self.h, 3)          # in [0, G-1]^3
        lo = pt.detach().floor().clamp(max=self.g - 2)
        fr = pt - lo                                                                        # [B,T,H,3], has grad
        off = _corner_offsets(x.device)                                                     # [8,3]
        cidx = (lo.long().unsqueeze(-2) + off)                                              # [B,T,H,8,3]
        flat = (cidx[..., 0] * self.g + cidx[..., 1]) * self.g + cidx[..., 2]               # [B,T,H,8]
        wts = torch.where(off.bool(), fr.unsqueeze(-2), 1 - fr.unsqueeze(-2)).prod(-1)      # [B,T,H,8]
        reads = torch.stack([self.grids[h](flat[:, :, h]) for h in range(self.h)], 2)       # [B,T,H,8,C]
        val = (wts.unsqueeze(-1).to(reads.dtype) * reads).sum(-2)                           # [B,T,H,C]
        crowd = self.crowd[torch.arange(rows.shape[0], device=x.device)[:, None, None], rows]  # [K,B,T]
        gate = torch.sigmoid(self.geo_gate(crowd.permute(1, 2, 0)))                         # [B,T,H]
        self.last = {"crowd": crowd.mean().detach(), "gate": gate.mean().detach()}
        return self.geo_out((gate.unsqueeze(-1).to(val.dtype) * val).reshape(B, T, self.h * self.c))

    def forward(self, x):
        rows, prints = self._rows_and_prints(x)
        out = self.base(x) + self.geo(x, rows).to(self.base.proj.weight.dtype)
        if self.training:
            self._update(rows, prints)                    # after the read: this window never sees its own stats
        return out


def extra_params(d: int, orders: int = 4) -> int:
    """Learned numbers GeoNgram adds (buffers not counted), for the 16M fit."""
    return (H * G ** 3 * C + 256 * 16 + (W * 16 + 1) * 3 * H + (orders + 1) * H + H * C * d)


def use_geo(net):
    net.ngram = GeoNgram(net.ngram, d=net.ngram.proj.out_features).to(net.ngram.proj.weight.device)
    return net
