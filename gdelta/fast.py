"""
fast.py - GPU fast paths for GroveDelta: the same maths with fewer, fused kernels. model.py is left unchanged (the
published 8M results came from it); enable() patches the classes in place.

  minGRU scans   flash-linear-attention's fused HGRN kernel (h_t = exp(g_t) h_{t-1} + x_t) instead of a fp32
                 log-space scan built from logcumsumexp; g = log(1 - z), x = z * g(h~)
  patch pooling  scatter by cumulative patch index instead of sorting every position
  compile        torch.compile on the byte-level parts and each delta-rule block (fla's kernels opt out of
                 compilation themselves)

    from gdelta import fast; fast.enable(hgrn=True, pool=True)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import model as M

_ORIG = {"mingru": M.MinGRU.forward, "gd": M.GroveDelta.forward}


def _mingru_hgrn(self, x):
    from fla.ops.hgrn import chunk_hgrn
    k, hh = self.lin(x).float().chunk(2, -1)
    g = -F.softplus(k)                                            # log(1 - z), <= 0
    v = torch.sigmoid(k) * torch.where(hh >= 0, hh + 0.5, torch.sigmoid(hh))
    o, _ = chunk_hgrn(v.contiguous(), g.contiguous())
    return o.to(x.dtype)


def _pool(enc, bnd):
    """Encoder states at patch ends, packed per row: [B, P, D] without sorting. Matches the sort-based version."""
    B, T, D = enc.shape
    cum = bnd.long().cumsum(1)
    P = int(cum[:, -1].max().item()) if T else 0
    pv = enc.new_zeros(B, max(P, 1), D)
    rows, cols = bnd.nonzero(as_tuple=True)
    pv[rows, cum[rows, cols] - 1] = enc[rows, cols]
    if P < pv.shape[1] or P == 0:
        pv = pv[:, :P]
    # rows with fewer patches keep zeros at the end; the original padded with the last byte's state. Padding sits
    # after every real patch, so causal blocks never let it reach a real position.
    return pv, cum


def _gd_forward(self, x, feats=None):
    B, T = x.shape
    e = self.emb(x) + self.ngram(x)
    if self.counters:
        e = e + self.feat(feats.to(e.dtype))
    enc = e + self.enc_out(self.enc(e))
    bnd = M.boundaries(x, self.max_patch)
    pv, cum = _pool(enc, bnd)
    h = self.core_in(pv)
    for blk in self.blocks:
        h = blk(h)
    h = self.core_out(h)
    idx = cum - 1
    c = h.gather(1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
    c = torch.where((idx >= 0).unsqueeze(-1), c, torch.zeros_like(c))
    z = e + self.ctx(c)
    for i, layer in enumerate(self.dec):
        z = z + layer(self.dec_norm[i](z))
    return self.head(self.dec_norm[2](z))


def gdr_chunk(q, k, v, g, beta, C: int = 64):
    """The same recurrence as model.gdr_recurrent, in chunks of C steps written as batched matrix products (cuBLAS
    instead of Triton). Within a chunk the delta-rule updates solve a unit lower-triangular system; only the state
    hand-off between chunks is sequential. fp32 throughout."""
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    pad = (-T) % C
    q, k, v = (F.pad(t.float(), (0, 0, 0, 0, 0, pad)) for t in (q, k, v))
    g, beta = (F.pad(t.float(), (0, 0, 0, pad)) for t in (g, beta))
    N = (T + pad) // C
    q, k, v = (t.view(B, N, C, H, -1).permute(0, 3, 1, 2, 4) for t in (q, k, v))     # [B,H,N,C,d]
    g, beta = (t.view(B, N, C, H).permute(0, 3, 1, 2) for t in (g, beta))           # [B,H,N,C]
    G = g.cumsum(-1)
    tril = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    Mx = torch.where(tril, G[..., :, None] - G[..., None, :], float("-inf")).exp()   # exp(G_i - G_j), j <= i
    eye = torch.eye(C, device=q.device)
    A = (beta[..., None] * Mx * (k @ k.transpose(-1, -2))) * (1 - eye)
    Tm = torch.linalg.solve_triangular(A + eye, eye.expand_as(A), upper=False, unitriangular=True)
    W = Tm @ ((beta * G.exp())[..., None] * k)
    Ut = Tm @ (beta[..., None] * v)
    Aqk = (q @ k.transpose(-1, -2)) * Mx
    kend = k * (G[..., -1:] - G).exp()[..., None]
    S = q.new_zeros(B, H, dk, dv)
    outs = []
    for n in range(N):
        u = Ut[:, :, n] - W[:, :, n] @ S
        outs.append((q[:, :, n] * G[:, :, n].exp()[..., None]) @ S + Aqk[:, :, n] @ u)
        S = G[:, :, n, -1].exp()[..., None, None] * S + kend[:, :, n].transpose(-1, -2) @ u
    o = torch.stack(outs, 2).permute(0, 2, 3, 1, 4).reshape(B, N * C, H, dv)[:, :T]
    return o, S


def mm_fn(q, k, v, g, beta, scale=1.0, output_final_state=False):
    """Drop-in for model.FLA['fn']."""
    return gdr_chunk(q * scale if scale != 1.0 else q, k, v, g, beta)


class GroveDeltaUF(M.GroveDelta):
    """Ultrafast variant: no per-byte recurrence. Bytes get embeddings + hashed n-grams + a short causal convolution;
    the 8 delta-rule blocks run once per patch as before; the byte decoder is one causal convolution and a small
    feed-forward layer conditioned on the last finished patch."""

    def __init__(self, d: int = 256, layers: int = 8, heads: int = 4, max_patch: int = 8, ngram_rows: int = 1 << 16,
                 words_per_patch: int = 1):
        torch.nn.Module.__init__(self)
        self.counters, self.max_patch, self.wpp = False, max_patch, words_per_patch
        self.emb = torch.nn.Embedding(256, d)
        self.ngram = M.HashNgram(rows=ngram_rows, out=d)
        self.conv_in = M.ShortConv(d)
        self.enc_out = torch.nn.Linear(d, d)
        self.core_in = M.RMSNorm(d)
        self.blocks = torch.nn.ModuleList(M.GDNBlock(d, heads) for _ in range(layers))
        self.core_out = M.RMSNorm(d)
        self.ctx = torch.nn.Linear(d, d, bias=False)
        self.conv_out = M.ShortConv(d)
        self.dec_norm = torch.nn.ModuleList(M.RMSNorm(d) for _ in range(2))
        self.ff = M.SwiGLU(d, 2 * d)
        self.head = torch.nn.Linear(d, 256)

    def forward(self, x, feats=None):
        e = self.emb(x) + self.ngram(x)
        enc = e + self.enc_out(F.silu(self.conv_in(e)))
        bnd = M.boundaries(x, self.max_patch)
        if self.wpp > 1:                                  # keep every wpp-th boundary: fewer, longer patches
            bnd = bnd & (bnd.long().cumsum(1) % self.wpp == 0)
        pv, cum = _pool(enc, bnd)
        h = self.core_in(pv)
        for blk in self.blocks:
            h = blk(h)
        h = self.core_out(h)
        idx = cum - 1
        c = h.gather(1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        c = torch.where((idx >= 0).unsqueeze(-1), c, torch.zeros_like(c))
        z = e + self.ctx(c)
        z = z + F.silu(self.conv_out(self.dec_norm[0](z)))
        z = z + self.ff(self.dec_norm[1](z))
        return self.head(z)


def enable(hgrn: bool = True, pool: bool = True):
    M.MinGRU.forward = _mingru_hgrn if hgrn else _ORIG["mingru"]
    M.GroveDelta.forward = _gd_forward if pool else _ORIG["gd"]


def disable():
    enable(hgrn=False, pool=False)


def compile_model(net):
    """torch.compile the pieces that are plain PyTorch; fla kernels are excluded by fla itself."""
    if isinstance(net, GroveDeltaUF):
        for name in ("emb", "ngram", "conv_in", "enc_out", "ctx", "conv_out", "ff", "head"):
            setattr(net, name, torch.compile(getattr(net, name)))
        for i, blk in enumerate(net.blocks):
            net.blocks[i] = torch.compile(blk)
        return net
    if isinstance(net, M.GroveDelta):
        net.emb = torch.compile(net.emb)
        net.ngram = torch.compile(net.ngram)
        net.enc_out = torch.compile(net.enc_out)
        for i, blk in enumerate(net.blocks):
            net.blocks[i] = torch.compile(blk)
        net.head = torch.compile(net.head)
        return net
    return torch.compile(net)
