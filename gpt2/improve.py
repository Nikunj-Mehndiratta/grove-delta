"""
improve.py - candidate improvements to Grove-Delta, each behind its own switch so the CPU sim (gpt2/sim.py) can test
them one at a time against the current best Grove (arm K: recall layer + 4 concatenated hashed tables, lr 4e-3).
All are attention-free. With no switch set, nothing here changes the model or the optimiser.

  SIM_DPROD=2       DeltaProduct-style core (Siems et al. 2025): each patch writes TWO key/value pairs into the
                    delta-rule state instead of one (two Householder steps per patch), so the fixed state can store and
                    overwrite more per step. Built by interleaving: the core runs the ordinary gated delta rule over a
                    sequence twice as long, [k1, k2] per patch, decay applied on the first write only, the read taken
                    after the second. Costs one extra key and value projection per block and 2x core time.
  SIM_MTP=w         multi-byte prediction: an extra head predicts byte t+2 from the decoder's final state; its loss is
                    added with weight w during training only (Gloeckle et al. 2024 found byte-level models gain most
                    from predicting several bytes ahead). Evaluation uses the ordinary next-byte head. The extra head's
                    parameters are counted when matching sizes, though it is unused at inference.
  SIM_TABLE_WD=0    no weight decay on the hashed n-gram tables (AdamW otherwise shrinks every row every step, even
                    rows a batch never touched), and SIM_TABLE_LR=m multiplies their learning rate by m.
  SIM_MUON=lr       Muon (Jordan et al. 2024) for the hidden 2-D weight matrices (projections inside the encoder, core,
                    decoder): momentum, then the update orthogonalised by 5 Newton-Schulz steps. Embeddings, the
                    n-gram tables, the output head, norms, biases and convolutions stay on AdamW. lr is Muon's peak
                    learning rate (0.02 is the usual value); the same warmup and cosine schedule scales it.
  SIM_MUON_REL=r    the same, with Muon's peak learning rate r x the AdamW one, so a learning-rate sweep tunes both
                    together (r = 5 gives the screened 0.02 at lr 4e-3). Works for GPT-2 (arm A) too: its token and
                    position embeddings and output head stay on AdamW.
  (wider state: SIM_B_HEADS=1 at d=128 gives one 128x128 state per block instead of two 64x64 ones; sim.py has it.)
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from gdelta import model as M

DPROD = int(os.environ.get("SIM_DPROD", "1"))
MTP = float(os.environ.get("SIM_MTP", "0"))
TABLE_WD = os.environ.get("SIM_TABLE_WD", "")
TABLE_LR = float(os.environ.get("SIM_TABLE_LR", "1"))
MUON = float(os.environ.get("SIM_MUON", "0"))
MUON_REL = float(os.environ.get("SIM_MUON_REL", "0"))
_AUX = {"loss": None}


def active() -> dict:
    return {k: v for k, v in (("dprod", DPROD if DPROD > 1 else None), ("mtp", MTP or None),
                              ("table_wd", TABLE_WD or None), ("table_lr", TABLE_LR if TABLE_LR != 1 else None),
                              ("muon", MUON or None), ("muon_rel", MUON_REL or None)) if v is not None}


def uses_muon() -> bool:
    return bool(MUON or MUON_REL)


# ---------------------------------------------------------------------------------------------------------------
# DeltaProduct block
# ---------------------------------------------------------------------------------------------------------------

class GDPBlock(M.GDNBlock):
    """GDNBlock with n_h = 2 delta-rule writes per step."""

    def __init__(self, d: int, heads: int):
        super().__init__(d, heads)
        self.kv2 = nn.Linear(d, 2 * d, bias=False)
        self.convs2 = nn.ModuleList(M.ShortConv(d) for _ in range(2))
        self.b2 = nn.Linear(d, heads)

    def forward(self, x):
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = (F.silu(c(t)) for c, t in zip(self.convs, self.qkv(h).chunk(3, -1)))
        k2, v2 = (F.silu(c(t)) for c, t in zip(self.convs2, self.kv2(h).chunk(2, -1)))
        q = F.normalize(q.float().view(B, T, self.h, self.dh), dim=-1) * self.dh ** -0.5
        k = F.normalize(k.float().view(B, T, self.h, self.dh), dim=-1)
        k2 = F.normalize(k2.float().view(B, T, self.h, self.dh), dim=-1)
        v, v2 = v.float().view(B, T, self.h, self.dh), v2.float().view(B, T, self.h, self.dh)
        a, b = self.ab(h).float().chunk(2, -1)
        g = -self.A_log.exp() * F.softplus(a + self.dt_bias)
        beta, beta2 = torch.sigmoid(b), torch.sigmoid(self.b2(h).float())
        il = lambda u, w: torch.stack([u, w], 2).flatten(1, 2)          # noqa: E731  [B,T,..] x2 -> [B,2T,..]
        o = M.gated_delta_rule(il(torch.zeros_like(q), q), il(k, k2), il(v, v2), il(g, torch.zeros_like(g)),
                               il(beta, beta2))[:, 1::2]
        o = self.onorm(o).reshape(B, T, D).to(x.dtype) * F.silu(self.gate(h))
        x = x + self.o(o)
        return x + self.mlp(self.n2(x))


def dprod_reference(q, k, v, k2, v2, g, beta, beta2):
    """Direct recurrence with two writes per step, for the test."""
    B, T, H, dk = k.shape
    S = q.new_zeros(B, H, dk, v.shape[-1])
    outs = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        for kk, vv, bb in ((k[:, t], v[:, t], beta[:, t]), (k2[:, t], v2[:, t], beta2[:, t])):
            u = (vv - torch.einsum("bhkv,bhk->bhv", S, kk)) * bb[..., None]
            S = S + torch.einsum("bhk,bhv->bhkv", kk, u)
        outs.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]))
    return torch.stack(outs, 1)


# ---------------------------------------------------------------------------------------------------------------
# Multi-byte prediction head
# ---------------------------------------------------------------------------------------------------------------

def _capture_final_state(net):
    """Record the decoder's final normed state on every forward (input of dec_norm[2] -> its output)."""
    def hook(_mod, _inp, out):
        net._zf = out
    net.dec_norm[2].register_forward_hook(hook)


def mtp_loss(net, x, m):
    """Bits of byte t+2 predicted at position t, summed over target positions (training only). x [B,L] the window,
    m [B,L-1] target mask of the next-byte loss."""
    zf = net._zf                                                        # [B,L-1,d], position t sees bytes <= t
    lg = net.mtp_head(zf[:, :-1]).reshape(-1, 256).float()
    ce = F.cross_entropy(lg, x[:, 2:].reshape(-1), reduction="none")
    return (ce * m[:, 1:].reshape(-1)).sum() / M.LN2


# ---------------------------------------------------------------------------------------------------------------
# Building the model
# ---------------------------------------------------------------------------------------------------------------

def wrap_ctor(ctor):
    """Apply the model switches inside the constructor, so sim.py's size matching counts the extra parameters."""
    if DPROD <= 1 and not MTP:
        return ctor

    def build(L):
        net = ctor(L)
        if DPROD > 1:
            assert DPROD == 2, "only n_h = 2 is implemented"
            d, heads = net.emb.weight.shape[1], net.blocks[0].h
            net.blocks = nn.ModuleList(GDPBlock(d, heads) for _ in range(len(net.blocks)))
        if MTP:
            net.mtp_head = nn.Linear(net.emb.weight.shape[1], 256)
            _capture_final_state(net)
        return net
    return build


def aux_bits(net, x, m):
    """Extra training loss in bits (0 when no switch adds one)."""
    if MTP and getattr(net, "mtp_head", None) is not None and net.training and torch.is_grad_enabled():
        return MTP * mtp_loss(net, x, m)
    return None


# ---------------------------------------------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------------------------------------------

def newton_schulz(G, steps: int = 5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.setdefault("buf", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                u = newton_schulz(p.grad + g["momentum"] * buf)
                p.add_(u.to(p.dtype), alpha=-g["lr"] * max(1.0, p.shape[0] / p.shape[1]) ** 0.5)


class Combined:
    """Several optimisers behind one interface (step, zero_grad, param_groups, state_dict)."""

    def __init__(self, *opts):
        self.opts = [o for o in opts if o is not None]

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def step(self):
        for o in self.opts:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, sd):
        for o, s in zip(self.opts, sd):
            o.load_state_dict(s)


def make_optimizer(net, lr: float, weight_decay: float = 0.1, betas=(0.9, 0.95)):
    """sim.py's AdamW (decay on matrices, none on vectors) with the optimiser switches applied. Each group carries
    lr_mult; the training loop sets lr = schedule * lr_mult."""
    tables = set()
    if hasattr(net, "ngram"):
        tables = {id(t.weight) for t in net.ngram.tables}
    keep_adam = {id(p) for name, p in net.named_parameters()
                 if name.startswith(("emb.", "head.", "mtp_head.", "ngram.tables", "recall.", "pos_emb.", "fb_in.", "ngram.geo_",
                                  "transformer.wte", "transformer.wpe", "lm_head")) or p.dim() != 2}
    groups = {"decay": [], "other": [], "tables": [], "muon": []}
    for p in net.parameters():
        if id(p) in tables:
            groups["tables"].append(p)
        elif uses_muon() and id(p) not in keep_adam:
            groups["muon"].append(p)
        elif p.dim() >= 2:
            groups["decay"].append(p)
        else:
            groups["other"].append(p)
    t_wd = float(TABLE_WD) if TABLE_WD else weight_decay
    adam = torch.optim.AdamW([
        {"params": groups["decay"], "weight_decay": weight_decay, "lr_mult": 1.0},
        {"params": groups["other"], "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": groups["tables"], "weight_decay": t_wd, "lr_mult": TABLE_LR}], lr=lr, betas=betas)
    m_lr = MUON or MUON_REL * lr
    muon = Muon([{"params": groups["muon"], "lr_mult": m_lr / lr}], lr=m_lr) if groups["muon"] else None
    return Combined(adam, muon) if muon is not None else adam
