"""
memory.py - arms M and G: Grove-Delta B plus a vector memory that B fills as it reads, and a journal of memory
versions that keeps only changes that help and lets any change be reverted.

Two memories, one interface (arm M = anchor map, arm G = 3D grid):

  anchor map   4,096 points in a 128-dimensional key space that move to where the patches are (online k-means).
               A patch is filed at its nearest point and reads its 4 nearest points (a search over all points).
  3D grid      4 heads, each a 24 x 24 x 24 cube of cells (55,296 cells in all). A learned projection places each
               patch at 3 coordinates per head; it reads and writes the 8 surrounding cells, blended by distance
               (trilinear), so a lookup costs the same however many cells there are and the placement is learned
               by gradient through the blend weights.

Between memory and model (the translation and the gate):
  write        the core's output for a patch is translated into a compact 128-number memory value by a fixed random
               orthonormal projection (the memory receives no gradient, so this side cannot be learned), and filed.
  read         what comes back is normalised and translated back to the model's width by a learned projection that
               starts at zero, then scaled by a confidence gate: a small learned layer that looks at how good the
               match was (similarity, how full the cells are) and shuts poor matches out. An empty memory gives
               exactly B, and the memory gets a say only as fast as training finds it lowers the loss.

No leakage. A window's reads all happen before its own writes; writes come from detached states, so nothing flows
back into the model's weights; writes happen in training only (evaluation uses the frozen memory, unless `online`).

The journal (the "improvement memory"). Every N optimiser steps, before training on the next batch, the memory as it
is now is compared with the last accepted version on part of that batch (text the model has not trained on yet, so
the check is fair and uses no extra data). Three branches are scored: keep the new memory, revert to the last
accepted one, or a blend of the two. The best branch wins: keep or blend becomes a new accepted version (saved to
disk with its parent, so the versions form a tree); revert rolls the bad change back automatically. Any accepted
version can also be restored by hand: `python -m gpt2.pipeline memory-log / memory-revert --to N`.

Built on GroveDelta from gdelta/gdelta/model.py, unchanged: the subclass only adds the read and write around the core.
"""
from __future__ import annotations

import json, math, os, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import record_function

from gdelta import model as M


class MemoryBase(nn.Module):
    """The translation (fixed write projection, learned zero-initialised read projection), the confidence gate, and
    the evolving branches: extra copies of the memory, written from the same patches with different settings
    (decay; for the anchor map also the read sharpness tau), which the journal scores and promotes."""

    STATE: tuple = ()
    SETTINGS: tuple = ("decay",)

    def __init__(self, d: int, dv: int = 128, decay: float = 0.99, n_feat: int = 4):
        super().__init__()
        self.dv = dv
        q, _ = torch.linalg.qr(torch.randn(d, dv))
        self.register_buffer("w_write", q)                          # fixed write translation d -> dv
        self.rnorm = M.RMSNorm(dv)
        self.out = nn.Linear(dv, d, bias=False)                     # learned read translation dv -> d
        nn.init.zeros_(self.out.weight)
        self.gate = nn.Linear(n_feat, 1)                            # confidence gate on match quality
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.register_buffer("writes", torch.zeros((), dtype=torch.long))
        self.register_buffer("decay", torch.tensor(float(decay)))
        self.branches: list[dict] = []                              # evolving copies (saved via extra state)
        self.online = False
        self._pending = None
        self.last_gate = torch.tensor(0.0)

    @property
    def writing(self) -> bool:
        return self.training or self.online

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=h.device.type, enabled=False):   # fp32 even inside fp16/bf16 autocast
            return h.float() @ self.w_write

    def read(self, x: torch.Tensor) -> torch.Tensor:
        r, feats = self.lookup(x)
        g = torch.sigmoid(self.gate(feats.to(self.gate.weight.dtype)))
        self.last_gate = g.detach().mean()
        return (g * self.out(self.rnorm(r)).float()).to(x.dtype)

    def live(self) -> dict:
        """The lead memory's buffers themselves (writes into this dict change the model's memory)."""
        return {k: getattr(self, k) for k in self.STATE}

    @torch.no_grad()
    def write(self, h, valid):
        if self._pending is None:
            return
        with torch.autocast(device_type=h.device.type, enabled=False):   # memory updates stay in fp32
            self._write(h, valid)

    def _write(self, h, valid):
        args = self._write_args(h, valid)
        self._pending = None
        if args is None:
            return
        self._file(self.live(), *args)
        for i, b in enumerate(self.branches):
            if b["values"].device != h.device:
                self.branches[i] = b = {k: t.to(h.device) for k, t in b.items()}
            self._file(b, *args)

    # journal support
    def snapshot(self) -> dict:
        return {k: getattr(self, k).detach().clone() for k in self.STATE}

    def load_snapshot(self, snap: dict):
        for k in self.STATE:
            if k in snap:                                   # versions saved before settings existed lack decay/tau
                getattr(self, k).copy_(snap[k].to(getattr(self, k).device))

    def blend(self, a: dict, b: dict) -> dict:
        out = {}
        for k in self.STATE:
            if k not in a:
                continue
            both = k in b and a[k].is_floating_point()
            out[k] = (a[k].float() + b[k].float()) / 2 if both else a[k]
        return out

    def settings(self, snap: dict) -> dict:
        default = {"decay": 0.99, "tau": 0.05}                    # what versions saved before settings used
        return {k: round(float(snap[k]) if k in snap else default[k], 5) for k in self.SETTINGS}

    def mutate(self, snap: dict, gen: torch.Generator) -> dict:
        """A child: the same contents, settings nudged (decay in log(1 - decay) space; tau in log space)."""
        child = {k: t.clone() for k, t in snap.items()}
        z = torch.randn(len(self.SETTINGS), generator=gen) * 0.5
        for zi, k in zip(z.tolist(), self.SETTINGS):
            v = float(child[k])
            if k == "decay":
                v = 1 - min(0.05, max(0.001, (1 - v) * math.exp(zi)))
            else:
                v = min(0.5, max(0.01, v * math.exp(zi)))
            child[k] = torch.tensor(v, device=child[k].device)
        return child

    def get_extra_state(self):
        return {"branches": [{k: t.detach().cpu() for k, t in b.items()} for b in self.branches]}

    def set_extra_state(self, state):
        dev = self.writes.device
        self.branches = [{k: t.to(dev) for k, t in b.items()} for b in (state or {}).get("branches", [])]

    def state_numbers(self) -> int:
        return sum(getattr(self, k).numel() for k in self.STATE if getattr(self, k).dim() > 1)


class AnchorMemory(MemoryBase):
    STATE = ("keys", "values", "usage", "writes", "decay", "tau")
    SETTINGS = ("decay", "tau")

    def __init__(self, d: int, slots: int = 4096, dk: int = 128, topk: int = 4, tau: float = 0.05,
                 reset_every: int = 200, dv: int = 128):
        super().__init__(d, dv)
        self.slots, self.dk, self.topk, self.reset_every = slots, dk, topk, reset_every
        self.q = nn.Linear(d, dk, bias=False)
        self.register_buffer("keys", F.normalize(torch.randn(slots, dk), dim=-1))
        self.register_buffer("values", torch.zeros(slots, dv))
        self.register_buffer("usage", torch.zeros(slots))
        self.register_buffer("tau", torch.tensor(float(tau)))

    def lookup(self, x):
        q = F.normalize(self.q(x).float(), dim=-1)
        keys = self.keys.clone()            # a snapshot: the write updates keys in place before backward
        sim = q @ keys.t()
        top, idx = sim.topk(min(self.topk, self.slots), dim=-1)
        use = self.usage[idx]
        filled = use > 0
        w = torch.softmax(top.masked_fill(~filled, -1e4) / self.tau, dim=-1) * filled
        r = (w.unsqueeze(-1) * self.values[idx]).sum(-2)
        feats = torch.stack([top[..., 0], top.mean(-1), filled.float().mean(-1), torch.log1p(use[..., 0]) / 10], -1)
        if self.writing:
            self._pending = q.detach()
        return r, feats.detach()

    def _write_args(self, h, valid):
        qs = self._pending[valid]
        return None if len(qs) == 0 else (qs, self.encode(h[valid]))

    def _file(self, st, qs, vs):
        """File patches (queries qs, values vs) into memory state st (a dict of tensors, updated in place)."""
        keys, values, usage = st["keys"], st["values"], st["usage"]
        if int(st["writes"]) == 0:                      # start the anchors at real patch positions
            pick = torch.randint(0, len(qs), (self.slots,), device=qs.device)
            keys.copy_(F.normalize(qs[pick] + 1e-3 * torch.randn_like(qs[pick]), dim=-1))
        js = (qs @ keys.t()).argmax(-1)                 # nearest anchor in this memory
        K, a = self.slots, 1.0 - float(st["decay"])
        cnt = torch.zeros(K, device=qs.device).index_add_(0, js, torch.ones_like(js, dtype=torch.float))
        sq = torch.zeros(K, self.dk, device=qs.device).index_add_(0, js, qs)
        sv = torch.zeros(K, self.dv, device=qs.device).index_add_(0, js, vs)
        t = cnt > 0
        keys[t] = F.normalize((1 - a) * keys[t] + a * sq[t] / cnt[t, None], dim=-1)
        empty = usage[t] <= 0
        mv = sv[t] / cnt[t, None]
        values[t] = torch.where(empty[:, None], mv, (1 - a) * values[t] + a * mv)
        usage.mul_(1 - a)
        usage[t] += cnt[t]
        st["writes"] += 1
        if int(st["writes"]) % self.reset_every == 0:   # move anchors nobody uses to where the patches are
            dead = (usage < 1e-2).nonzero().squeeze(-1)
            if len(dead):
                pick = torch.randint(0, len(qs), (len(dead),), device=qs.device)
                keys[dead] = qs[pick]
                values[dead] = 0.0
                usage[dead] = 0.0

    def blend(self, a, b):
        out = super().blend(a, b)
        out["keys"] = F.normalize(out["keys"], dim=-1)
        return out


class GridMemory(MemoryBase):
    STATE = ("values", "usage", "writes", "decay")
    _CORNERS = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])

    def __init__(self, d: int, heads: int = 4, side: int = 24, dv: int = 128):
        super().__init__(d, dv)
        self.heads, self.side, self.cells = heads, side, side ** 3
        self.coord = nn.Linear(d, 3 * heads)
        self.register_buffer("values", torch.zeros(heads, self.cells, dv))
        self.register_buffer("usage", torch.zeros(heads, self.cells))

    def _place(self, x):
        """[B,P,d] -> flat cell index [B,P,H,8] (head offset included) and trilinear weights [B,P,H,8]."""
        B, P, _ = x.shape
        G = self.side
        c = torch.sigmoid(self.coord(x).float()).view(B, P, self.heads, 3) * (G - 1)
        base = c.detach().floor().clamp(0, G - 2)
        frac = c - base                                               # carries the gradient to the projection
        off = self._CORNERS.to(x.device)                              # [8,3]
        cell = base.long().unsqueeze(-2) + off                        # [B,P,H,8,3]
        idx = cell[..., 0] + G * cell[..., 1] + G * G * cell[..., 2]
        idx = idx + (torch.arange(self.heads, device=x.device) * self.cells).view(1, 1, -1, 1)
        f = frac.unsqueeze(-2)                                        # [B,P,H,1,3]
        w = torch.where(off.bool(), f, 1 - f).prod(-1)                # [B,P,H,8]
        return idx, w

    def lookup(self, x):
        idx, w = self._place(x)
        flat_v = self.values.view(-1, self.dv)
        use = self.usage.view(-1)[idx]                                # [B,P,H,8]
        filled = (use > 0).float()
        wf = w * filled
        r = (wf.unsqueeze(-1) * flat_v[idx]).sum(-2).mean(-2)         # [B,P,dv]
        cover = wf.sum(-1)                                            # [B,P,H]
        feats = torch.stack([cover.mean(-1), w.max(-1).values.mean(-1), (cover > 0).float().mean(-1),
                             torch.log1p((w * use).sum(-1)).mean(-1) / 10], -1)
        if self.writing:
            self._pending = (idx.detach(), w.detach())
        return r, feats.detach()

    def _write_args(self, h, valid):
        idx, w = self._pending
        vs = self.encode(h[valid])
        return None if len(vs) == 0 else (idx[valid], w[valid], vs)

    def _file(self, st, idx, w, vs):
        flat_v, flat_u = st["values"].view(-1, self.dv), st["usage"].view(-1)
        decay = float(st["decay"])
        for hd in range(self.heads):                                  # one head at a time keeps memory small
            ix, wh = idx[:, hd].reshape(-1), w[:, hd]
            S = torch.zeros(self.cells * self.heads, self.dv, device=vs.device).index_add_(
                0, ix, (wh.unsqueeze(-1) * vs.unsqueeze(1)).reshape(-1, self.dv))
            Wt = torch.zeros(self.cells * self.heads, device=vs.device).index_add_(0, ix, wh.reshape(-1))
            t = Wt > 1e-6
            mean = S[t] / Wt[t, None]
            rate = (1 - decay ** Wt[t]).unsqueeze(-1)                 # more weight filed here -> a bigger step
            empty = flat_u[t] <= 0
            flat_v[t] = torch.where(empty[:, None], mean, (1 - rate) * flat_v[t] + rate * mean)
            flat_u[t] = flat_u[t] * decay + Wt[t]
        st["writes"] += 1


_B_FORWARD = M.GroveDelta.forward                     # the unpatched forward (fast.enable(pool=True) replaces it)


class GroveDeltaMem(M.GroveDelta):
    """GroveDelta(counters=False) with a memory between the patch encoder and the delta-rule core."""

    def __init__(self, kind: str = "anchor", slots: int = 4096, dk: int = 128, topk: int = 4,
                 grid_heads: int = 4, grid_side: int = 24, dv: int = 128, **kw):
        super().__init__(counters=False, **kw)
        d = self.emb.weight.shape[1]
        self.kind = kind
        self.mem = (AnchorMemory(d, slots=slots, dk=dk, topk=topk, dv=dv) if kind == "anchor" else
                    GridMemory(d, heads=grid_heads, side=grid_side, dv=dv))

    def forward(self, x, feats=None):
        """As GroveDelta.forward (arm B), with the memory read added to the core's input and the write after it."""
        B, T = x.shape
        e = self.emb(x) + self.ngram(x)
        enc = e + self.enc_out(self.enc(e))
        bnd = M.boundaries(x, self.max_patch)
        n = bnd.sum(1)
        if M.GroveDelta.forward is not _B_FORWARD:              # GPT2_FAST pool/bucket: fast.py's sort-free pooling
            from gdelta import fast
            pv, _ = fast._pool(enc, bnd)
            P = pv.shape[1]
        else:
            P = int(n.max().item()) if T else 0
            pos = torch.where(bnd, torch.arange(T, device=x.device).expand(B, T), torch.full_like(x, T))
            pos = pos.sort(1).values[:, :P]
            pv = enc.gather(1, pos.clamp(max=T - 1).unsqueeze(-1).expand(-1, -1, enc.shape[-1]))
        with record_function("mod:mem"):                   # labelled for the `profile` command
            r = self.mem.read(pv)
        h = self.core_in(pv) + r
        for blk in self.blocks:
            h = blk(h)
        h = self.core_out(h)
        if self.mem.writing:
            with record_function("mod:mem"):
                self.mem.write(h.detach(), torch.arange(P, device=x.device)[None] < n[:, None])
        cum = bnd.long().cumsum(1) - 1
        c = h.gather(1, cum.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        c = torch.where((cum >= 0).unsqueeze(-1), c, torch.zeros_like(c))
        z = e + self.ctx(c)
        for i, layer in enumerate(self.dec):
            z = z + layer(self.dec_norm[i](z))
        return self.head(self.dec_norm[2](z))


def mem_settings() -> dict:
    """GPT2_MEM_SLOTS (anchor map, 4096), GPT2_MEM_GRID ('heads x side', 4x24), GPT2_MEM_LAYERS (core layers;
    default: B's count at this size)."""
    out = {"slots": int(os.environ.get("GPT2_MEM_SLOTS", "4096"))}
    hs = os.environ.get("GPT2_MEM_GRID", "4x24").lower().split("x")
    out["grid_heads"], out["grid_side"] = int(hs[0]), int(hs[1])
    if os.environ.get("GPT2_MEM_LAYERS"):
        out["layers"] = int(os.environ["GPT2_MEM_LAYERS"])
    return out


# ---------------------------------------------------------------------------------------------------------------
# The journal: accepted memory versions as a tree, automatic rollback of changes that hurt, manual revert
# ---------------------------------------------------------------------------------------------------------------

class MemoryJournal:
    """The evolving memory tree. memjournal_{name}/journal.json lists every check: the step, each branch scored (its
    settings and bits per byte), the branch chosen, and the version it produced with its parent; v{n}.pt holds the
    memory of accepted version n (the newest `keep` stay on disk, the current one always).

    At each check the candidates are: keep (the lead memory as it is), revert (the last accepted version), blend
    (their average), and every evolving branch (copies written from the same patches with mutated settings). The
    best on held-out text becomes the lead; keep, blend or a branch becomes a new accepted version (revert rolls the
    change back). Then `n_branches` children of the winner are spawned with nudged settings, and they learn
    alongside the lead until the next check: a tree of memory versions that evolves under the model's own feedback."""

    def __init__(self, work: Path, name: str, keep: int = 10, tol: float = 0.0, n_branches: int = 2, seed: int = 0):
        self.dir = Path(work) / f"memjournal_{name}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path, self.keep, self.tol, self.n_branches = self.dir / "journal.json", keep, tol, n_branches
        self.meta = json.loads(self.path.read_text()) if self.path.exists() else {"current": None, "nodes": [],
                                                                                   "versions": {}}
        self.gen = torch.Generator().manual_seed(seed + len(self.meta["nodes"]))

    def _save_version(self, mem: MemoryBase, step: int, parent, note: str) -> int:
        v = 1 + max([int(k) for k in self.meta["versions"]] or [-1])
        snap = mem.snapshot()
        torch.save({k: t.cpu() for k, t in snap.items()}, self.dir / f"v{v}.pt")
        self.meta["versions"][str(v)] = {"step": step, "parent": parent, "note": note, "time": time.time(),
                                         "settings": mem.settings(snap)}
        self.meta["current"] = v
        on_disk = sorted(int(p.stem[1:]) for p in self.dir.glob("v*.pt"))
        for old in on_disk[: max(0, len(on_disk) - self.keep)]:
            if old != v:
                (self.dir / f"v{old}.pt").unlink()
                self.meta["versions"][str(old)]["on_disk"] = False
        return v

    def load_version(self, v: int) -> dict:
        p = self.dir / f"v{v}.pt"
        if not p.exists():
            raise FileNotFoundError(f"version {v} is not on disk (only the newest {self.keep} are kept)")
        return torch.load(p, map_location="cpu", weights_only=False)

    def write(self):
        self.path.write_text(json.dumps(self.meta, indent=1))

    def _spawn(self, mem: MemoryBase):
        base = mem.snapshot()
        mem.branches = [mem.mutate(base, self.gen) for _ in range(self.n_branches)]

    def check(self, step: int, mem: MemoryBase, probe) -> dict:
        """probe() -> mean bits per byte on held-out text with the memory frozen."""
        cur = mem.snapshot()
        if self.meta["current"] is None:
            v = self._save_version(mem, step, None, "first version")
            node = {"step": step, "branches": {"keep": probe()}, "settings": {"keep": mem.settings(cur)},
                    "chosen": "keep", "version": v}
        else:
            last = {k: t.to(cur[k].device) for k, t in self.load_version(self.meta["current"]).items()}
            cands = {"keep": cur, "revert": last, "blend": mem.blend(cur, last)}
            cands.update({f"branch{i}": {k: t.to(cur[k].device) for k, t in b.items()}
                          for i, b in enumerate(mem.branches)})
            scores = {}
            for name, snap in cands.items():
                mem.load_snapshot(snap)
                scores[name] = probe()
            best = min(scores, key=lambda k: (scores[k] - (self.tol if k == "keep" else 0.0), k != "keep"))
            mem.load_snapshot(cands[best])
            settings = {k: mem.settings(s) for k, s in cands.items()}
            if best == "revert":
                node = {"step": step, "branches": scores, "settings": settings, "chosen": "revert",
                        "version": self.meta["current"],
                        "note": "the memory's changes since the last version made held-out bits worse: rolled back"}
            else:
                v = self._save_version(mem, step, self.meta["current"], best)
                node = {"step": step, "branches": scores, "settings": settings, "chosen": best, "version": v}
        self._spawn(mem)
        node["spawned"] = [mem.settings(b) for b in mem.branches]
        self.meta["nodes"].append(node)
        self.write()
        return node

    def manual_revert(self, v: int) -> dict:
        snap = self.load_version(v)
        self.meta["nodes"].append({"step": None, "chosen": "manual revert", "version": v, "time": time.time()})
        self.meta["current"] = v
        self.write()
        return snap
