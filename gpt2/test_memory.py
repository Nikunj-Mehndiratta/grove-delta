"""
test_memory.py - checks for arms M (anchor map) and G (3D grid) and the memory journal, on CPU at smoke size.

    python gdelta/gpt2/test_memory.py

For both memories:
  1. With an empty memory, the model computes exactly what B computes (the read starts as a no-op).
  2. No leakage within a window: a training forward gives exactly the outputs of a frozen copy of the memory as it
     was before the call (the window's own writes only affect later windows), and backward works after the write.
  3. Causal in time: changing bytes after position t never changes the logits up to t.
  4. Training forwards write, evaluation forwards do not, unless `online` is on.
  5. The memory is part of the state dict, so a checkpoint restores it exactly.
  6. Once filled, the memory changes predictions; the confidence gate gets a gradient.
  8. Evolving branches are written from the same patches with their own settings, drift from the lead, and are
     saved in the checkpoint.
The journal (the evolving memory tree):
  7. A change that lowers held-out bits is kept as a new version (with its parent); one that raises them is rolled
     back; a manual revert restores any accepted version exactly; a branch that scores better is promoted to lead
     and a new version, and children are spawned from it.
"""
from __future__ import annotations

import copy, os, shutil, sys, tempfile
from pathlib import Path

os.environ["GDELTA_SMOKE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from gdelta import model as M
from gpt2.memory import GroveDeltaMem, MemoryJournal

KW = dict(d=32, layers=2, heads=2, ngram_rows=256)
MEM = dict(slots=64, dk=16, grid_heads=2, grid_side=6, dv=16)


def text(n, seed):
    g = torch.Generator().manual_seed(seed)
    words = [bytes(torch.randint(97, 123, (int(torch.randint(1, 9, (1,), generator=g)),), generator=g).tolist())
             for _ in range(n)]
    return torch.tensor(list(b" ".join(words)), dtype=torch.long)


def batch(b, length, seed):
    return torch.stack([text(200, seed + i)[:length] for i in range(b)])


def check_kind(kind):
    torch.manual_seed(0)
    net = GroveDeltaMem(kind=kind, **MEM, **KW).to("cpu")     # .to() must work (training moves the model)
    base = M.GroveDelta(counters=False, **KW)
    base.load_state_dict({k: v for k, v in net.state_dict().items() if not k.startswith("mem.")})
    x = batch(3, 120, 1)
    net.eval(), base.eval()
    with torch.no_grad():
        assert torch.allclose(net(x), base(x), atol=1e-6)
    print(f"[{kind}] 1 OK: with an empty memory it equals B")

    net.train()
    for s in range(5):
        net(batch(4, 120, 100 + s))
    with torch.no_grad():
        net.mem.out.weight.normal_(0, 0.5)
        net.mem.gate.bias.fill_(2.0)
    assert int(net.mem.writes) == 5 and (net.mem.usage > 0).sum() > 0

    frozen = copy.deepcopy(net).eval()
    net.train()
    y_train = net(x)
    y_train.float().square().mean().backward()
    assert net.mem.out.weight.grad is not None and net.mem.gate.weight.grad is not None
    proj = net.mem.q if kind == "anchor" else net.mem.coord
    assert proj.weight.grad is not None and proj.weight.grad.abs().sum() > 0, "placement gets no gradient"
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        y_frozen = frozen(x)
    assert torch.allclose(y_train, y_frozen, atol=1e-5), (y_train - y_frozen).abs().max()
    assert not torch.equal(net.mem.values, frozen.mem.values), "training forward did not write"
    print(f"[{kind}] 2 OK: a window never reads its own writes; backward works; placement and gate learn")

    net.eval()
    t = 60
    x2 = x.clone()
    x2[:, t + 1:] = batch(3, 120, 999)[:, t + 1:]
    with torch.no_grad():
        a, b = net(x), net(x2)
    assert torch.allclose(a[:, : t + 1], b[:, : t + 1], atol=1e-5), "future bytes changed past predictions"
    print(f"[{kind}] 3 OK: bytes after t never change predictions up to t")

    before = copy.deepcopy(net.mem.state_dict())
    with torch.no_grad():
        net(x)
    assert all(torch.equal(before[k], v) for k, v in net.mem.state_dict().items() if torch.is_tensor(v)),         "eval forward wrote"
    net.mem.online = True
    with torch.no_grad():
        net(x)
    net.mem.online = False
    assert not torch.equal(before["values"], net.mem.values), "online eval did not write"
    print(f"[{kind}] 4 OK: evaluation leaves the memory alone unless online is switched on")

    other = GroveDeltaMem(kind=kind, **MEM, **KW)
    other.load_state_dict(copy.deepcopy(net.state_dict()))
    other.eval()
    with torch.no_grad():
        assert torch.equal(other(x), net(x))
    print(f"[{kind}] 5 OK: the memory is saved and restored with the checkpoint")

    with torch.no_grad():
        wiped = copy.deepcopy(net)
        wiped.mem.usage.zero_()
        assert not torch.allclose(net(x), wiped(x), atol=1e-4)
    print(f"[{kind}] 6 OK: once filled, the memory changes predictions")

    # 8. evolving branches: written from the same patches with their own settings, saved with the checkpoint
    gen = torch.Generator().manual_seed(3)
    net.mem.branches = [net.mem.mutate(net.mem.snapshot(), gen) for _ in range(2)]
    assert all(net.mem.settings(b) != net.mem.settings(net.mem.snapshot()) for b in net.mem.branches)
    before = [b["values"].clone() for b in net.mem.branches]
    net.train()
    net(batch(4, 120, 500))
    assert all(not torch.equal(b0, b["values"]) for b0, b in zip(before, net.mem.branches)), "branches not written"
    assert not torch.equal(net.mem.branches[0]["values"], net.mem.values), "a branch should drift from the lead"
    other = GroveDeltaMem(kind=kind, **MEM, **KW)
    other.load_state_dict(copy.deepcopy(net.state_dict()))
    assert len(other.mem.branches) == 2 and all(torch.equal(a["values"], b["values"])
                                                for a, b in zip(other.mem.branches, net.mem.branches))
    print(f"[{kind}] 8 OK: evolving branches learn alongside the lead with their own settings and are checkpointed")

    # 9. training under 16-bit autocast (as on the GPUs): the memory write must stay in fp32 and not fail
    net.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = net(batch(4, 120, 700))
    y.float().mean().backward()
    net.zero_grad(set_to_none=True)
    assert net.mem.values.dtype == torch.float32 and all(b["values"].dtype == torch.float32 for b in net.mem.branches)
    print(f"[{kind}] 9 OK: training under 16-bit autocast writes the memory in fp32")
    net.mem.branches = []
    return net


def check_journal(net):
    work = Path(tempfile.mkdtemp())
    try:
        j = MemoryJournal(work, "M", keep=3)
        mem = net.mem
        target = {"score": None}

        def probe():                                   # a stand-in: bits = distance of values from a target
            return float((mem.values - target["score"]).abs().mean())

        target["score"] = mem.values.clone()
        n0 = j.check(0, mem, probe)                    # first version
        assert n0["chosen"] == "keep" and j.meta["current"] == 0
        v0 = mem.snapshot()
        # a good change: values move toward the target -> kept as v1 with parent 0
        target["score"] = mem.values + 1.0
        with torch.no_grad():
            mem.values.add_(0.9)
        n1 = j.check(10, mem, probe)
        assert n1["chosen"] in ("keep", "blend") and j.meta["current"] == 1 and j.meta["versions"]["1"]["parent"] == 0
        v1 = mem.snapshot()
        # a bad change: values move away from the target -> rolled back to v1
        with torch.no_grad():
            mem.values.add_(-5.0)
        n2 = j.check(20, mem, probe)
        assert n2["chosen"] == "revert" and j.meta["current"] == 1
        assert torch.equal(mem.values, v1["values"]), "rollback did not restore the last accepted version"
        # manual revert to v0
        snap = j.manual_revert(0)
        mem.load_snapshot(snap)
        assert torch.equal(mem.values, v0["values"]) and j.meta["current"] == 0
        # a reloaded journal sees the same history
        j2 = MemoryJournal(work, "M")
        assert j2.meta["current"] == 0 and len(j2.meta["nodes"]) == 4
        # the tree evolves: a branch that scores better on held-out text becomes the lead and a new version
        target["score"] = mem.values.clone() + 3.0
        with torch.no_grad():
            mem.branches[0]["values"].copy_(target["score"])            # this branch happens to fit best
        n3 = j.check(30, mem, probe)
        assert n3["chosen"] == "branch0", n3
        assert torch.equal(mem.values, target["score"]) and j.meta["versions"][str(n3["version"])]["parent"] == 0
        assert len(mem.branches) == 2 and len(n3["spawned"]) == 2, "children were not spawned from the winner"
        print("7 OK: the journal keeps improvements (with parents), rolls back a change that hurts, reverts by hand,"
              " and promotes a better branch, then spawns its children")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    nets = {k: check_kind(k) for k in ("anchor", "grid")}
    check_journal(nets["anchor"])
    print("MEMORY TESTS PASSED")


if __name__ == "__main__":
    main()
