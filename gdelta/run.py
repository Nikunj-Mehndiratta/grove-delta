"""
run.py - the Grove-Delta falsification run (reports/Grove native sequence model.md, "The smallest falsifying
experiment"). Four arms on TinyStories at about 7.5M dense parameters each:

    A  Llama-style BPE transformer               (GPU)
    B  Grove-Delta without Grove-CM               (GPU)
    C  Grove-Delta with Grove-CM features + mixer (GPU)
    D  Grove-CM alone                             (CPU)

    python -m gdelta.run prep     --work W                  # data, counter dumps, tokenizer (CPU, ~30 min)
    python -m gdelta.run train    --work W --arm B --minutes 110 [--gpu 0]   # resumes from W/ckpt_B.pt
    python -m gdelta.run evaluate --work W --arm B          # held-out bits per byte (+ online and shifted for C)
    python -m gdelta.run generate --work W --arm B --n 4    # 50 prompts x n continuations for the blind judge
    python -m gdelta.run summary  --work W                  # results.json + results.md with the kill rules

Every training run stops on a wall-clock budget, checkpoints every 30 minutes (model, optimiser, AMP scaler, step,
elapsed time) and resumes from the newest checkpoint it finds in W or under /kaggle/input.
"""
from __future__ import annotations

import argparse, json, math, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import model as M

HERE = Path(__file__).resolve().parent
SEP = b"<|endoftext|>"
TS = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
SODA = ["https://huggingface.co/datasets/allenai/soda/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
        "https://huggingface.co/datasets/allenai/soda/resolve/main/test.json"]
ENWIK8 = "http://mattmahoney.net/dc/enwik8.zip"
WIN, TOK_WIN, BATCH = 2048, 512, 32
SMOKE = os.environ.get("GDELTA_SMOKE") == "1"           # tiny sizes for a CPU check of the whole pipeline
if SMOKE:
    WIN, TOK_WIN, BATCH = 256, 64, 2
ARMS = {"A": "A_transformer", "B": "B_delta", "C": "C_grove_delta", "D": "D_grove_cm"}


def use_fla_if_asked():
    """GDELTA_FLA=1 (set by the notebook after its kernel check passes) routes the delta rule to fla's kernel."""
    if os.environ.get("GDELTA_FLA") == "1":
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        def fn(q, k, v, g, beta, scale=1.0, output_final_state=False):
            # 16-bit inputs, as in the kernel check (T4s have no bfloat16); the decay g stays 32-bit
            q, k, v, beta = (t.half().contiguous() for t in (q, k, v, beta))
            g = g.float().contiguous()
            try:                                   # current fla: [B, T, H, D] is the only layout; passing
                return chunk_gated_delta_rule(q, k, v, g, beta, scale=scale,   # head_first now raises
                                              output_final_state=output_final_state)
            except Exception:                      # older fla defaulted to head_first=True
                return chunk_gated_delta_rule(q, k, v, g, beta, scale=scale, output_final_state=output_final_state,
                                              head_first=False)
        M.FLA["fn"] = fn


def cmd_kernel_check(a):
    """Compare fla's chunked kernel with the plain recurrence on this GPU; print a verdict and both speeds."""
    dev = torch.device(f"cuda:{a.gpu}")
    B, T, H, D = 8, 400, 4, 64
    torch.manual_seed(0)
    q = F.normalize(torch.randn(B, T, H, D, device=dev), dim=-1) * D ** -0.5
    k = F.normalize(torch.randn(B, T, H, D, device=dev), dim=-1)
    v = torch.randn(B, T, H, D, device=dev)
    g = -torch.rand(B, T, H, device=dev) * 0.1
    beta = torch.rand(B, T, H, device=dev)
    ref, _ = M.gdr_recurrent(q, k, v, g, beta)
    t = time.time()
    for _ in range(3):
        M.gated_delta_rule(q, k, v, g, beta)
    torch.cuda.synchronize()
    plain = (time.time() - t) / 3
    out = {"plain_seconds": plain, "fla_ok": False}
    try:
        os.environ["GDELTA_FLA"] = "1"
        use_fla_if_asked()
        got = M.gated_delta_rule(q.half(), k.half(), v.half(), g, beta.half()).float()
        err = (got - ref).abs().max().item()
        t = time.time()
        for _ in range(3):
            M.gated_delta_rule(q.half(), k.half(), v.half(), g, beta.half())
        torch.cuda.synchronize()
        out.update(fla_max_err=err, fla_seconds=(time.time() - t) / 3, fla_ok=err < 2e-2)
    except Exception as e:
        out["fla_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        M.FLA["fn"] = None
    print(json.dumps(out))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Engine (native on Kaggle; WebAssembly under Node for local smoke tests)
# ---------------------------------------------------------------------------------------------------------------

class Engine:
    def __init__(self, work: Path):
        self.work = work
        self.wasm = os.environ.get("GDELTA_WASM")          # local: path to gcm_dump.wasm (paths under work -> /d)
        self.exe = work / "gcm_dump"

    def build(self, src: Path):
        if self.wasm:
            return
        if not self.exe.exists():
            r = subprocess.run(["g++", "-O2", "-ffp-contract=off", "-std=c++17", str(src), "-o", str(self.exe)],
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stderr[-3000:])

    def _p(self, p: Path) -> str:
        return f"/d/{Path(p).relative_to(self.work).as_posix()}" if self.wasm else str(p)

    def cmd(self, *args) -> list[str]:
        if self.wasm:
            runner = Path(__file__).resolve().parents[2] / "gcm" / "engine" / "prof" / "run_wasm.mjs"
            return ["node", "--no-warnings", str(runner), self.wasm, str(self.work), *args]
        return [str(self.exe), *args]

    def run(self, *args) -> dict:
        a = [self._p(x) if isinstance(x, Path) else x for x in args]
        r = subprocess.run(self.cmd(*a), capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"engine {args[0]} failed: {r.stderr[-2000:]}")
        return json.loads(r.stdout.strip().splitlines()[-1])

    def serve(self, model: Path) -> "Serve":
        if os.environ.get("GDELTA_FAKE_SERVE") == "1":           # local smoke test only (see FakeServe)
            return FakeServe(self.work)
        return Serve(self.cmd("serve", "--model", self._p(model)))


class FakeServe:
    """Stand-in for a Grove-CM stream in local smoke tests: an order-1 byte model from the training text. Node's WASI
    cannot read an interactive pipe, so the real serve protocol is tested with scripted stdin instead."""

    def __init__(self, work: Path):
        x = np.frombuffer((work / "train.txt").read_bytes()[:2_000_000], dtype=np.uint8)
        self.t = np.ones((256, 256))
        np.add.at(self.t, (x[:-1], x[1:]), 1)
        self.t /= self.t.sum(1, keepdims=True)
        self.last = self.mark_last = 10

    def dist(self):
        return self.t[self.last].copy()

    def feed(self, data: bytes):
        if data:
            self.last = data[-1]

    def mark(self):
        self.mark_last = self.last

    def reset(self):
        self.last = self.mark_last

    def close(self):
        pass


class Serve:
    """One frozen Grove-CM stream: full next-byte distributions, byte feeding, mark and reset."""

    def __init__(self, cmd):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def _ask(self, line: str) -> str:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline()

    def dist(self) -> np.ndarray:
        return np.array(self._ask("D").split(), dtype=np.float64)

    def feed(self, data: bytes):
        self.p.stdin.write("B " + data.hex() + "\n")
        self.p.stdin.flush()

    def mark(self):
        assert self._ask("M").strip() == "ok"

    def reset(self):
        assert self._ask("R").strip() == "ok"

    def close(self):
        try:
            self.p.stdin.write("q\n")
            self.p.stdin.flush()
        except Exception:
            pass
        self.p.wait(timeout=30)


def path_ps(dist: np.ndarray, byte: int) -> np.ndarray:
    """The 12-bit p(bit = 1) at each node on byte's path, from a full 256-way distribution (what dump would give)."""
    out, lo, hi = [], 0, 256
    for k in range(8):
        mid = (lo + hi) // 2
        tot, one = dist[lo:hi].sum(), dist[mid:hi].sum()
        out.append(min(4095, max(1, round(4096 * one / max(tot, 1e-300)))))
        if (byte >> (7 - k)) & 1:
            lo = mid
        else:
            hi = mid
    return np.array(out, dtype=np.uint16)


# ---------------------------------------------------------------------------------------------------------------
# prep: data, counter dumps, tokenizer
# ---------------------------------------------------------------------------------------------------------------

def _stream(url: str, out: Path, limit: int | None = None):
    with urllib.request.urlopen(url, timeout=120) as r, open(out, "wb") as f:
        n = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            n += len(chunk)
            if limit and n >= limit:
                break


def _cut(buf: bytes) -> bytes:
    i = buf.rfind(SEP)
    return buf[: i + len(SEP)] + b"\n" if i > 0 else buf


def shifted_text(work: Path, n: int = 1_000_000) -> tuple[bytes, str]:
    """1 MB of a different domain for the online-learning rule: SODA dialogues if reachable, else enwik8."""
    for url in SODA:
        try:
            raw = work / "soda.raw"
            _stream(url, raw, limit=60_000_000)
            if url.endswith(".parquet"):
                import pandas as pd
                df = pd.read_parquet(raw)
                lines = []
                for _, r in df.iterrows():
                    speakers, dialog = list(r["speakers"]), list(r["dialogue"])
                    lines.append("\n".join(f"{s}: {u}" for s, u in zip(speakers, dialog)))
                    if sum(map(len, lines)) > n * 1.1:
                        break
                text = ("\n" + SEP.decode() + "\n").join(lines).encode()
            else:
                text = raw.read_bytes()
            raw.unlink(missing_ok=True)
            if len(text) >= n // 2:
                return text[:n], "SODA (allenai/soda, CC BY 4.0)"
        except Exception as e:
            log("SODA not reachable:", type(e).__name__, str(e)[:120])
    import zipfile
    z = work / "enwik8.zip"
    _stream(ENWIK8, z)
    with zipfile.ZipFile(z) as zf:
        data = zf.read("enwik8")
    z.unlink()
    return data[50_000_000:50_000_000 + n], "enwik8 (Wikipedia XML), bytes 50M-51M"


def cmd_prep(a):
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    eng = Engine(work)
    eng.build(Path(a.engine_src))
    if not (work / "train.txt").exists():
        log("downloading TinyStories")
        if a.local_train:
            train = Path(a.local_train).read_bytes()[: a.train_bytes]
            valid = Path(a.local_valid).read_bytes()
        else:
            _stream(TS + "TinyStoriesV2-GPT4-train.txt", work / "train.raw", limit=a.train_bytes)
            train = (work / "train.raw").read_bytes()
            _stream(TS + "TinyStoriesV2-GPT4-valid.txt", work / "valid.raw")
            valid = (work / "valid.raw").read_bytes()
        train = _cut(train)
        cut = train.find(SEP, a.warm_bytes) + len(SEP) + 1
        (work / "warm.txt").write_bytes(train[:cut])
        (work / "train.txt").write_bytes(train[cut:])
        (work / "test.txt").write_bytes(_cut(valid[: a.test_bytes]))
        for f in ("train.raw", "valid.raw"):
            (work / f).unlink(missing_ok=True)
    if not (work / "shifted.txt").exists():
        if a.local_shifted:
            text, name = Path(a.local_shifted).read_bytes()[: a.shifted_bytes], f"local file {a.local_shifted}"
        else:
            text, name = shifted_text(work, a.shifted_bytes)
        (work / "shifted.txt").write_bytes(text)
        (work / "shifted_source.txt").write_text(name)
    info = {}
    if not (work / "final.cm").exists():
        log("Grove-CM: warm-up on", (work / "warm.txt").stat().st_size, "bytes")
        info["warm"] = eng.run("train", "--in", work / "warm.txt", "--model", work / "warm.cm", "--mem", str(a.mem))
        log("Grove-CM: dump over the training text (learning on)")
        info["train_dump"] = eng.run("dump", "--model", work / "warm.cm", "--in", work / "train.txt",
                                     "--out", work / "train.u16", "--save", work / "final.cm")
        (work / "warm.cm").unlink(missing_ok=True)
    if not (work / "test.u16").exists():
        info["test_frozen"] = eng.run("dump", "--model", work / "final.cm", "--in", work / "test.txt",
                                      "--out", work / "test.u16", "--frozen")
        info["test_score_check"] = eng.run("score", "--model", work / "final.cm", "--in", work / "test.txt",
                                           "--frozen")
        info["shifted_frozen"] = eng.run("dump", "--model", work / "final.cm", "--in", work / "shifted.txt",
                                         "--out", work / "shifted_frozen.u16", "--frozen")
        info["shifted_online"] = eng.run("dump", "--model", work / "final.cm", "--in", work / "shifted.txt",
                                         "--out", work / "shifted_online.u16")
        info["test_online"] = eng.run("dump", "--model", work / "final.cm", "--in", work / "test.txt",
                                      "--out", work / "test_online.u16")
        ok = abs(info["test_frozen"]["bits"] - info["test_score_check"]["bits"]) < 1.0
        info["dump_matches_score"] = ok
        if not ok:
            raise RuntimeError(f"dumped bits {info['test_frozen']['bits']} != score {info['test_score_check']['bits']}")
        (work / "prep_cm.json").write_text(json.dumps(info, indent=1))
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        log("tokenizers is not installed: arm A (BPE transformer) is skipped")
        return
    if not (work / "bpe.json").exists():
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        log("training the BPE tokenizer for arm A")
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=4096, special_tokens=[SEP.decode()],
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        sample = (work / "train.txt").read_bytes()[:20_000_000].decode("utf-8", "ignore")
        tok.train_from_iterator([sample[i:i + 100_000] for i in range(0, len(sample), 100_000)], tr)
        tok.save(str(work / "bpe.json"))
        for name in ("train", "test", "shifted"):
            text = (work / f"{name}.txt").read_bytes().decode("utf-8", "ignore")
            ids = []
            for i in range(0, len(text), 1_000_000):
                ids += tok.encode(text[i:i + 1_000_000]).ids
            np.array(ids, dtype=np.uint16).tofile(work / f"{name}.tok")
    log("prep done")


# ---------------------------------------------------------------------------------------------------------------
# data access
# ---------------------------------------------------------------------------------------------------------------

class Bytes:
    def __init__(self, work: Path, name: str, cm_name: str | None):
        self.x = np.memmap(work / f"{name}.txt", dtype=np.uint8, mode="r")
        self.cm = np.memmap(work / f"{cm_name}.u16", dtype=np.uint16, mode="r").reshape(-1, 8) if cm_name else None

    def batch(self, rng, B: int, T: int, device):
        offs = rng.integers(0, len(self.x) - T - 1, B)
        x = torch.from_numpy(np.stack([self.x[o:o + T + 1] for o in offs]).astype(np.int64)).to(device)
        cm = (torch.from_numpy(np.stack([self.cm[o:o + T + 1] for o in offs]).astype(np.int64)).to(device)
              if self.cm is not None else None)
        return x, cm

    def windows(self, T: int):
        for o in range(0, len(self.x) - 1, T):
            yield o, min(len(self.x), o + T + 1)


def make_model(arm: str):
    kw = dict(d=32, layers=2, heads=2) if SMOKE else {}
    if arm == "A":
        return M.Transformer(**kw)
    return M.GroveDelta(counters=(arm == "C"), **kw, **({"ngram_rows": 256} if SMOKE else {}))


# ---------------------------------------------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------------------------------------------

def find_ckpt(work: Path, arm: str) -> Path | None:
    cands = [p for p in [work / f"ckpt_{arm}.pt", work / f"ckpt_{arm}.prev.pt"] if p.exists()]
    if Path("/kaggle/input").exists():
        cands += list(Path("/kaggle/input").rglob(f"ckpt_{arm}.pt"))
    best, best_t = None, -1.0
    for p in cands:
        try:
            t = torch.load(p, map_location="cpu", weights_only=False)["elapsed"]
        except Exception:
            continue
        if t > best_t:
            best, best_t = p, t
    return best


def save_ckpt(work: Path, arm: str, state: dict):
    p = work / f"ckpt_{arm}.pt"
    if p.exists():
        shutil.copy(p, work / f"ckpt_{arm}.prev.pt")
    tmp = p.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, p)


def cmd_train(a):
    work, arm = Path(a.work), a.arm
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    net = make_model(arm).to(dev)
    decay = [p for n, p in net.named_parameters() if p.dim() >= 2 and "tables" not in n and "emb" not in n]
    other = [p for n, p in net.named_parameters() if not (p.dim() >= 2 and "tables" not in n and "emb" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, elapsed, hist = 0, 0.0, []
    ck = find_ckpt(work, arm)
    if ck:
        st = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step, elapsed, hist = st["step"], st["elapsed"], st["hist"]
        log(f"resumed {arm} from {ck} at step {step}, {elapsed / 60:.1f} min")
    budget = a.minutes * 60
    if arm == "A":
        toks = np.memmap(work / "train.tok", dtype=np.uint16, mode="r")
        bpt = (work / "train.txt").stat().st_size / len(toks)                 # bytes per token, for logging
    else:
        data = Bytes(work, "train", "train" if arm == "C" else None)
    log(f"arm {arm}: {net.dense_params():,} dense params, budget {a.minutes} min, device {dev}")
    t0, last_ck, seen, session_start = time.time() - elapsed, time.time(), 0, time.time()
    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        lr = a.lr * min(1.0, (step + 1) / 300) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
        for g in opt.param_groups:
            g["lr"] = lr
        rng = np.random.default_rng(a.seed * 1_000_003 + step)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            if arm == "A":
                offs = rng.integers(0, len(toks) - TOK_WIN - 1, BATCH)
                t = torch.from_numpy(np.stack([toks[o:o + TOK_WIN + 1] for o in offs]).astype(np.int64)).to(dev)
                loss, stats = net.loss(t)
                stats["bpb"] = stats["nats_per_token"] / bpt / M.LN2
                seen += BATCH * TOK_WIN * bpt
            else:
                x, cm = data.batch(rng, BATCH, WIN, dev)
                loss, stats = net.loss(x, cm)
                seen += BATCH * WIN
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % 50 == 0:
            el = time.time() - t0
            rate = seen / max(1e-9, time.time() - session_start)
            hist.append({"step": step, "minutes": round(el / 60, 2), "lr": lr, "bytes_per_s": round(rate),
                         **{k: round(v, 4) for k, v in stats.items()}})
            log(f"{arm} step {step} {el / 60:.1f} min bpb {stats['bpb']:.4f} {rate / 1e3:.0f} KB/s")
        if time.time() - last_ck > 30 * 60:
            save_ckpt(work, arm, {"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                                  "step": step, "elapsed": time.time() - t0, "hist": hist})
            last_ck = time.time()
    save_ckpt(work, arm, {"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                          "step": step, "elapsed": time.time() - t0, "hist": hist, "done": True})
    log(f"arm {arm} finished: {step} steps, {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------------------------------------------

def load_trained(work: Path, arm: str, dev):
    net = make_model(arm).to(dev)
    st = torch.load(work / f"ckpt_{arm}.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(st["model"])
    return net.eval(), st


@torch.no_grad()
def bytes_bpb(net, work: Path, name: str, cm_name: str | None, dev, online_mixer: bool = False, lr: float = 0.1):
    """Bits per byte over every byte but the first, in consecutive windows of WIN (state starts cold per window).
    With online_mixer, arm C's mixer weights take one SGD step after each batch of windows, in text order."""
    d = Bytes(work, name, cm_name)
    wins = list(d.windows(WIN))
    tot_bits, tot_n, nn_bits_tot = 0.0, 0, 0.0
    mix = net.mix.detach().clone() if online_mixer else None
    for i in range(0, len(wins), BATCH):
        chunk = wins[i:i + BATCH]
        L = max(e - s for s, e in chunk)
        xs = np.zeros((len(chunk), L), dtype=np.int64)
        cms = np.full((len(chunk), L, 8), 2048, dtype=np.int64)
        mask = np.zeros((len(chunk), L - 1), dtype=bool)
        for j, (s, e) in enumerate(chunk):
            xs[j, : e - s] = d.x[s:e]
            if d.cm is not None:
                cms[j, : e - s] = d.cm[s:e]
            mask[j, : e - s - 1] = True
        x = torch.from_numpy(xs).to(dev)
        m = torch.from_numpy(mask).to(dev).reshape(-1)
        cm = torch.from_numpy(cms).to(dev) if d.cm is not None else None
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            feats = M.counter_features(x, cm) if net.counters else None
            logits = net(x[:, :-1], feats).reshape(-1, 256).float()
        y = x[:, 1:].reshape(-1)
        ce = F.cross_entropy(logits, y, reduction="none")[m] / M.LN2
        nn_bits_tot += ce.sum().item()
        if net.counters:
            cmn = cm[:, 1:].reshape(-1, 8)
            bits = M.byte_bits(y).float()
            z, _ = net.bit_terms(logits, y, cmn, mix)
            per = F.binary_cross_entropy_with_logits(z, bits, reduction="none").sum(-1)[m] / M.LN2
            if online_mixer:                                   # learn after scoring, as the engine's mixers do
                with torch.enable_grad():
                    w = mix.clone().requires_grad_()
                    zz, _ = net.bit_terms(logits[m], y[m], cmn[m], w)
                    F.binary_cross_entropy_with_logits(zz, bits[m]).backward()
                    mix = (w - lr * w.grad).detach()
            tot_bits += per.sum().item()
        else:
            tot_bits += ce.sum().item()
        tot_n += int(m.sum().item())
    out = {"bpb": tot_bits / tot_n, "bytes": tot_n}
    if net.counters:
        out["nn_only_bpb"] = nn_bits_tot / tot_n
    return out


@torch.no_grad()
def tokens_bpb(net, work: Path, name: str, dev):
    toks = np.memmap(work / f"{name}.tok", dtype=np.uint16, mode="r")
    n_bytes = (work / f"{name}.txt").stat().st_size
    tot = 0.0
    starts = list(range(0, len(toks) - 1, TOK_WIN))
    for i in range(0, len(starts), BATCH):
        rows = [np.asarray(toks[s:s + TOK_WIN + 1], dtype=np.int64) for s in starts[i:i + BATCH]]
        L = max(len(r) for r in rows)
        t = np.zeros((len(rows), L), dtype=np.int64)
        mask = np.zeros((len(rows), L - 1), dtype=bool)
        for j, r in enumerate(rows):
            t[j, : len(r)] = r
            mask[j, : len(r) - 1] = True
        tt = torch.from_numpy(t).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = net(tt[:, :-1]).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tt[:, 1:].reshape(-1), reduction="none")
        tot += ce[torch.from_numpy(mask).to(dev).reshape(-1)].sum().item()
    return {"bpb": tot / M.LN2 / n_bytes, "bytes": n_bytes, "tokens": int(len(toks))}


def cm_bpb(work: Path, name: str) -> dict:
    p = np.fromfile(work / f"{name}.u16", dtype=np.uint16).astype(np.float64).reshape(-1, 8)
    txt = name.split("_")[0]                                   # test, test_online, shifted_frozen, shifted_online
    data = np.frombuffer((work / f"{txt}.txt").read_bytes(), dtype=np.uint8)
    bits = np.unpackbits(data).reshape(-1, 8).astype(np.float64)
    q = np.where(bits == 1, p, 4096 - p) / 4096
    per = -np.log2(q).sum(-1)
    return {"bpb": float(per[1:].mean()), "bpb_all_bytes": float(per.mean()), "bytes": int(len(per) - 1)}


def cmd_evaluate(a):
    work, arm = Path(a.work), a.arm
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    res = {}
    if arm == "D":
        res["test"] = cm_bpb(work, "test")
        res["test_online"] = cm_bpb(work, "test_online")
        res["shifted_frozen"] = cm_bpb(work, "shifted_frozen")
        res["shifted_online"] = cm_bpb(work, "shifted_online")
    else:
        net, st = load_trained(work, arm, dev)
        res["train"] = {"steps": st["step"], "minutes": st["elapsed"] / 60, "dense_params": net.dense_params(),
                        "hist": st["hist"]}
        if arm == "A":
            res["test"] = tokens_bpb(net, work, "test", dev)
            res["shifted_frozen"] = tokens_bpb(net, work, "shifted", dev)
        else:
            cmf = "test" if arm == "C" else None
            res["test"] = bytes_bpb(net, work, "test", cmf, dev)
            res["shifted_frozen"] = bytes_bpb(net, work, "shifted", "shifted_frozen" if arm == "C" else None, dev)
            if arm == "C":
                res["test_online_mixer"] = bytes_bpb(net, work, "test", "test", dev, online_mixer=True)
                res["shifted_online"] = bytes_bpb(net, work, "shifted", "shifted_online", dev, online_mixer=True)
    (work / f"eval_{arm}.json").write_text(json.dumps(res, indent=1))
    log(arm, {k: v.get("bpb") for k, v in res.items() if isinstance(v, dict) and "bpb" in v})


# ---------------------------------------------------------------------------------------------------------------
# generate (for the blind judge, run locally afterwards)
# ---------------------------------------------------------------------------------------------------------------

def sample(probs: np.ndarray, rng, temperature: float, top_p: float) -> int:
    q = np.maximum(probs, 1e-300) ** (1.0 / temperature)
    q /= q.sum()
    order = np.argsort(-q, kind="stable")
    keep = order[: int(np.searchsorted(np.cumsum(q[order]), top_p) + 1)]
    pk = q[keep] / q[keep].sum()
    return int(keep[rng.choice(len(keep), p=pk)])


def cmd_generate(a):
    work, arm = Path(a.work), a.arm
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    prompts = [json.loads(l) for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = prompts[: a.n_prompts]
    recs, n = [], a.n
    eng = Engine(work)
    net = None if arm == "D" else load_trained(work, arm, dev)[0]
    streams = [eng.serve(work / "final.cm") for _ in range(n)] if arm in ("C", "D") else []
    for s in streams:
        s.mark()
    tok = None
    if arm == "A":
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(work / "bpe.json"))
    for pi, pr in enumerate(prompts):
        ctx = SEP + b"\n" + pr["prompt"].encode()
        rngs = [np.random.default_rng(a.seed * 100_000 + pr["id"] * 10 + j) for j in range(n)]
        t0 = time.time()
        if arm == "A":
            outs = []
            for j in range(n):
                ids = tok.encode(ctx.decode()).ids
                start = len(ids)
                while True:
                    with torch.no_grad():
                        lg = net(torch.tensor([ids[-TOK_WIN:]], device=dev))[0, -1].float()
                    p = torch.softmax(lg, -1).cpu().numpy().astype(np.float64)
                    ids.append(sample(p, rngs[j], a.temperature, a.top_p))
                    text = tok.decode(ids[start:], skip_special_tokens=False).encode()
                    if SEP in text or len(text) >= a.bytes:
                        break
                outs.append(text)
        else:
            gen = [bytearray() for _ in range(n)]
            hist = [list(ctx) for _ in range(n)]
            cmp = [[] for _ in range(n)]                     # Grove-CM path p's per byte (arm C features)
            if streams:
                for j, s in enumerate(streams):
                    s.reset()
                    for b in ctx:
                        dist = s.dist()
                        cmp[j].append(path_ps(dist, b))
                        s.feed(bytes([b]))
            done = [False] * n
            for _ in range(a.bytes):
                live = [j for j in range(n) if not done[j]]
                if not live:
                    break
                cm_d = {j: streams[j].dist() for j in live} if streams else {}
                if net is not None:
                    L = min(WIN, len(hist[live[0]]))              # live streams always have equal lengths
                    xs = np.zeros((len(live), L + 1), dtype=np.int64)
                    cms = np.full((len(live), L + 1, 8), 2048, dtype=np.int64)
                    for r, j in enumerate(live):
                        xs[r, :L] = hist[j][-L:]
                        if arm == "C":
                            cms[r, :L] = np.array(cmp[j][-L:])
                            cms[r, L] = path_ps(cm_d[j], 0)          # only its first bit (p of bit 7) is used
                    x = torch.from_numpy(xs).to(dev)
                    with torch.no_grad():
                        feats = M.counter_features(x, torch.from_numpy(cms).to(dev)) if arm == "C" else None
                        lg = net(x[:, :-1], feats)[:, -1].float()
                        if arm == "C":
                            cmd = torch.from_numpy(np.stack([cm_d[j] for j in live])).to(dev)
                            probs = net.mixed_byte_dist(lg, cmd).double().cpu().numpy()
                        else:
                            probs = torch.softmax(lg, -1).double().cpu().numpy()
                else:
                    probs = np.stack([cm_d[j] for j in live])
                for r, j in enumerate(live):
                    b = sample(probs[r] / probs[r].sum(), rngs[j], a.temperature, a.top_p)
                    gen[j].append(b)
                    hist[j].append(b)
                    if streams:
                        cmp[j].append(path_ps(cm_d[j], b))
                        streams[j].feed(bytes([b]))
                    if SEP in bytes(gen[j][-len(SEP):]):
                        done[j] = True
            outs = [bytes(g) for g in gen]
        dt = (time.time() - t0) / n
        for j, o in enumerate(outs):
            text = o.split(SEP)[0].decode("utf-8", "ignore")[: a.bytes]
            recs.append({"id": pr["id"], "sample": j, "model": ARMS[arm], "prompt": pr["prompt"], "completion": text,
                         "gen_seconds": dt})
        if pi % 10 == 0:
            log(f"{arm}: prompt {pi + 1}/{len(prompts)}")
    for s in streams:
        s.close()
    (work / f"completions_{arm}.json").write_text(json.dumps(recs, indent=1, ensure_ascii=False))
    log(f"{arm}: wrote {len(recs)} completions")


# ---------------------------------------------------------------------------------------------------------------
# summary and the kill rules that need no judge
# ---------------------------------------------------------------------------------------------------------------

def cmd_summary(a):
    work = Path(a.work)
    ev = {k: json.loads((work / f"eval_{k}.json").read_text()) for k in "ABCD" if (work / f"eval_{k}.json").exists()}
    bpb = {k: ev[k]["test"]["bpb"] for k in ev}
    out = {"bpb_test_frozen": bpb, "eval": ev}
    if (work / "prep_cm.json").exists():
        out["prep_cm"] = json.loads((work / "prep_cm.json").read_text())
    if (work / "shifted_source.txt").exists():
        out["shifted_source"] = (work / "shifted_source.txt").read_text()
    rules = {}
    if all(k in bpb for k in "BCD"):
        best = min(bpb["B"], bpb["D"])
        rules["K1_coupling"] = {"C": bpb["C"], "better_of_B_D": best, "gain_pct": 100 * (best - bpb["C"]) / best,
                                "fires": bpb["C"] > best * 0.97}
    if all(k in bpb for k in "AC"):
        rules["K2_bpb_part"] = {"C": bpb["C"], "A": bpb["A"], "C_worse_pct": 100 * (bpb["C"] - bpb["A"]) / bpb["A"],
                                "bpb_part_true": bpb["C"] > bpb["A"] * 1.03,
                                "note": "K2 fires only if this is true AND C is >0.5 worse on judged consistency"}
    if "C" in ev and "shifted_online" in ev["C"]:
        f, o = ev["C"]["shifted_frozen"]["bpb"], ev["C"]["shifted_online"]["bpb"]
        rules["K4_online"] = {"C_frozen": f, "C_online": o, "gain_pct": 100 * (f - o) / f, "fires": o > f * 0.97}
    out["rules"] = rules
    (work / "results.json").write_text(json.dumps(out, indent=1))
    lines = ["# Grove-Delta falsification run: bits-per-byte results", "",
             "| Arm | Held-out bpb (frozen) | Shifted set, frozen | Shifted set, online |", "|---|---|---|---|"]
    for k in "ABCD":
        if k in ev:
            e = ev[k]
            lines.append(f"| {ARMS[k]} | {e['test']['bpb']:.4f} | {e.get('shifted_frozen', {}).get('bpb', float('nan')):.4f}"
                         f" | {e.get('shifted_online', {}).get('bpb', float('nan')):.4f} |")
    lines += ["", "Rules (judge-based parts of K2 and K3 are scored locally):", "```", json.dumps(rules, indent=1), "```"]
    (work / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    use_fla_if_asked()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prep", "train", "evaluate", "generate", "summary", "kernel-check"):
        p = sub.add_parser(name)
        p.add_argument("--work", required=True)
        p.add_argument("--arm", default="B", choices=list("ABCD"))
        p.add_argument("--gpu", type=int, default=0)
        p.add_argument("--seed", type=int, default=0)
    s = sub.choices["prep"]
    s.add_argument("--engine-src", default=str(Path(__file__).resolve().parents[1] / "engine" / "gcm_dump.cpp"))
    s.add_argument("--train-bytes", type=int, default=100_000_000)
    s.add_argument("--warm-bytes", type=int, default=10_000_000)
    s.add_argument("--test-bytes", type=int, default=4_000_000)
    s.add_argument("--shifted-bytes", type=int, default=1_000_000)
    s.add_argument("--mem", type=int, default=1024)
    s.add_argument("--local-train"), s.add_argument("--local-valid"), s.add_argument("--local-shifted")
    t = sub.choices["train"]
    t.add_argument("--minutes", type=float, default=110)
    t.add_argument("--lr", type=float, default=2e-3)
    g = sub.choices["generate"]
    g.add_argument("--prompts", required=True)
    g.add_argument("--n", type=int, default=4)
    g.add_argument("--n-prompts", type=int, default=50)
    g.add_argument("--bytes", type=int, default=400)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-p", type=float, default=0.95)
    a = ap.parse_args(argv)
    {"prep": cmd_prep, "train": cmd_train, "evaluate": cmd_evaluate, "generate": cmd_generate,
     "summary": cmd_summary, "kernel-check": cmd_kernel_check}[a.cmd](a)


if __name__ == "__main__":
    main()
