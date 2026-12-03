"""
build_kaggle.py - writes the free Kaggle versions of the GPT-2 vs Grove-Delta comparison (two T4 GPUs), with the code
in gdelta/gdelta and gdelta/gpt2 embedded, so the only setup on Kaggle is: Accelerator = GPU T4 x2, Internet = On,
then Save Version (Save & Run All).

    kaggle_gpt2.ipynb         the 124M rung: GPT-2 small (A) vs Grove-Delta B, plus OpenAI's weights (R)
    kaggle_gpt2_ladder.ipynb  the smaller rungs (16M and 30M, both arms) on the same text, for a scaling curve
    kaggle_gpt2_recall.ipynb  arm K (B + recall layer) against A and B at 16M on 0.1B tokens, plus the breakdown

Each also comes as *_onecell.py, the same code as one cell.

    python gdelta/gpt2/build_kaggle.py
"""
import base64, json
from pathlib import Path

GD = Path(__file__).resolve().parents[1]
EMBED = ["gdelta/__init__.py", "gdelta/model.py", "gdelta/run.py",
         "gpt2/__init__.py", "gpt2/models.py", "gpt2/pipeline.py", "gpt2/costs.py", "gpt2/memory.py",
         "gpt2/spacebyte.py", "gdelta/fast.py", "gpt2/recall.py", "gpt2/slots.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


INTRO_MAIN = """
# GPT-2 small vs Grove-Delta, same data (free Kaggle version)

Rung 2 of the comparison ladder (`gdelta/gpt2/README.md`). Both arms train on exactly the same 0.5B GPT-2 tokens of
OpenWebText, in the same order, and are scored on the same held-out text in bits per byte.

| Arm | Model |
|---|---|
| A | GPT-2 small, nanoGPT's recipe (124.4M parameters) |
| B | Grove-Delta without counters (120.5M dense parameters) |
| R | OpenAI's GPT-2 small weights, scored by the same code (reference, not trained) |

A and B train at the same time, one per T4.
"""

INTRO_LADDER = """
# GPT-2 vs SpaceByte vs Grove-Delta: the size ladder (free Kaggle version)

The smaller rungs for a scaling curve beside the 124M run (`kaggle_gpt2.ipynb`), at **16M and 30M** dense parameters,
all trained on exactly the same 0.5B tokens of OpenWebText as the 124M run, with the same recipe and evaluation.

| Size | A GPT-2 shape | S SpaceByte | B Grove-Delta | M (B + anchor map) | G (B + 3D grid) |
|---|---|---|---|---|---|
| 16m | d 256, 4 layers: 16.29M | d 256, 16+16 layers: 15.81M | d 256, 17 layers: 15.53M | B + 4,096 anchors | B + 4 x 24^3 cells |
| 30m | d 384, 6 layers: 30.33M | d 384, 13+13 layers: 28.87M | d 384, 15 layers: 30.29M | B + 4,096 anchors | B + 4 x 24^3 cells |

**S** is SpaceByte (NeurIPS 2024, `gdelta/gpt2/spacebyte.py`), the closest published design: it also cuts patches at
word boundaries but keeps attention (sliding-window local blocks, global blocks over patch starts). Grove-Delta uses no
attention at all. **M and G** are B plus a vector memory that B fills as it reads (`gdelta/gpt2/memory.py`): M files
patches at the nearest of 4,096 movable points, G in four 24x24x24 grids. Both sit behind a translation layer and a
confidence gate and start as exactly B. Their memory evolves as a tree: every 50 steps the lead memory, the last
accepted version, their blend and two evolving branches (copies learning the same text with mutated settings) are
scored on text not yet trained on; the best becomes the lead and spawns new branches, every accepted version is
saved, and any can be restored by hand (`memory-revert`). Headline scores use the memory frozen after training.

Every arm's evaluation also reports calibration (ECE before and after temperature scaling) and FLOPs per byte, so
the results can be read at equal data and at equal compute. Before training, cell 3b profiles where Grove-Delta's
GPU time goes (byte-level parts vs the delta-rule core). The ten jobs (A, S, B, M, G at two sizes) share the two T4s,
longest first. Expect roughly 10-16 hours: two sessions.
"""

INTRO_COLAB = """
# SpaceByte at 16M and 30M on Colab (free T4), beside the Kaggle ladder

Part of the GPT-2 vs SpaceByte vs Grove-Delta size ladder (`gdelta/gpt2/README.md`). This notebook trains only
**SpaceByte (S)** at 16M and 30M; the Kaggle notebook trains the other arms. Same GPU type (T4), same float16, the
same 0.5B tokens of OpenWebText read the same seeded way, the same recipe and evaluation, so the comparison stays fair.

**Before running:** Runtime -> Change runtime type -> **T4 GPU**. Then **Runtime -> Run all** and allow Google Drive
access when asked: checkpoints and results are saved to `MyDrive/grove_delta_gpt2` every 10 minutes.

**Keep this tab open.** Colab disconnects idle or closed sessions and limits free GPU time per day. If it disconnects,
reconnect and Run all again: it prepares the data again (about 15 minutes) and continues from the Drive checkpoints.
Results end in `MyDrive/grove_delta_gpt2/gpt2_results.zip`.
"""

INTRO_RECALL = """
# Grove-Delta + recall (K) and + recall + slot memory (P) vs GPT-2 and Grove-Delta, 16M, 0.1B tokens (free Kaggle, about 4-5 hours)

At 30M on 0.5B tokens Grove-Delta B ended 0.2 bits per byte behind GPT-2, a gap that stopped shrinking after the first
quarter of training. B's delta-rule core keeps a fixed-size state; a transformer can copy anything from its context.
**K** is B plus a recall layer (`gdelta/gpt2/recall.py`): an exact in-context match model (the most recent earlier
occurrence of the last 4, 6, 8, 12, 16 and 32 bytes, and the byte that followed it), read by learned gates at the byte
decoder and as a learned bonus on the proposed byte's logit. No attention: no query-key products, no softmax over the
past. Untrained, K computes exactly B; it has 3,078 more parameters than B at 16M and stays below GPT-2's count.
**P** is K plus a hashed slot memory in the middle of the patch core (`gdelta/gpt2/slots.py`): each patch writes its key
and value to one of 4,096 slots chosen by a fixed random hash, and each patch reads the 16 slots nearest its query
through a softmax over at most 16 entries (pseudo attention at a cost that does not grow with the context). Untrained,
P computes exactly K.

| Arm | Model | Dense parameters |
|---|---|---|
| A | GPT-2 shape, d 256, 4 layers | 16.29M |
| B | Grove-Delta, d 256, 17 layers | 15.53M |
| K | B + recall layer | 15.53M (+3,078) |
| P | K + slot memory | 15.66M (+134,409) |

Grove-Delta's speed options are checked on the GPU, and torch.compile is used for B, K and P only if it measures at
least 5% faster (it changes no maths). A short, cheap test before any full run: all four train on the same 0.1B tokens in the same order, one recipe, float16
on T4s, and are scored on the same held-out text. Cell 4b then splits every arm's bits by token class (copyable from
the context, seen earlier, new) to show where B loses to GPT-2 and where K gains.
""" 

HOWTO = """
**Settings:** Accelerator = **GPU T4 x2**, Internet = **On**. Then **Save Version → Save & Run All (Commit)**, which
runs in the background for up to 12 hours and keeps `/kaggle/working` as the version's output.

**Sessions.** Training pauses at `TRAIN_STOP_HOURS` with a checkpoint, so a session always ends cleanly. To
continue: open the notebook, **Add Input → Your Work → this notebook's latest version** (its output), then Save
Version again. The notebook copies the previous output into `/kaggle/working/w` and resumes. Finished steps are
skipped.

**At the end:** download `/kaggle/working/gpt2_results.zip` (results.md, results.json, logs).
"""


SETUP = """
import base64, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path
T_START = time.time()
SIZES = __SIZES__           # model sizes trained in this notebook
ARMS = __ARMS__             # A GPT-2, S SpaceByte, B Grove-Delta, M/G + memories, K + recall, P + recall + slots
TOKENS = 0.5e9              # GPT-2 tokens per arm and size (the same text for all)
TRAIN_STOP_HOURS = 10.75    # training pauses here (checkpoint saved), leaving time to evaluate and save the output
EVAL_RESERVE_HOURS = 0.6    # an evaluation starts only if at least this much of the 12-hour session is left
ALLOW_SLOW_KERNEL = False   # without fla's fast kernel B would take several sessions: stop instead
FAST = 'hgrn,pool,bucket'   # Grove-Delta speed options that compute the same model (checked on the GPU below; '' = off)
PLATFORM = __PLATFORM__     # 'kaggle' (two T4s, output kept as the version's output) or 'colab' (one T4, Google Drive)
if PLATFORM == 'colab':
    from google.colab import drive
    drive.mount('/content/drive')                    # checkpoints and results are kept here between sessions
    BASE, KEEP = Path('/content'), Path('/content/drive/MyDrive/grove_delta_gpt2')
    KEEP.mkdir(parents=True, exist_ok=True)
else:
    BASE, KEEP = Path('/kaggle/working'), None
SRC, W = BASE / 'src', BASE / 'w'
FILES = __FILES__
for name, b64 in FILES.items():
    p = SRC / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode(b64))
ENV = dict(os.environ, PYTHONPATH=str(SRC), GPT2_TMP='/tmp/gpt2', HF_HOME='/tmp/hf',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', GPT2_DTYPE='fp16', GPT2_FAST=FAST)
# a previous session's output, attached as an input: continue from it
if not (W / 'meta.json').exists():
    prev = sorted(p.parent for p in Path('/kaggle/input').rglob('meta.json') if p.parent.name == 'w')
    if prev:
        print('continuing from', prev[0])
        shutil.copytree(prev[0], W, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.prev.pt', 'tmp'))
W.mkdir(parents=True, exist_ok=True)
KEEP_FILES = lambda p: p.is_file() and (p.suffix in ('.json', '.log', '.md', '.zip') or
                                       (p.name.startswith('ckpt_') and p.suffix == '.pt' and '.prev' not in p.name))
def sync_to_drive():
    if KEEP is None: return
    for p in W.iterdir():
        if KEEP_FILES(p): shutil.copy2(p, KEEP / p.name)
        elif p.is_dir() and p.name.startswith('memjournal_'): shutil.copytree(p, KEEP / p.name, dirs_exist_ok=True)
if KEEP is not None:                       # Colab: bring back checkpoints, journals and results from Drive
    for p in KEEP.iterdir():
        if p.is_file() and p.name != 'meta.json': shutil.copy2(p, W / p.name)
        elif p.is_dir(): shutil.copytree(p, W / p.name, dirs_exist_ok=True)
    if any(KEEP.glob('ckpt_*.pt')): print('continuing from', KEEP)
    def _sync_loop():
        while True:
            time.sleep(600)
            try: sync_to_drive()
            except Exception as e: print('drive sync failed:', e)
    threading.Thread(target=_sync_loop, daemon=True).start()
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'tiktoken'])

def tag(size):
    return '' if size == '124m' else '_' + size

def hours_left():
    return 12 - (time.time() - T_START) / 3600

def pipe(*args, gpu=None, log=None, **env):
    e = dict(ENV, **{k: str(v) for k, v in env.items()})
    if gpu is not None: e['CUDA_VISIBLE_DEVICES'] = str(gpu)
    cmd = [sys.executable, '-m', 'gpt2.pipeline', *map(str, args), '--work', str(W)]
    if log:
        with open(W / log, 'a') as f:
            return subprocess.run(cmd, env=e, stdout=f, stderr=subprocess.STDOUT, cwd=SRC).returncode
    r = subprocess.run(cmd, env=e, capture_output=True, text=True, cwd=SRC)
    print(r.stdout[-3000:], r.stderr[-3000:])
    return r.returncode

def tail(log, n=1):
    p = W / log
    lines = p.read_text(errors='ignore').splitlines() if p.exists() else []
    return '\\n'.join(lines[-n:]) if lines else '(no output yet)'

def done(name):
    import torch
    p = W / f'ckpt_{name}.pt'
    return p.exists() and torch.load(p, map_location='cpu', weights_only=False).get('done', False)

try:
    gpus = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout
except FileNotFoundError:                   # no GPU attached: nvidia-smi does not exist
    gpus = ''
print(gpus or 'no GPU attached')
NGPU = gpus.count('\\n')
NEED = 2 if PLATFORM == 'kaggle' else 1
assert NGPU >= NEED, ('needs two GPUs: Session options -> Accelerator = GPU T4 x2, then Save Version again'
                      if PLATFORM == 'kaggle' else 'needs a GPU: Runtime -> Change runtime type -> T4 GPU, then Run all')
"""

PREP = """
if not (W / 'wikitext_chunks.npy').exists():
    t = time.time()
    rc = pipe('prep-data', '--tokens', TOKENS, '--owt-parquet', 4000, '--warm-bytes', 0, log='prep-data.log',
              GPT2_PROCS=os.cpu_count())
    print(tail('prep-data.log', 6))
    if rc: raise RuntimeError('prep-data failed: ' + tail('prep-data.log', 40))
    print(f'data ready in {(time.time() - t) / 60:.0f} min')
meta = json.loads((W / 'meta.json').read_text())
print({k: meta[k] for k in ('steps', 'train', 'val')})
if meta['tokenizer'].startswith('tiktoken'):     # (the local test's byte stand-in has 1 byte per token)
    assert meta['val']['bytes_per_token'] > 3, 'validation text looks wrong (expected about 4.4 bytes per token)'
"""

KERNEL = """
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'flash-linear-attention'], timeout=900)
rc = pipe('kernel-check', gpu=0)
kc = json.loads((W / 'kernel_check.json').read_text()) if rc == 0 else {}
USE_FLA = bool(kc.get('use_fla'))
ENV['GDELTA_FLA'] = '1' if USE_FLA else '0'
print('delta rule:', 'flash-linear-attention chunk kernel' if USE_FLA else 'plain PyTorch recurrence', kc)
if not USE_FLA and not ALLOW_SLOW_KERNEL:
    raise RuntimeError('the fast kernel failed its check; stopping instead of training B on the slow recurrence')
if FAST and any(a in ARMS for a in 'BMGKP'):  # the fast paths must give the same model on this GPU, else run without
    r = pipe('fastcheck', '--arm', next((a for a in 'PKB' if a in ARMS), 'B'), '--out', 'fastcheck.json', gpu=0, log='fastcheck.log', GPT2_SIZE=SIZES[0])
    fc = json.loads((W / 'fastcheck.json').read_text()) if r == 0 and (W / 'fastcheck.json').exists() else {}
    if fc.get('ok'):
        print(f"speed options {FAST}: same model (bits {fc['bits_base']:.5f} vs {fc['bits_fast']:.5f})")
    else:
        ENV['GPT2_FAST'] = ''
        print('speed options failed their check, training with the original code:', fc or tail('fastcheck.log', 8))
"""

TUNE = """
# For each size: the largest micro-batch (A) and byte budget per pass (B) that fit a 16 GB T4 with headroom, from
# short full-size timing runs on synthetic data, A on GPU 0 and B on GPU 1 at the same time. Also each job's hours.
A_CANDIDATES = [12, 8, 6, 4, 2]                         # nanoGPT uses 12; all divide the 480 chunks of a step
B_CANDIDATES = [131072, 98304, 65536, 49152, 32768, 16384]   # bytes per pass (windows are at most 16,384 bytes)
def tune_arm(arm, size, gpu, cands, key):
    log = f'bench_{arm}{tag(size)}.log'
    for c in cands:
        out = f'bench_{arm}{tag(size)}_{c}.json'
        rc = pipe('bench', '--arms', arm, '--steps', 3, '--micro-steps', 2, '--tokens', TOKENS, '--out', out,
                  gpu=gpu, log=log, GPT2_SIZE=size, **{key: c})
        if rc == 0:
            b = json.loads((W / out).read_text())[arm]
            if b['peak_mem_gb'] < 0.85 * b['total_mem_gb']:
                return c, b
            print(arm, size, c, f"fits but leaves little headroom ({b['peak_mem_gb']:.1f} GB)")
        else:
            print(arm, size, c, 'failed (probably out of memory):', tail(log))
    raise RuntimeError(f'no setting fits for arm {arm} at {size}: ' + tail(log, 30))
tune = {}
for size in SIZES:
    f = W / f'tune{tag(size)}.json'
    t = json.loads(f.read_text()) if f.exists() else {}
    res = {}
    lanes = {0: [a for a in 'AS' if a in ARMS and a not in t],
             1: [a for a in 'B' if a not in t and any(x in ARMS for x in 'BMGKP')]}
    if NGPU < 2:
        lanes = {0: lanes[0] + lanes[1]}
    def lane(gpu, arms):
        for a in arms:
            res[a] = tune_arm(a, size, gpu, A_CANDIDATES if a == 'A' else B_CANDIDATES,
                              'GPT2_A_MICRO' if a == 'A' else 'GPT2_BYTE_BUDGET')
    th = [threading.Thread(target=lane, args=(g, arms)) for g, arms in lanes.items() if arms]
    [x.start() for x in th]; [x.join() for x in th]
    if any(a not in res for arms in lanes.values() for a in arms):
        raise RuntimeError(f'tuning failed at {size}; see the bench_*.log files')
    for a, (c, b) in res.items():
        t[a] = b
        t['A_micro' if a == 'A' else f'{a}_budget'] = c
        if a == 'A':
            t['A_compile'] = int(b.get('compile', True))
    if 'B' in t and 'B_fast' not in t:      # torch.compile for the Grove-Delta arms: kept only if >= 5% faster
        out, lg = f'bench_Bc{tag(size)}.json', f'bench_Bc{tag(size)}.log'
        flags = ','.join(x for x in [ENV['GPT2_FAST'], 'compile'] if x)
        rc = pipe('bench', '--arms', 'B', '--steps', 6, '--micro-steps', 2, '--tokens', TOKENS, '--out', out, gpu=0,
                  log=lg, GPT2_SIZE=size, GPT2_BYTE_BUDGET=t['B_budget'], GPT2_FAST=flags)
        bc = json.loads((W / out).read_text())['B'] if rc == 0 else None
        if bc and bc['sec_per_step'] < 0.95 * t['B']['sec_per_step'] and bc['peak_mem_gb'] < 0.85 * bc['total_mem_gb']:
            print(f"{size}  B: torch.compile {t['B']['sec_per_step'] / bc['sec_per_step']:.2f}x faster: used")
            t['B_fast'], t['B'] = flags, bc
        else:
            print(f"{size}  B: torch.compile not used:", f"{bc['sec_per_step']:.1f} vs {t['B']['sec_per_step']:.1f} s/step" if bc else tail(lg, 3))
            t['B_fast'] = ENV['GPT2_FAST']
    f.write_text(json.dumps(t, indent=1))
    tune[size] = t
    if 'B' in t:
        t['M'] = dict(t['B'], projected_hours=t['B']['projected_hours'] * 1.05)   # M, G: B's settings, a bit slower
        t['G'] = dict(t['B'], projected_hours=t['B']['projected_hours'] * 1.08)
        t['K'] = dict(t['B'], projected_hours=t['B']['projected_hours'] * 1.07)    # K: B's settings + the match model
        t['P'] = dict(t['B'], projected_hours=t['B']['projected_hours'] * 1.15)    # P: K + the slot memory
    if 'A' in t:
        print(f"{size}  A: micro-batch {t['A_micro']} (torch.compile {bool(t['A_compile'])}), {t['A']['tokens_per_s']:,.0f} tokens/s, about {t['A']['projected_hours']:.1f} h")
    for a in 'BS':
        if a in t:
            print(f"{size}  {a}: {t[a + '_budget']:,} bytes per pass, about {t[a]['projected_hours']:.1f} h")
"""

PROFILE = """
# Forward GPU time per module for B and M at each size here and at 124m, plus a whole forward + backward: shows
# whether B's time goes to the byte-level parts or the delta-rule core (and what the anchor map costs).
for size in dict.fromkeys(SIZES + ['124m']):
    for arm in 'BMG':
        f = W / f'profile_{arm}{tag(size)}.json'
        if f.exists(): continue
        budget = tune[size]['B_budget'] if size in tune else 32768      # 124m: a budget that fits a T4
        if pipe('profile', '--arm', arm, gpu=0, log='profile.log', GPT2_SIZE=size, GPT2_BYTE_BUDGET=budget):
            print('profile failed:', size, arm, tail('profile.log', 5)); continue
for f in sorted(W.glob('profile_*.json')):
    pr = json.loads(f.read_text())
    print(f.stem, f"fwd+bwd {pr['fwd_bwd_seconds']:.2f} s for {pr['windows']} windows;",
          ', '.join(f'{k}: {v:.0%}' for k, v in pr['forward_share'].items()))
"""

TRAIN = """
# Every (arm, size) is a job: train, then (if training finished) evaluate; A at 124m also scores OpenAI's weights (R).
# Two workers, one per GPU, take the jobs longest first.
deadline = T_START + TRAIN_STOP_HOURS * 3600
def progress(name):                         # fraction already trained (from the checkpoint): schedule by what is left
    import torch
    p = W / f'ckpt_{name}.pt'
    if not p.exists(): return 0.0
    st = torch.load(p, map_location='cpu', weights_only=False)
    return 1.0 if st.get('done') else st['step'] / max(1, st.get('steps', 1017))
# Order: jobs already under way first (finish what has started), then GPT-2 (short, and every other arm is compared
# with it), then the rest, shortest remaining first, so each session completes as many comparisons as it can.
jobs = []
for s in SIZES:
    for a in ARMS:
        frac = progress(a + tag(s))
        left = tune[s][a]['projected_hours'] * (1 - frac)
        jobs.append(((0 if 0 < frac < 1 else 1 if a == 'A' else 2), left, a, s))
jobs = [(left, a, s) for _, left, a, s in sorted(jobs)]
print('job order:', [f'{a}{tag(s)} ({left:.1f} h left)' for left, a, s in jobs])
status, lock = {}, threading.Lock()
def run_job(arm, size, gpu):
    name, t = arm + tag(size), tune[size]
    budget = t.get('S_budget', 0) if arm == 'S' else int(t.get('B_budget', 0) * (0.85 if arm in 'GK' else 0.75 if arm == 'P' else 1.0))
    env = dict(GPT2_SIZE=size, GPT2_A_MICRO=t.get('A_micro', 12), GPT2_COMPILE=t.get('A_compile', 1),
               GPT2_BYTE_BUDGET=budget)
    if arm in 'BMGKP' and 'B_fast' in t:          # the speed options chosen at tuning (compile changes no maths)
        env['GPT2_FAST'] = t['B_fast']
    if not done(name):
        if time.time() > deadline:
            status[name] = 'not started (session deadline)'; return
        rc = pipe('train', '--arm', arm, gpu=gpu, log=f'train_{name}.log', GPT2_DEADLINE=deadline, **env)
        if rc == 5:
            status[name] = 'paused at the session deadline (checkpoint saved)'; return
        if rc:
            status[name] = f'training failed (exit {rc})'; return
    for e in [arm] + (['R'] if arm == 'A' and size == '124m' else []):
        ename = e + (tag(size) if e != 'R' else '')
        if (W / f'eval_{ename}.json').exists(): continue
        if hours_left() < EVAL_RESERVE_HOURS:
            status[name] = f'trained; evaluation of {ename} left for the next session'; return
        if pipe('evaluate', '--arm', e, gpu=gpu, log=f'eval_{ename}.log', **env):
            status[name] = f'evaluation of {ename} failed'; return
    status[name] = 'done'
def worker(gpu):
    while True:
        with lock:
            if not jobs: return
            _, arm, size = jobs.pop(0)
        run_job(arm, size, gpu)
workers = [threading.Thread(target=worker, args=(g,)) for g in range(min(2, NGPU))]
[w.start() for w in workers]
while any(w.is_alive() for w in workers):
    for w in workers: w.join(timeout=300)
    logs = sorted(W.glob('train_*.log'), key=lambda p: p.stat().st_mtime)[-2:]
    print(time.strftime('%H:%M'), *[f"| {p.stem}: {tail(p.name)}" for p in logs], flush=True)
print(status)
for name, st in status.items():
    if 'failed' in st: print(name, tail(f'train_{name}.log', 40))
"""

BREAKDOWN = """
for size in SIZES:
    have = ''.join(a for a in ARMS if (W / f'eval_{a}{tag(size)}.json').exists())
    if 'A' in have and len(have) > 1 and not (W / f'breakdown{tag(size)}.md').exists():
        if pipe('breakdown', '--arms', have, '--chunks', 400, gpu=0, log=f'breakdown{tag(size)}.log', GPT2_SIZE=size):
            print('breakdown failed:', tail(f'breakdown{tag(size)}.log', 20))
    if (W / f'breakdown{tag(size)}.md').exists():
        print((W / f'breakdown{tag(size)}.md').read_text())
"""

PACKAGE = """
import zipfile
if list(W.glob('eval_*.json')):
    pipe('summary')
for p in list(W.glob('*.prev.pt')) + list(W.glob('ckpt_*.tmp')) + list(W.glob('*.safetensors')):
    p.unlink()
shutil.rmtree(W / 'tmp', ignore_errors=True)
need = [a + tag(s) for s in SIZES for a in ARMS] + (['R'] if '124m' in SIZES and 'A' in ARMS else [])
finished = all((W / f'eval_{n}.json').exists() for n in need)
if finished:                                    # the training text is no longer needed
    for p in W.glob('train*.t*'): p.unlink()
with zipfile.ZipFile(BASE / 'gpt2_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(W.iterdir()):
        if p.suffix in ('.json', '.md', '.log'): z.write(p, p.name)
    for p in sorted(W.glob('memjournal_*/journal.json')):         # the memory journals (versions and checks)
        z.write(p, f'{p.parent.name}/journal.json')
print('wrote', BASE / 'gpt2_results.zip')
if KEEP is not None:
    sync_to_drive(); shutil.copy2(BASE / 'gpt2_results.zip', KEEP / 'gpt2_results.zip')
    print('saved checkpoints and results to', KEEP)
if finished:
    print((W / 'results.md').read_text())
else:
    print('NOT FINISHED:', status, '\\nNext: ' + ('Add Input -> this notebook (its latest version output), then Save Version again.'
                                         if PLATFORM == 'kaggle' else 'reconnect, Runtime -> Run all: it continues from Drive.'))
"""


def build(name, intro, sizes, arms, profile=False, platform="kaggle", tokens="0.5e9", breakdown=False):
    files = {k: base64.b64encode((GD / k).read_bytes()).decode() for k in EMBED}
    setup = (SETUP.replace("__FILES__", json.dumps(files)).replace("__SIZES__", repr(sizes))
             .replace("__ARMS__", repr(arms)).replace("__PLATFORM__", repr(platform))
             .replace("TOKENS = 0.5e9 ", f"TOKENS = {tokens} "))
    cells = [md(intro + HOWTO), code(setup),
             md(f"## 1. Data: {float(tokens) / 1e9:g}B GPT-2 tokens of OpenWebText, the identical bytes, and the "
                "evaluation sets"), code(PREP),
             md("## 2. The delta-rule kernel (flash-linear-attention, checked against the plain recurrence)"),
             code(KERNEL),
             md("## 3. Batch sizes that fit a T4, and the measured time per job"), code(TUNE),
             *([md("## 3b. Where Grove-Delta's time goes (GPU profile per module, B and M, every size and 124m)"),
                code(PROFILE)] if profile else []),
             md("## 4. Train and evaluate, both T4s in parallel"), code(TRAIN),
             *([md("## 4b. Where the bits go: each arm's bits per GPT-2 token by recall class (copy / seen / new) "
                   "and word position, and each class's share of the gap to GPT-2"), code(BREAKDOWN)]
               if breakdown else []),
             md("## 5. Summary and results zip (checkpoints and data are kept in the output for the next session)"),
             code(PACKAGE)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = GD / "gpt2" / f"{name}.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    one = "\n\n".join("".join(c["source"]) if c["cell_type"] == "code" else
                      "# " + "".join(c["source"]).replace("\n", "\n# ") for c in cells)
    (GD / "gpt2" / f"{name}_onecell.py").write_text(one + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB) and {name}_onecell.py")


INTRO_SPEED = """
# Grove-Delta speed run (free Kaggle, about 30-45 minutes)

Measures how fast Grove-Delta B trains on a T4 with each speed option, before spending the weekly quota on full runs.
No data is downloaded: the timing uses full-size synthetic windows whose lengths vary like real ones.

1. Equivalence on the GPU: B with the fast paths must give the same loss as the original code (fused minGRU scan via
   flash-linear-attention's HGRN kernel, sort-free pooling, shape buckets, and the cuBLAS chunked delta rule).
2. Timing: optimiser-step time and projected hours for 0.5B tokens, for each combination of options, at 30M and 124M,
   one T4 per size.
3. Where the time goes: the module-by-module GPU profile of the original and the fastest variant.

**Settings:** Accelerator = **GPU T4 x2**, Internet = **On**, then Save Version (Save & Run All). Download
`/kaggle/working/gpt2_results.zip` at the end, or just read the table printed by the last cell.
"""

SPEED = """
VARIANTS = ['', 'pool', 'hgrn,pool', 'hgrn,pool,bucket', 'hgrn,pool,bucket,compile', 'mm,hgrn,pool,bucket,compile',
            'mm,hgrn,pool,bucket']
BUDGET = {'16m': 98304, '30m': 65536, '124m': 32768}     # bytes per pass that fit a T4 in the last runs' tuning
SPEED_SIZES = ['30m', '124m']
name = lambda f: f or 'original'
# 1. equivalence on the GPU (fp16, flash-linear-attention installed)
for size in SPEED_SIZES:
    for flags in ('hgrn,pool,bucket', 'mm,hgrn,pool,bucket'):
        out = f'fastcheck_{size}_{flags.replace(",", "+")}.json'
        if not (W / out).exists():
            pipe('fastcheck', '--arm', 'B', '--out', out, gpu=0, log='fastcheck.log', GPT2_SIZE=size, GPT2_FAST=flags)
        if (W / out).exists():
            r = json.loads((W / out).read_text())
            print(f"{size} {flags}: {'SAME MODEL' if r['ok'] else 'DIFFERENT'} (bits {r['bits_base']:.5f} vs {r['bits_fast']:.5f}, max logit diff {r['max_abs_logit_diff']:.1e})")
        else:
            print(f'{size} {flags}: check failed:', tail('fastcheck.log', 8))
# 2. timing: one T4 per size, every variant
def time_size(size, gpu):
    for f in VARIANTS:
        out = f'speed_{size}_{(f or "original").replace(",", "+")}.json'
        if (W / out).exists(): continue
        rc = pipe('bench', '--arms', 'B', '--steps', 6, '--micro-steps', 4, '--tokens', TOKENS, '--out', out,
                  gpu=gpu, log=f'speed_{size}.log', GPT2_SIZE=size, GPT2_FAST=f, GPT2_BYTE_BUDGET=BUDGET[size])
        if rc: print(size, name(f), 'failed:', tail(f'speed_{size}.log', 3))
th = [threading.Thread(target=time_size, args=(sz, g)) for g, sz in enumerate(SPEED_SIZES)]
[t.start() for t in th]; [t.join() for t in th]
rows = []
for size in SPEED_SIZES:
    base = None
    for f in VARIANTS:
        p = W / f'speed_{size}_{(f or "original").replace(",", "+")}.json'
        if not p.exists(): continue
        b = json.loads(p.read_text())['B']
        base = base or b['sec_per_step']
        rows.append((size, name(f), b['sec_per_step'], b['projected_hours'], base / b['sec_per_step'], b['peak_mem_gb']))
print(f"{'size':5} {'variant':30} {'s/step':>7} {'hours':>6} {'speed-up':>8} {'GB':>5}")
for r in rows:
    print(f"{r[0]:5} {r[1]:30} {r[2]:7.1f} {r[3]:6.1f} {r[4]:7.2f}x {r[5]:5.1f}")
(W / 'speed_summary.json').write_text(json.dumps([dict(zip(['size', 'variant', 'sec_per_step', 'hours', 'speedup', 'peak_gb'], r)) for r in rows], indent=1))
# 3. where the time goes (original vs the fastest variant), at 124m
best = min((r for r in rows if r[0] == '124m'), key=lambda r: r[2], default=None)
for f in ['', (best[1] if best and best[1] != 'original' else '')]:
    out = f'profile_124m_{(f or "original").replace(",", "+")}.json'
    if not (W / out).exists():
        pipe('profile', '--arm', 'B', '--out', out, gpu=0, log='profile.log', GPT2_SIZE='124m',
             GPT2_FAST=f.replace(',compile', ''), GPT2_BYTE_BUDGET=BUDGET['124m'])
    if (W / out).exists():
        pr = json.loads((W / out).read_text())
        print('profile', name(f), ', '.join(f'{k.split(" (")[0]}: {v:.0%}' for k, v in pr['forward_share'].items()))
"""

PACK_SPEED = """
import zipfile
with zipfile.ZipFile('/kaggle/working/gpt2_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(W.iterdir()):
        if p.suffix in ('.json', '.log'): z.write(p, p.name)
print('wrote /kaggle/working/gpt2_results.zip')
"""


def build_speed():
    files = {k: base64.b64encode((GD / k).read_bytes()).decode() for k in EMBED}
    setup = (SETUP.replace("__FILES__", json.dumps(files)).replace("__SIZES__", repr(["124m"]))
             .replace("__ARMS__", repr("B")).replace("__PLATFORM__", repr("kaggle")))
    cells = [md(INTRO_SPEED), code(setup),
             md("## 1. The delta-rule kernel check (installs flash-linear-attention)"), code(KERNEL),
             md("## 2. Equivalence, timing of every speed option, and the profile"), code(SPEED),
             md("## 3. Results zip"), code(PACK_SPEED)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = GD / "gpt2" / "kaggle_gpt2_speed.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


def main():
    build("kaggle_gpt2", INTRO_MAIN, ["124m"], "AB")
    build_speed()
    build("kaggle_gpt2_ladder", INTRO_LADDER, ["16m", "30m"], "ASBMG", profile=True)
    build("colab_gpt2", INTRO_COLAB, ["16m", "30m"], "S", platform="colab")
    build("kaggle_gpt2_recall", INTRO_RECALL, ["16m"], "ABKP", tokens="0.1e9", breakdown=True)


if __name__ == "__main__":
    main()
