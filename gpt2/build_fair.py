"""Builds fair_test.ipynb: the fair GPT-2 vs Grove test (gpt2/fair.py) on Kaggle (two T4s) or Colab (one T4).

    python gpt2/build_fair.py <commit>      (the repo commit the notebook checks out, so a run is reproducible)
"""
import json, sys
from pathlib import Path

COMMIT = sys.argv[1] if len(sys.argv) > 1 else "main"

INTRO = """# Fair test: GPT-2 vs Grove, with and without Muon (same rules, nothing uncounted)

Four models at 16M total parameters (lookup tables counted), each tuned on its own:

| Model | Shape | Optimiser |
|---|---|---|
| GPT-2 | d256, 4 layers: 16.29M | AdamW |
| GPT-2 + Muon | the same | Muon on hidden matrices (5x the AdamW rate), AdamW on embeddings and head |
| Grove (recall + 4 concat tables) | d256, 3 layers: 16.17M | AdamW |
| Grove + Muon + table optimiser | the same | as GPT-2 + Muon, plus no weight decay and 3x rate on the hashed tables |

The Muon and table changes won a CPU screen on 2026-12-07 (-0.065 bits per byte for Grove over 3 seeds). GPT-2 gets
Muon too, so a gain that only comes from the optimiser shows up on both sides.

- **Same data:** OpenWebText, GPT-2's tokenizer, 1,024-token windows, the same batches in the same order. Grove
  reads the same windows as bytes. Both are scored in bits per byte of the same text.
- **Tuned for each:** each model picks its own learning rate from the same sweep (1e-3, 2e-3, 4e-3, widened when
  the best is at an edge), 600 steps each, chosen on held-out windows that the final score never uses.
- **Long runs:** 6,000 steps (~98M tokens) at each model's rate, seeds 0-2.
- **Precision:** float16 for both only if a 100-step check shows it changes neither and saves time.

**Kaggle:** Accelerator = **GPU T4 x2**, Internet = **On**, then **Save Version -> Save & Run All (Commit)**.
About 8 hours on two T4s; it pauses cleanly at 11.3 hours if slower. Results: `fair_results.md` and
`fair_results.zip` in the version's output.
"""

SETUP = r"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
T_START = time.time()
COMMIT = '__COMMIT__'                        # the grove-delta commit this notebook runs (reproducible)
KAGGLE = Path('/kaggle').exists()
if KAGGLE:
    BASE, RAW, REPO = Path('/kaggle/working/fair'), Path('/kaggle/tmp_owt'), Path('/kaggle/tmp_repo')
    if not (BASE / 'fair_plan.txt').exists() and Path('/kaggle/input').exists():
        prev = sorted(p.parent for p in Path('/kaggle/input').rglob('fair_plan.txt'))
        if prev:                             # a previous session's output, attached as an input: continue from it
            print('continuing from', prev[0])
            shutil.copytree(prev[0], BASE, dirs_exist_ok=True)
else:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE, RAW, REPO = Path('/content/drive/MyDrive/grove_fair'), Path('/content/owt_raw'), Path('/content/grove-delta')
for p in (BASE, RAW):
    p.mkdir(parents=True, exist_ok=True)
(BASE / 'fair_plan.txt').write_text(f'grove-delta commit {COMMIT}\n')
if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/Nikunj-Mehndiratta/grove-delta', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', COMMIT], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'tiktoken'], check=True)
try:
    gpus = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout
except FileNotFoundError:
    gpus = ''
print(gpus or 'NO GPU: Kaggle: Accelerator = GPU T4 x2; Colab: Runtime -> Change runtime type -> T4 GPU')
assert gpus, 'needs a GPU'
sys.path.insert(0, str(REPO))
from gpt2 import fair
DATA = BASE / 'data'
fair.main(['prep', '--data', str(DATA), '--raw', str(RAW)])   # OpenWebText + GPT-2 tokens, once (~10 min)
"""

RUN = r"""
STOP_HOURS = 11.3 if KAGGLE else 11.5        # Kaggle sessions end at 12 hours: pause cleanly before that
left = STOP_HOURS - (time.time() - T_START) / 3600
fair.main(['run', '--data', str(DATA), '--stop-hours', f'{left:.2f}'])
"""

SUMMARY = r"""
fair.main(['summary', '--data', str(DATA)])
keep = BASE / 'fair_results'
shutil.rmtree(keep, ignore_errors=True); keep.mkdir()
for p in DATA.iterdir():
    if p.suffix in ('.json', '.md') and not p.name.startswith('ckpt_'):
        shutil.copy2(p, keep / p.name)
shutil.copytree(DATA / 'logs', keep / 'logs', dirs_exist_ok=True)
print('zipped:', shutil.make_archive(str(BASE / 'fair_results'), 'zip', keep))
"""

cells = [{"cell_type": "markdown", "metadata": {}, "source": INTRO.strip().splitlines(True)}]
for src in (SETUP.replace("__COMMIT__", COMMIT), RUN, SUMMARY):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.strip("\n").splitlines(True)})
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                              "isGpuEnabled": True},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("fair_test.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "for commit", COMMIT)
