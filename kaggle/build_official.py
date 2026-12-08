"""Write the two Subtask A notebooks, which also run Subtask B by changing paths only.

    python kaggle/build_official.py            -> kaggle/notebooks/A_policy_based.ipynb, kaggle/notebooks/A_value_based.ipynb
    python kaggle/build_official.py --run A_policy_based bz-step5-mappo

The notebooks actually submitted for Subtask A are frozen in submissions/phan_A/notebooks/ (built from the
flat src/ layout of the time); this script now builds the same notebooks from the bzrl/ package.
                                              also run it on a Kaggle GPU with the base policy attached

Subtask A (POLICY_PATHS left at None): install, train within 60 minutes, export <algo>_easy.pt and <algo>_hard.pt,
evaluate the Subtask A table, and preview the Subtask B score against the base policy.
Subtask B (POLICY_PATHS and BASELINE_PATHS filled in): training is skipped, the given policies are copied, and the
nominated one plays red against every baseline -> results_B.json. No other cell changes.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle"))
from kaggle_run import INSTALL, code_files, run_notebook

NOTEBOOKS = {
    "A_policy_based": dict(algo="mappo", title="MAPPO (policy-based)", commands=[
        ["-m", "bzrl.methods.mappo", "hard", "35", "mappo_hard.pt", "1"],      # trained separately: Hard from scratch,
        ["-m", "bzrl.methods.mappo", "easy", "20", "mappo_easy.pt", "1"],      # then Easy from scratch (55 minutes in all)
    ]),
    "A_value_based": dict(algo="vdn", title="VDN (value-based)", commands=[
        ["-m", "bzrl.methods.vdn", "easy,hard", "20,30", "vdn_easy.pt,vdn_hard.pt", "1", "temperature=0.03"],   # Easy 20 min, then the same weights on Hard 30 min
    ]),
}

INTRO = """# MAgent Battle-Zones: {title}

Self-play only: the policy plays against itself and its own past versions. The staff base policy and the Subtask B
baselines are used for evaluation only (never as training opponents, for initialisation or to choose checkpoints).

**Subtask A**: run all cells as they are. Training takes at most 60 minutes of GPU time. For each setting the final policy or
the weight average is kept, whichever wins more against the scripted bots; the policies are then exported and evaluated (easy->easy 20 episodes, hard->hard 50, easy->hard 50; against random and the base policy).

**Subtask B**: change only the paths in the configuration cell, then run all cells. With `POLICY_PATHS` filled in,
training is skipped; the nominated policy plays red against every file in `BASELINE_PATHS` (50 episodes each, Hard,
official seeds) and the results are written to `results_B.json`."""

CONFIG = """# ===== Configuration: in Subtask B only these paths change =====
# None: train from scratch (Subtask A). Paths to exported .pt files: skip training, evaluate them (Subtask B).
POLICY_PATHS = {{"easy": None, "hard": None}}   # e.g. {{"easy": "/kaggle/input/<dataset>/{algo}_easy.pt", "hard": "/kaggle/input/<dataset>/{algo}_hard.pt"}}
# None: the base policy (Subtask A). Subtask B: ["/kaggle/input/<baselines>/<file>.pt", ...]
BASELINE_PATHS = None
# None: look for base_policy_hard.pt under /kaggle/input
BASE_POLICY_PATH = None"""

FIXED = """# Fixed settings (not changed in Subtask B)
ALGO = "{algo}"
NOMINATED = "hard"                    # policy nominated for Subtask B: {algo}_hard.pt
EPISODES_B = 50
SELECT_MATCHES = 20                   # per bot and side, to choose the final policy or the weight average
TRAIN_COMMANDS = {commands}"""

TRAIN = """import shutil, subprocess, sys, time
from pathlib import Path

TRAIN = all(p is None for p in POLICY_PATHS.values())
if TRAIN:
    start = time.monotonic()
    for cmd in TRAIN_COMMANDS:          # each stage stops itself on its own wall-clock budget
        print("$ python", *cmd, flush=True)
        subprocess.run([sys.executable, "-W", "ignore", *cmd], check=True)
    minutes = (time.monotonic() - start) / 60
    print(f"total training wall-clock: {minutes:.1f} min (budget 60)")
    # final policy or weight average: chosen with the scripted bots only (never the base policy)
    for setting in ("easy", "hard"):
        subprocess.run([sys.executable, "-W", "ignore", "-m", "bzrl.eval.select_ckpt", f"{ALGO}_{setting}.pt", setting,
                        str(SELECT_MATCHES)], check=True)
else:
    for setting, path in POLICY_PATHS.items():
        shutil.copy(path, f"{ALGO}_{setting}.pt")
    print("evaluation only, training skipped. Policies:", POLICY_PATHS)"""

EVAL_A = """from bzrl.eval import subtask_a, subtask_b

base = BASE_POLICY_PATH or str(next(Path("/kaggle/input").rglob("base_policy_hard.pt")))
if BASELINE_PATHS is None:
    subtask_a.run(ALGO, f"{ALGO}_easy.pt", f"{ALGO}_hard.pt", base, out=f"results_A_{ALGO}.json")
else:
    print("Subtask B run: the Subtask A table is not recomputed")"""

EVAL_B = """# Subtask B: the nominated policy plays red against every baseline, 50 episodes each, Hard, official seeds.
# In a Subtask A run this is a preview against the base policy only.
subtask_b.run(f"{ALGO}_{NOMINATED}.pt", BASELINE_PATHS or [base], episodes=EPISODES_B,
              out="results_B.json" if BASELINE_PATHS else f"results_B_preview_{ALGO}.json")"""


def cell(source, kind="code"):
    c = dict(cell_type=kind, metadata={}, source=source.rstrip("\n").splitlines(True))
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build(name, algo, title, commands):
    cells = [cell(INTRO.format(title=title), "markdown"), cell(INSTALL)]
    for f in code_files():
        cells.append(cell(f"%%writefile {f.relative_to(ROOT).as_posix()}\n{f.read_text(encoding='utf-8')}"))
    cells += [cell(CONFIG.format(algo=algo)), cell(FIXED.format(algo=algo, commands=json.dumps(commands))),
              cell(TRAIN), cell(EVAL_A), cell(EVAL_B)]
    for i, c in enumerate(cells):
        c["id"] = f"c{i}"
    nb = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")))
    out = ROOT / "kaggle" / "notebooks" / f"{name}.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)
    return nb


if __name__ == "__main__":
    built = {name: build(name, **spec) for name, spec in NOTEBOOKS.items()}
    if "--run" in sys.argv:
        name, slug = sys.argv[sys.argv.index("--run") + 1:][:2]
        run_notebook(slug, built[name], gpu=True, base=True)
