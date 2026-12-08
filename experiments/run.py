"""Train one version on a Kaggle GPU from its config, benchmark it there, and bring the results home.

    python experiments/run.py v09_my_idea                 # train + standard benchmark (with the base policy)
    python experiments/run.py v09_my_idea --save          # only write kaggle/notebooks/<slug>.ipynb, send nothing
    python experiments/run.py v09_my_idea --branch main   # branch of the GitHub repo that holds models/ (league members)

Workflow for a new idea:
  1. copy a config in experiments/configs/ to <new id>.json; set parent, summary, changes, commands, status "candidate"
     (commands run from the repo root; the last one must write hard.pt, plus hard_avg.pt if it trains)
  2. python experiments/run.py <id>              -> experiments/runs/<slug>/ and experiments/results/<id>/benchmark.json
  3. python experiments/leaderboard.py           -> experiments/LEADERBOARD.md compares it with every other version
  4. set status (adopted / candidate / rejected / over_budget) and verdict in the config, rerun leaderboard.py
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle"))
REPO = "https://github.com/ManhTanTran/battle_field.git"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--slug", help="Kaggle notebook name (default: bz-<id> with _ as -)")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--n", type=int, default=50, help="benchmark matches per pair")
    ap.add_argument("--checkpoint", default="hard_avg.pt", help="file the benchmark measures (hard.pt or hard_avg.pt)")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "experiments" / "configs" / f"{a.id}.json").read_text(encoding="utf-8"))
    slug = a.slug or ("bz-" + a.id.replace("_", "-"))[:50]
    commands = [f"git clone -q --depth 1 -b {a.branch} {REPO} repo && cp -r repo/models models && ls models",
                *[c.replace("python -m", "python -W ignore -m") for c in cfg["commands"]],
                f"python -W ignore experiments_benchmark.py {a.id} --weights {a.checkpoint} --n {a.n} "
                f"--base $(find /kaggle/input -name base_policy_hard.pt | head -1) --out benchmark.json"]
    from kaggle_run import INSTALL, code_files, run_notebook
    sources = [INSTALL, *[f"%%writefile {f.relative_to(ROOT).as_posix()}\n{f.read_text(encoding='utf-8')}" for f in code_files()],
               "%%writefile experiments_benchmark.py\n" + (ROOT / "experiments" / "benchmark.py").read_text(encoding="utf-8")
               .replace("ROOT = Path(__file__).resolve().parent.parent", "ROOT = Path(__file__).resolve().parent"),
               "import os; os.makedirs('experiments/configs', exist_ok=True)",
               *[f"%%writefile experiments/configs/{p.name}\n{p.read_text(encoding='utf-8')}"
                 for p in sorted((ROOT / "experiments" / "configs").glob("*.json"))],
               *["!" + c for c in commands]]
    cells = [dict(cell_type="code", id=f"c{i}", metadata={}, execution_count=None, outputs=[],
                  source=s.rstrip("\n").splitlines(True)) for i, s in enumerate(sources)]
    nb = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")))
    if a.save:
        out = ROOT / "kaggle" / "notebooks" / f"{slug}.ipynb"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        return print("saved", out)
    run_notebook(slug, nb, gpu=True, base=True)
    run_dir = ROOT / "experiments" / "runs" / slug
    res = ROOT / "experiments" / "results" / a.id
    res.mkdir(parents=True, exist_ok=True)
    for name in ("benchmark.json", "log.txt"):
        if (run_dir / name).exists():
            shutil.copy(run_dir / name, res / ("kaggle_log.txt" if name == "log.txt" else name))
    print("results in", res, "- now run: python experiments/leaderboard.py")


if __name__ == "__main__":
    main()
