"""Train one version on a Kaggle GPU from its config, benchmark it there, and bring the results home.

    python experiments/run.py v09_my_idea                 # train + standard benchmark (with the base policy)
    python experiments/run.py v09_my_idea --save          # only write kaggle/notebooks/<slug>.ipynb, send nothing
    python experiments/run.py v09_my_idea --branch main   # branch of the GitHub repo that holds models/ (league members)
    python experiments/run.py v09_cross                   # đấu chéo bốn checkpoint v09 trên Kaggle

Workflow for a new idea:
  1. copy a config in experiments/configs/ to <new id>.json; set parent, summary, changes, commands, status "candidate"
     (commands run from the repo root; the last one must write hard.pt, plus hard_avg.pt if it trains)
  2. python experiments/run.py <id>              -> experiments/runs/<slug>/ and experiments/results/<id>/benchmark.json
  3. python experiments/leaderboard.py           -> experiments/LEADERBOARD.md compares it with every other version
  4. set status (adopted / candidate / rejected / over_budget) and verdict in the config, rerun leaderboard.py
"""
import argparse
import json
import shlex
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle"))
REPO = "https://github.com/ManhTanTran/battle_field.git"
V09 = ("v09a_vdn_rerun_s1", "v09b_vdn_rerun_s2", "v09c_qmix_s1", "v09d_qmix_s2")


def read_config(id):
    return json.loads((ROOT / "experiments" / "configs" / f"{id}.json").read_text(encoding="utf-8"))


def code_cell(path):
    source = path.read_text(encoding="utf-8")
    return f"%%writefile {path.relative_to(ROOT).as_posix()}\n{source or '# Gói Python.'}"


def gpu_cell():
    return ('import torch\n'
            'assert torch.cuda.is_available(), "Kaggle chưa cấp GPU, dừng trước khi train hoặc đánh giá."\n'
            'print("GPU:", torch.cuda.get_device_name(), flush=True)')


def ablation_cell(cfg, branch, n):
    train_commands = [shlex.split(c)[1:] for c in cfg["commands"]]
    return f"""import json, shutil, subprocess, sys, time
from pathlib import Path

def run(*args):
    subprocess.run([sys.executable, "-W", "ignore", *args], check=True)

subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", {branch!r}, {REPO!r}, "/tmp/battle_field_refs"],
               check=True)
for ref in {cfg["benchmark_refs"]!r}:
    ref_cfg = json.loads(Path(f"experiments/configs/{{ref}}.json").read_text(encoding="utf-8"))
    path = Path(ref_cfg["weights"])
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path("/tmp/battle_field_refs") / path, path)
start = time.monotonic()
for args in {train_commands!r}:
    run(*args)
train_seconds = time.monotonic() - start

stages = {{}}
for setting in ("easy", "hard"):
    path = f"{{setting}}.pt"
    history = json.loads(Path(path + ".json").read_text(encoding="utf-8"))
    last = history[-1]
    stages[setting] = dict(minutes=last["min"], steps=int(last["steps"]))
    run("-m", "bzrl.eval.select_ckpt", path, setting, "20")
    stages[setting]["checkpoint"] = json.loads(
        Path(f"{{setting}}_select.json").read_text(encoding="utf-8"))["chosen"]
Path("training.json").write_text(json.dumps(dict(train_seconds=train_seconds, stages=stages), indent=2),
                                 encoding="utf-8")
for setting in ("easy", "hard"):
    Path(f"{{setting}}.pt").rename(f"{cfg['id']}_{{setting}}.pt")

base = str(next(Path("/kaggle/input").rglob("base_policy_hard.pt")))
run("experiments_benchmark.py", {cfg["id"]!r}, "--weights", "{cfg['id']}_hard.pt", "--n", "{n}",
    "--base", base, "--out", "benchmark.json", "--refs", *{cfg["benchmark_refs"]!r})
shutil.rmtree("models")
run("-m", "bzrl.eval.subtask_a", {cfg["id"]!r}, "{cfg['id']}_easy.pt", "{cfg['id']}_hard.pt", base,
    "--out", "results_A.json")
"""


def cross_cell(n):
    return f"""import shutil, subprocess, sys
from pathlib import Path

for id in {V09!r}:
    model = Path("models") / id / "hard.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(next(Path("/kaggle/input").rglob(f"{{id}}_hard.pt")), model)
subprocess.run([sys.executable, "experiments_benchmark.py", "--cross", *{V09!r},
                "--n", "{n}", "--out", "benchmark.json"], check=True)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id", help="ID phiên bản hoặc v09_cross để đấu chéo bốn checkpoint")
    ap.add_argument("--slug", help="Tên notebook Kaggle, mặc định lấy từ cấu hình ablation hoặc bz-step-<id>")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--n", type=int, default=50, help="benchmark matches per pair")
    ap.add_argument("--checkpoint", default="hard_avg.pt", help="file the benchmark measures (hard.pt or hard_avg.pt)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true")
    mode.add_argument("--collect", action="store_true", help="theo dõi và tải kết quả của notebook đã gửi")
    a = ap.parse_args()
    cross = a.id == "v09_cross"
    cfg = {} if cross else read_config(a.id)
    ablation = "benchmark_refs" in cfg
    slug = a.slug or (cfg.get("kaggle_slug") if ablation else None) or ("bz-step-" + a.id.replace("_", "-"))[:50]
    from kaggle_run import INSTALL, code_files, run_notebook
    sources = ([gpu_cell()] if ablation or cross else []) + [
               INSTALL, *(code_cell(f) for f in code_files()),
               "%%writefile experiments_benchmark.py\n" + (ROOT / "experiments" / "benchmark.py").read_text(encoding="utf-8")
               .replace("ROOT = Path(__file__).resolve().parent.parent", "ROOT = Path(__file__).resolve().parent"),
               "import os; os.makedirs('experiments/configs', exist_ok=True)",
               *[f"%%writefile experiments/configs/{p.name}\n{p.read_text(encoding='utf-8')}"
                 for p in sorted((ROOT / "experiments" / "configs").glob("*.json"))]]
    if cross:
        sources.append(cross_cell(a.n))
    elif ablation:
        sources.append(ablation_cell(cfg, a.branch, a.n))
    else:
        commands = [f"git clone -q --depth 1 -b {a.branch} {REPO} repo && cp -r repo/models models && ls models",
                    *[c.replace("python -m", "python -W ignore -m") for c in cfg["commands"]],
                    f"python -W ignore experiments_benchmark.py {a.id} --weights {a.checkpoint} --n {a.n} "
                    f"--base $(find /kaggle/input -name base_policy_hard.pt | head -1) --out benchmark.json"]
        sources.extend("!" + c for c in commands)
    cells = [dict(cell_type="code", id=f"c{i}", metadata={}, execution_count=None, outputs=[],
                  source=s.rstrip("\n").splitlines(True)) for i, s in enumerate(sources)]
    nb = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")))
    if a.save:
        out = ROOT / "kaggle" / "notebooks" / f"{slug}.ipynb"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        return print("Đã lưu notebook", out)
    kernels = [read_config(id)["kaggle_slug"] for id in V09] if cross else []
    run_notebook(slug, nb, gpu=True, base=not cross, kernels=kernels, collect=a.collect)
    run_dir = ROOT / "experiments" / "runs" / slug
    res = ROOT / "experiments" / "results" / a.id
    artifacts = ["benchmark.json"]
    checkpoints = {}
    if ablation:
        artifacts += ["results_A.json", "training.json", "easy_select.json", "hard_select.json"]
        checkpoints = {f"{a.id}_easy.pt": cfg["weights_easy"], f"{a.id}_hard.pt": cfg["weights"]}
    if (ablation or cross) and any(not (run_dir / name).is_file() for name in (*artifacts, *checkpoints)):
        sys.exit(f"Thiếu kết quả của {slug}. Xem log Kaggle ở {run_dir}.")
    res.mkdir(parents=True, exist_ok=True)
    for name in (*artifacts, "log.txt"):
        if (run_dir / name).exists():
            shutil.copy(run_dir / name, res / ("kaggle_log.txt" if name == "log.txt" else name))
    for name, dest in checkpoints.items():
        path = ROOT / dest
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_dir / name, path)
    print("Đã lưu kết quả tại", res)


if __name__ == "__main__":
    main()
