"""Pack the bzrl/ package and tests/ into a private Kaggle notebook, run it there, and print its log.

    python kaggle/kaggle_run.py bz-step2-measure "python -m bzrl.eval.measure bots 40 hard" ["next command" ...] [--gpu] [--base]

--save  only write notebooks/<name>.ipynb, to open by hand; nothing is sent to Kaggle
--kernel=<slug>  attach the output of an earlier bz-step notebook of this account (repeatable)
--gpu   ask for a GPU (uses the weekly quota)      --base  attach the staff base policy (evaluation only)
--lanchester-check  also package the Lanchester evaluation runner and benchmark helpers
The notebook name must start with "bz-step", so a notebook made by hand is never overwritten.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "kimanh2002/base-policy/pytorch/state3/1"
INSTALL = '''import os, shutil, subprocess, sys
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "magent2==0.3.4"], check=True)
found = [p.parent for p in Path("/kaggle/input").rglob("setup.py") if (p.parent / "battle_zones" / "__init__.py").exists()]
assert found, "attach the dataset kimanh2002/battle-zones"
shutil.rmtree("/tmp/bz", ignore_errors=True); shutil.copytree(found[0], "/tmp/bz")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "/tmp/bz"], check=True)
for d in ("bzrl/env", "bzrl/baselines", "bzrl/methods", "bzrl/eval", "tests"): os.makedirs(d, exist_ok=True)
print("python", sys.version.split()[0], "| CPU:", os.cpu_count())'''


def kaggle_env():
    env = os.environ.copy()
    dotenv = ROOT / ".env"
    if dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8-sig").splitlines():
            key, _, token = line.partition("=")
            if key.strip() == "KAGGLE_API_TOKEN" and token.strip():
                env.setdefault("KAGGLE_API_TOKEN", token.strip().strip("'\""))
    return env


def kaggle(*args, env=None):
    env = kaggle_env() if env is None else env
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], env=env,
                       capture_output=True, text=True, encoding="utf-8")
    return r.stdout + r.stderr


def code_files():
    """The project's own code that a notebook needs: the bzrl/ package and tests/."""
    return sorted([*ROOT.glob("bzrl/**/*.py"), *ROOT.glob("tests/*.py")])


def main():
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    slug, *commands = [a for a in sys.argv[1:] if not a.startswith("--")]
    assert slug.startswith("bz-step") and commands, __doc__
    sources = [INSTALL]
    files = code_files()
    if "--lanchester-check" in flags:
        sources.append("Path('experiments').mkdir(exist_ok=True)")
        files += [ROOT / "experiments" / f for f in ("benchmark.py", "lanchester_check.py")]
    for f in files:
        path = f.relative_to(ROOT).as_posix()
        code = f.read_text(encoding="utf-8")
        sources.append(f"Path({path!r}).write_text({code!r}, encoding='utf-8')")
    if "--lanchester-check" in flags:
        sources.extend(f"subprocess.run({c!r}, shell=True, check=True)" for c in commands)
    else:
        sources.extend("!" + c for c in commands)
    cells = [dict(cell_type="code", id=f"c{i}", metadata={}, execution_count=None, outputs=[],
                  source=s.rstrip("\n").splitlines(True)) for i, s in enumerate(sources)]
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")))
    if "--save" in flags:
        out = ROOT / "kaggle" / "notebooks" / f"{slug}.ipynb"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
        return print("saved", out)
    kernels = [f.split("=", 1)[1] for f in flags if f.startswith("--kernel=")]
    run_notebook(slug, notebook, gpu="--gpu" in flags, base="--base" in flags, kernels=kernels)


def run_notebook(slug, notebook, gpu=False, base=False, kernels=(), collect=False):
    """Push ``notebook`` as the private Kaggle notebook ``slug``, wait for it, download its output to ket_qua/<slug>."""
    assert slug.startswith("bz-step"), "the notebook name must start with bz-step"
    env = kaggle_env()
    account = re.search(r"^(?:- )?username:\s*([\w-]+)\s*$",
                        kaggle("config", "view", env=env), flags=re.MULTILINE | re.IGNORECASE)
    if not account or account[1].lower() == "none":
        sys.exit("Chưa xác định được tài khoản Kaggle. Kiểm tra KAGGLE_API_TOKEN trong .env.")
    user = account[1]
    ref = f"{user}/{slug}"
    if not collect:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "nb.ipynb").write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
            (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(dict(
                id=ref, title=slug, code_file="nb.ipynb", language="python", kernel_type="notebook", is_private=True,
                enable_gpu=gpu, enable_tpu=False, enable_internet=True,
                dataset_sources=["kimanh2002/battle-zones"], competition_sources=[],
                kernel_sources=[f"{user}/{k}" for k in kernels], model_sources=[BASE_MODEL] if base else []
            )), encoding="utf-8")
            pushed = kaggle("kernels", "push", "-p", tmp, *(["--accelerator", "NvidiaTeslaT4"] if gpu else []),
                            env=env).strip()
            print(pushed, flush=True)
            if "successfully pushed" not in pushed:
                sys.exit("NOT STARTED: Kaggle refused the notebook")
    failures = 0
    while True:
        status = kaggle("kernels", "status", ref, env=env).strip()
        match = re.search(r"KernelWorkerStatus\.(\w+)", status)
        if match:
            if match.group(1).upper() not in {"RUNNING", "QUEUED", "SUBMITTED", "PENDING"}:
                break
            failures = 0
        else:
            failures += 1
            if failures == 5:
                sys.exit(f"Chưa đọc được trạng thái {ref}. Có thể thu kết quả bằng --collect.")
        time.sleep(30)
    print(status)
    out = ROOT / "experiments" / "runs" / slug
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", ref, "-p", str(out), env=env)
    for copy in ("bzrl", "tests"):                    # the notebook's own copies of this project's code
        shutil.rmtree(out / copy, ignore_errors=True)
    for log in out.glob("*.log"):
        text = log.read_text(encoding="utf-8")
        try:
            text = "".join(x["data"] for x in json.loads(text))
        except ValueError:
            pass
        (out / "log.txt").write_text(text, encoding="utf-8")
        print(text[-12000:])
    if not re.search(r"\bCOMPLETE\b", status, flags=re.IGNORECASE):
        sys.exit(f"Kaggle chưa hoàn tất {ref}. Trạng thái: {status}")


if __name__ == "__main__":
    main()
