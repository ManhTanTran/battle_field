"""Dựng hai notebook Subtask A theo đúng khung 10 mục của notebook gốc môn học.

    python kaggle/build_theo_mau.py      -> submissions/phan_A/notebooks_theo_mau/A_{policy,value}_based.ipynb

Khung lấy từ ../tai_lieu (notebook gốc). Mã thuật toán lấy nguyên văn từ hai notebook đã chạy ra v01 và v02
(submissions/phan_A/notebooks). Các ô cài đặt, tiện ích, đánh giá chính thức, kiểm tra model và bảng kết quả
không đổi một ký tự; chỉ thay các ô được phép sửa.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT.parent / "tai_lieu"
OUT = ROOT / "submissions" / "phan_A" / "notebooks_theo_mau"
UNCHANGED = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 17, 18, 19, 20)      # ô giữ nguyên của notebook gốc

SPECS = {
    "A_policy_based": dict(
        template="policy-based-baseline (1).ipynb", algo="mappo", family="policy-based", easy=20, hard=35,
        commands="""STAGES = [                                  # (settings, minutes, output files): one command per entry
    ('hard', f'{HARD_BUDGET}', f'{ALG_NAME}_hard.pt'),      # Hard from scratch
    ('easy', f'{EASY_BUDGET}', f'{ALG_NAME}_easy.pt'),      # then Easy from scratch
]
EXTRA_ARGS = []""",
        loss="value_loss", loss_label="Value loss"),
    "A_value_based": dict(
        template="value-based-baseline.ipynb", algo="vdn", family="value-based", easy=20, hard=30,
        commands="""STAGES = [                                  # (settings, minutes, output files): one command per entry
    # Easy from scratch, then the same weights continue on Hard
    ('easy,hard', f'{EASY_BUDGET},{HARD_BUDGET}', f'{ALG_NAME}_easy.pt,{ALG_NAME}_hard.pt'),
]
EXTRA_ARGS = ['temperature=0.03']""",
        loss="vdn_loss", loss_label="VDN loss"),
}

CONFIG = """# === STUDENT-EDITABLE CONFIGURATION ===
SMOKE_TEST = False           # True: 15-second trainings, only to check that every cell runs
EASY_MINUTES = {easy}.0
HARD_MINUTES = {hard}.0
assert EASY_MINUTES + HARD_MINUTES <= 55.0, 'Leave a buffer under the 60-minute training limit'
TRAINING_LIMIT_SECONDS = 60 * 60

TRAIN_SEEDS = {{'easy': 1, 'hard': 1}}
TRAIN_OPPONENT_MODE = 'self_play'  # the current policy and its own past versions; never the staff base policy
SELECT_MATCHES = 20                # per bot and side, to choose the final weights or their running average

# '' = train from scratch in this notebook.
# A folder = skip training and evaluate the policies that an earlier run of this same code saved there.
TRAINED_RUN = os.environ.get('TRAINED_RUN','')

BASE_POLICY_PATH = os.environ.get('BASE_POLICY_PATH','')

# You may attach staff's base-policy as an Input dataset, or specify a path above.
if not BASE_POLICY_PATH and Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').exists():
    found = list(Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').rglob('base_policy_hard.pt'))
    if found:
        BASE_POLICY_PATH = str(found[0])

# EVALUATION ONLY: never a training opponent, an initialisation or a checkpoint criterion.
base_policy = load_policy(BASE_POLICY_PATH) if BASE_POLICY_PATH and Path(BASE_POLICY_PATH).is_file() else None
print('Staff base policy:',BASE_POLICY_PATH if base_policy is not None else 'not attached (pending evaluations)')

# WALL-CLOCK BUDGET: only the train functions count, NOT the evaluation cells.
train_seconds_used = 0.0

def allowed_training_seconds(requested_minutes):
    left = TRAINING_LIMIT_SECONDS - train_seconds_used
    if left <= 0: raise RuntimeError('60-minute combined training budget exhausted')
    return min(requested_minutes*60, left)

# Training steps 64 matches in parallel processes, so its code is written to files (sections 5 and 6).
os.makedirs('src', exist_ok=True)"""

TRAIN = """# Train both settings; use a common budget shared by Easy and Hard.
# Train time includes environment stepping, optimizer updates, and checkpointing.
EASY_BUDGET = 0.25 if SMOKE_TEST else EASY_MINUTES
HARD_BUDGET = 0.25 if SMOKE_TEST else HARD_MINUTES

{commands}

def run_python(*args):
    print('$ python', *args, flush=True)
    process = subprocess.Popen([sys.executable, '-W', 'ignore', *args], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait(): raise RuntimeError(f'command failed: {{args}}')

if TRAINED_RUN:
    print('TRAINING SKIPPED: policies and training history come from', TRAINED_RUN)
    for setting in ['easy','hard']:
        for name in (f'{{ALG_NAME}}_{{setting}}.pt', f'{{ALG_NAME}}_{{setting}}.pt.json'):
            shutil.copy(Path(TRAINED_RUN)/name, name)
else:
    for settings, minutes, files in STAGES:
        requested = sum(float(m) for m in minutes.split(','))
        assert allowed_training_seconds(requested) >= requested*60, 'Not enough budget left for this stage'
        train_start = time.monotonic()
        run_python(f'src/{{ALG_NAME}}.py', settings, minutes, files, str(TRAIN_SEEDS['hard']), *EXTRA_ARGS)
        train_seconds_used += time.monotonic()-train_start

# Training diagnostics, one entry about every 30 seconds.
histories = {{s: json.loads(Path(f'{{ALG_NAME}}_{{s}}.pt.json').read_text()) for s in ['easy','hard']}}
easy_history, hard_history = histories['easy'], histories['hard']
if TRAINED_RUN:
    train_seconds_used = 60*sum(h[-1]['min'] for h in histories.values())

print('Total training seconds: ',round(train_seconds_used,1))
assert train_seconds_used <= TRAINING_LIMIT_SECONDS + 2, 'Training exceeded total budget'

# Final weights or their running average: chosen by matches against scripted bots only, never the base policy.
if not TRAINED_RUN:
    for setting in ['easy','hard']:
        run_python('src/select_ckpt.py', f'{{ALG_NAME}}_{{setting}}.pt', setting, str(1 if SMOKE_TEST else SELECT_MATCHES))

if Path(OUT_DIR).resolve() != Path.cwd().resolve():
    for setting in ['easy','hard']:
        shutil.copy(f'{{ALG_NAME}}_{{setting}}.pt', OUT_DIR)"""

PLOT = """# Learning diagnostics; these are TRAINING metrics, not official evaluation metrics.
fig,axes=plt.subplots(1,3,figsize=(16,4))
for setting,h in [('easy',easy_history),('hard',hard_history)]:
    if not h: continue
    steps=[a['steps'] for a in h]
    axes[0].plot(steps,[a['win_vs_past'] for a in h],label=setting)
    axes[1].plot(steps,[100*a['blue_kill'] for a in h],label=setting)   # blue kills = red deaths
    axes[2].plot(steps,[a['{loss}'] for a in h],label=setting)
for ax,label in zip(axes,['Win rate vs past versions (recent)','Self-play red death % (recent)','{loss_label}']):
    ax.set_xlabel('Environment steps');ax.set_title(label);ax.legend();ax.grid(alpha=.2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR,f'{{ALG_NAME}}_training_curves.png'),dpi=130)
plt.show()"""


def text(cell):
    return "".join(cell["source"])


def trained_files(name):
    """Các file mã trong notebook đã chạy ra model nộp."""
    files = {}
    for cell in json.loads((ROOT / "submissions/phan_A/notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]:
        if text(cell).startswith("%%writefile "):
            header, _, body = text(cell).partition("\n")
            files[header.split()[1]] = body
    return files


def build(name, spec):
    notebook = json.loads((DOCS / spec["template"]).read_text(encoding="utf-8"))
    original = notebook["cells"]
    files, algo = trained_files(name), spec["algo"]
    main = files[f"src/{algo}.py"]
    cut = main.index("\n\ndef train(")                  # phần trên: cấu hình và mạng; phần dưới: thuật toán

    def write(path, body=None, flag=""):
        return f"%%writefile {flag}{path}\n{files[path] if body is None else body}"

    new = {
        9: [CONFIG.format(**spec)],
        11: [f"ALG_NAME='{algo}';ALG_FAMILY='{spec['family']}'", write(f"src/{algo}.py", main[:cut])],
        13: [write("src/fast_env.py"), write("src/par_env.py"), write("src/selfplay.py"),
             write(f"src/{algo}.py", main[cut:], "-a "),
             write("src/official_eval.py"), write("src/bots.py"), write("src/measure.py"), write("src/select_ckpt.py")],
        15: [TRAIN.format(**spec)],
        21: [PLOT.format(**spec)],
    }
    assert set(new) | set(UNCHANGED) == set(range(len(original)))
    cells = []
    for i, cell in enumerate(original):
        for source in new.get(i, [text(cell)]):
            item = dict(cell_type=cell["cell_type"], id=f"c{len(cells)}", metadata={},
                        source=source.splitlines(True))
            if cell["cell_type"] == "code":
                item.update(execution_count=None, outputs=[])
            cells.append(item)
    notebook.update(cells=cells, nbformat=4, nbformat_minor=5)
    notebook["metadata"]["kaggle"].update(accelerator="nvidiaTeslaT4", isGpuEnabled=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT / f"{name}.ipynb", len(cells), "cells")


if __name__ == "__main__":
    for name, spec in SPECS.items():
        build(name, spec)
