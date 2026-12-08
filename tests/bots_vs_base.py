"""One-off calibration: the scripted bots against the staff base policy, with the official evaluate()."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bzrl.baselines.bots import make_bots
from bzrl.eval.measure import SEED
from bzrl.eval.official_eval import evaluate, fmt, load_policy

base = load_policy(str(next(Path("/kaggle/input").rglob("base_policy_hard.pt"))))
print("base  as red vs base", fmt(evaluate(base, base, "hard", 20, seed=SEED)), flush=True)
for name, bot in make_bots(seed=3).items():
    print(f"{name:8s} as red vs base", fmt(evaluate(bot, base, "hard", 20, seed=SEED)), flush=True)
