"""Evaluation only: trained policies with the official evaluate(), in the six match-ups of subtask A.

    python tests/policy_vs_base.py easy.pt hard.pt [episodes]

Uses its own seed, so the official evaluation seeds stay unseen until the submission run.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bzrl.eval.measure import SEED, play
from bzrl.eval.official_eval import RandomPolicy, evaluate, fmt, load_policy

ours = dict(easy=load_policy(sys.argv[1]), hard=load_policy(sys.argv[2]))
n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
base = load_policy(str(next(Path("/kaggle/input").rglob("base_policy_hard.pt"))))      # the staff policy for every setting
for trained, played in (("easy", "easy"), ("hard", "hard"), ("easy", "hard")):
    for name, opponent in (("random", RandomPolicy(seed=1)), ("base", base)):
        print(f"{trained}->{played} vs {name:6s}", fmt(evaluate(ours[trained], opponent, played, n, seed=SEED)), flush=True)

# how strength grows with training time: the final Hard policy against its own snapshots
for snap in sorted(Path(".").glob(sys.argv[2][:-3] + "_*m.pt")):
    old = load_policy(str(snap))
    print(f"final vs {snap.name}: as red", play(ours["hard"], old, "hard", n), "| as blue", play(old, ours["hard"], "hard", n), flush=True)
