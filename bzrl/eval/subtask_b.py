"""Subtask B: the nominated policy plays red against every baseline (blue), Hard setting, official seeds.

    python -m bzrl.eval.subtask_b policy.pt baseline.pt [baseline.pt ...] [--episodes 50] [--out results_B.json]

Evaluation only: nothing here trains, and the baselines are only ever opponents in evaluate().
"""
import datetime
import json
import sys
from pathlib import Path

import numpy as np

from bzrl.eval.official_eval import EVAL_SEED, evaluate, fmt, load_policy


def score(r):
    """Subtask B score of one baseline: 0.8 (W + 0.5 D) + 0.2 (kill % - death % + 100) / 200, in [0, 1]."""
    return 0.8 * (r["win"] + 0.5 * r["draw"]) + 0.2 * (r["kill_pct"] - r["death_pct"] + 100) / 200


def plain(r):
    return {k: float(v) if isinstance(v, (np.floating, np.integer)) else v for k, v in r.items()}


def run(policy_path, baseline_paths, episodes=50, out="results_B.json"):
    ours = load_policy(str(policy_path))
    rows = []
    for path in baseline_paths:
        r = plain(evaluate(ours, load_policy(str(path)), "hard", episodes))      # official seeds: evaluate's default
        r.update(baseline=Path(path).name, baseline_path=str(path), score=score(r))
        print(f"{Path(path).name:28s}", fmt(r), f"| S_B {r['score']:.3f}", flush=True)
        rows.append(r)
    result = dict(
        policy=Path(policy_path).name, setting="hard", our_side="red", episodes_per_baseline=episodes,
        seed=EVAL_SEED, S_B=float(np.mean([r["score"] for r in rows])), baselines=rows,
        created=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    json.dump(result, open(out, "w"), indent=2)
    print(f"S_B = {result['S_B']:.4f} over {len(rows)} baseline(s) -> {out}", flush=True)
    return result


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {k: args.pop(args.index(k) + 1) for k in ("--episodes", "--out") if k in args}
    args = [a for a in args if not a.startswith("--")]
    run(args[0], args[1:], int(opts.get("--episodes", 50)), opts.get("--out", "results_B.json"))
