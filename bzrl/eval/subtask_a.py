"""Subtask A table: each exported policy plays red against random and the base policy, official seeds.

    python -m bzrl.eval.subtask_a algo easy.pt hard.pt base.pt [--out results_A_algo.json]

Rows: easy->easy 20 episodes, hard->hard 50, easy->hard 50 (transfer). Evaluation only.
"""
import json
import sys

from bzrl.eval.official_eval import RandomPolicy, evaluate, fmt, load_policy
from bzrl.eval.subtask_b import plain

ROWS = (("easy", "easy", 20), ("hard", "hard", 50), ("easy", "hard", 50))


def run(algo, easy, hard, base, out=None):
    ours = dict(easy=load_policy(str(easy)), hard=load_policy(str(hard)))
    opponents = dict(random=RandomPolicy(seed=1), base=load_policy(str(base)))
    rows = []
    for trained, played, n in ROWS:
        for name, opponent in opponents.items():
            r = plain(evaluate(ours[trained], opponent, played, n))
            r.update(algo=algo, train=trained, eval=played, opponent=name)
            print(f"{algo} {trained}->{played} vs {name:6s}", fmt(r), flush=True)
            rows.append(r)
    json.dump(dict(algo=algo, results=rows), open(out or f"results_A_{algo}.json", "w"), indent=2)
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args.pop(args.index("--out") + 1) if "--out" in args else None
    run(*[a for a in args if not a.startswith("--")][:4], out=out)
