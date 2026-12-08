"""Proxy tournament for Subtask B: every candidate plays red against a set of opponents on Hard.

    python -m bzrl.eval.tournament                              # default candidates: models/*/hard*.pt
    python -m bzrl.eval.tournament a.pt b.pt --n 50 --base base_policy_hard.pt --out giai_dau.json
    python -m bzrl.eval.tournament --quick                           # 6 matches per pair, smoke test
    python -m bzrl.eval.tournament models/v01_mappo/hard.pt models/v02_vdn/hard.pt --heuristics-only

Opponents: the old bots (rush, hold3, retreat), the stronger heuristics of ``heuristics.py``
(focus, phalanx, kite, ambush, flank), every other candidate, and the base policy if ``--base``
is given. Each pair is scored with the Subtask B formula
    S = 0.8 (W + 0.5 D) + 0.2 (kill% - death% + 100) / 200
and every candidate gets its mean S and its worst S (hardest opponent).

Evaluation only: nothing here trains or changes a policy. Uses its own seeds (74_000_000 and up),
not the official evaluation seeds.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from bzrl.baselines.bots import make_bots
from bzrl.baselines.heuristics import make_heuristics
from bzrl.eval.measure import play

SEED = 74_000_000
DEFAULT = os.path.join(HERE, "..", "..", "models", "*", "hard*.pt")


def score(r):
    return 0.8 * (r["win"] + 0.5 * r["draw"]) + 0.2 * (r["kill_pct"] - r["death_pct"] + 100) / 200


def name_of(path):
    return f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)[:-3]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates", nargs="*", help=".pt files (default: models/*/hard*.pt)")
    ap.add_argument("--n", type=int, default=50, help="matches per pair (Subtask B uses 50)")
    ap.add_argument("--base", help="path of base_policy_hard.pt (optional, evaluation only)")
    ap.add_argument("--no-cross", action="store_true", help="do not play candidates against each other")
    ap.add_argument("--heuristics-only", action="store_true",
                    help="opponents are only the 5 heuristics (no old bots, no other candidates, no base)")
    ap.add_argument("--vs", nargs="+", help="opponents are only these .pt files (no bots, no cross, no base)")
    ap.add_argument("--quick", action="store_true", help="6 matches per pair")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="giai_dau.json")
    a = ap.parse_args()
    n = 6 if a.quick else a.n

    import io
    import torch
    from bzrl.eval.official_eval import DEVICE, TorchPolicy

    def load_policy(path):          # read bytes first: torch.jit.load fails on non-ASCII Windows paths
        with open(path, "rb") as f:
            return TorchPolicy(torch.jit.load(io.BytesIO(f.read()), map_location=DEVICE))
    paths = a.candidates or sorted(glob.glob(DEFAULT))
    if not paths:
        sys.exit("no candidate .pt found")
    cands = {name_of(p): load_policy(p) for p in paths}
    opps = {} if (a.heuristics_only or a.vs) else dict(make_bots(seed=1))
    opps.pop("random", None)
    if a.vs:
        opps.update({name_of(p): load_policy(p) for p in a.vs})
        a.no_cross, a.base = True, None
    else:
        opps.update(make_heuristics(seed=2))
    if a.heuristics_only:
        a.no_cross, a.base = True, None
    if a.base:
        opps["base"] = load_policy(a.base)
    print(f"{len(cands)} candidates x {len(opps) + (0 if a.no_cross else len(cands) - 1)} opponents,"
          f" {n} matches each, hard, candidate plays red", flush=True)

    t0, table = time.time(), {}
    for cn, cp in cands.items():
        rows = {}
        field = dict(opps)
        if not a.no_cross:
            field.update({on: op for on, op in cands.items() if on != cn})
        for on, op in field.items():
            r = play(cp, op, "hard", n, seed=a.seed)
            r = {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in r.items()}
            r["score"] = score(r)
            rows[on] = r
            print(f"  {cn:28s} vs {on:28s} win {100 * r['win']:5.1f}% draw {100 * r['draw']:5.1f}%"
                  f" kill {r['kill_pct']:5.1f}% death {r['death_pct']:5.1f}% S {r['score']:.3f}"
                  f"  [{time.time() - t0:.0f}s]", flush=True)
        s = {k: v["score"] for k, v in rows.items()}
        worst = min(s, key=s.get)
        table[cn] = dict(mean_S=float(np.mean(list(s.values()))), min_S=s[worst], worst=worst,
                         mean_S_heuristics=float(np.mean([s[k] for k in make_heuristics() if k in s] or [np.nan])), rows=rows)

    print("\nRanking (mean S over all opponents; min S = hardest opponent)")
    print(f"{'candidate':28s} {'mean S':>7s} {'heur S':>7s} {'min S':>7s}  hardest")
    for cn, v in sorted(table.items(), key=lambda kv: -kv[1]["mean_S"]):
        print(f"{cn:28s} {v['mean_S']:7.3f} {v['mean_S_heuristics']:7.3f} {v['min_S']:7.3f}  {v['worst']}")
    json.dump(dict(matches_per_pair=n, seed=a.seed, setting="hard", candidate_side="red",
                   opponents=list(opps), candidates=table), open(a.out, "w"), indent=2)
    print(f"saved {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
