"""Choose between the final policy of a training stage and its weight average, with the scripted bots only.

    python src/select_ckpt.py vdn_hard.pt hard [matches]

Both candidates play rush, hold3 and retreat as red and as blue (``matches`` each, the bots' own seeds, not the
official evaluation seeds). The one with the higher mean win rate is written to the given path; ties keep the final
policy, which is also kept as <name>_final.pt. The staff base policy is not used here.
"""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bots import make_bots
from measure import SEED, play
from official_eval import load_policy

BOTS = ("rush", "hold3", "retreat")


def bot_score(policy, setting, n, seed=SEED):
    """Mean win rate (%) against the three bots, playing red and blue."""
    bots = make_bots(seed=1)
    wins = {}
    for name in BOTS:
        wins[name] = (play(policy, bots[name], setting, n, seed)["win"], play(bots[name], policy, setting, n, seed)["loss"])
    return 100 * float(np.mean([w for pair in wins.values() for w in pair])), {k: [100 * float(w) for w in v] for k, v in wins.items()}


def choose(path, setting, n=20):
    final, average = path[:-3] + "_final.pt", path[:-3] + "_avg.pt"
    if not os.path.exists(average):
        print("no weight average next to", path, "- keeping the final policy", flush=True)
        return "final"
    shutil.copy(path, final)
    scores = {}
    for name, candidate in (("final", final), ("average", average)):
        scores[name], detail = bot_score(load_policy(candidate), setting, n)
        print(f"[{setting}] {path} {name:7s}: mean win vs bots {scores[name]:5.1f}% | red/blue " +
              " ".join(f"{k} {r:.0f}/{b:.0f}" for k, (r, b) in detail.items()), flush=True)
    chosen = "average" if scores["average"] > scores["final"] else "final"
    shutil.copy(average if chosen == "average" else final, path)
    json.dump(dict(policy=path, setting=setting, matches_per_side=n, scores=scores, chosen=chosen),
              open(path[:-3] + "_select.json", "w"), indent=2)
    print(f"{path} <- {chosen}", flush=True)
    return chosen


if __name__ == "__main__":
    choose(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20)
