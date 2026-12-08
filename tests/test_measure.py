"""The fast measurement must give exactly the numbers of the official ``evaluate``."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bzrl.baselines.bots import Bot
from bzrl.eval.measure import play
from bzrl.eval.official_eval import evaluate


class Repeatable:
    """A bot whose action depends only on what its own team sees, so both evaluations can replay it."""

    def __init__(self, **kw):
        self.kw = kw

    def act(self, obs):
        return np.concatenate([Bot(seed=int(team.sum() * 10) % 99991, **self.kw).act(team)
                               for team in obs.reshape(-1, 81, 13, 13, 7)])


ok = True
for setting in ("easy", "hard"):
    for red, blue in (({}, dict(hold=3)), (dict(retreat=0.3), {})):
        a = evaluate(Repeatable(**red), Repeatable(**blue), setting, n_episodes=4, seed=500)
        b = play(Repeatable(**red), Repeatable(**blue), setting, n=4, seed=500)
        same = all(a[k] == b[k] or np.isclose(a[k], b[k]) for k in a if k != "setting")
        ok &= same
        print("same" if same else "DIFFERENT", setting, red, "vs", blue, f"win {a['win']:.2f} kill {a['kill_pct']:.1f}%")
        if not same:
            print("  official", a, "\n  fast    ", b)
sys.exit(not ok)
