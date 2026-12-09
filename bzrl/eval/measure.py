"""Measure a policy against the scripted bots, playing both red and blue.

    python -m bzrl.eval.measure policy.pt [matches] [easy|hard]     measure one exported policy
    python -m bzrl.eval.measure bots      [matches] [easy|hard]     measure the bots against each other

Uses its own seeds, not the official evaluation seeds. The staff base policy is not used here, so
this score can guide development without the base policy influencing training.
"""
import os
import sys
import time

import numpy as np

from bzrl.baselines.bots import make_bots
from bzrl.env.fast_env import N, FastEnv, assemble

SEED = 70_000_000                                   # official evaluation uses 20_261_216 and up


def play(red, blue, setting="hard", n=40, seed=SEED, max_cycles=500, *, perspective="red"):
    """Run ``n`` matches and report results for the requested side (red by default)."""
    if perspective not in ("red", "blue"):
        raise ValueError("perspective must be 'red' or 'blue'")
    other = "blue" if perspective == "red" else "red"
    envs = [FastEnv(setting, max_cycles=max_cycles) for _ in range(n)]
    for k, e in enumerate(envs):
        e.reset(seed=seed + k)
    view = np.zeros((n, 2, N, 13, 13, 5), np.float32)
    zone = np.zeros((n, 2, N, 13, 13, 2), np.float32)
    alive = np.zeros((n, 2, N), bool)
    live = list(range(n))
    while live:
        for i in live:
            envs[i].observe(view[i], zone[i], alive[i])
        obs = assemble(view[live], zone[live])
        acts = [np.asarray(p.act(obs[:, t].reshape(-1, 13, 13, 7))).reshape(-1, N)
                for t, p in enumerate((red, blue))]
        live = [i for i, a, b in zip(live, *acts) if not envs[i].step((a, b))[2]]
    s = [e.stats() for e in envs]
    kills, deaths = sum(x["red_kills"] for x in s), sum(x["red_deaths"] for x in s)
    if perspective == "blue":
        kills, deaths = deaths, kills
    return dict(setting=setting, episodes=n,
                win=np.mean([x["winner"] == perspective for x in s]),
                draw=np.mean([x["winner"] == "draw" for x in s]),
                loss=np.mean([x["winner"] == other for x in s]),
                kill_pct=100 * kills / (N * n), death_pct=100 * deaths / (N * n),
                kd_ratio=kills / max(1, deaths), mean_len=np.mean([x["frames"] for x in s]))


def scoreboard(policy, setting="hard", n=40, seed=SEED, name="policy"):
    """Play every bot as red and as blue and print the result from the policy's side."""
    rows = {}
    for bot_name, bot in make_bots(seed=1).items():
        r = play(policy, bot, setting, n, seed)
        b = play(bot, policy, setting, n, seed)
        rows[bot_name] = dict(red_win=r["win"], blue_win=b["loss"], red=r, blue=b)
        print(f"[{setting}] {name:8s} vs {bot_name:8s}"
              f" | as red: win {100 * r['win']:5.1f}% kill {r['kill_pct']:5.1f}% death {r['death_pct']:5.1f}%"
              f" | as blue: win {100 * b['loss']:5.1f}% kill {b['death_pct']:5.1f}% death {b['kill_pct']:5.1f}%"
              f" | length {r['mean_len']:.0f}/{b['mean_len']:.0f}", flush=True)
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "bots"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    setting = sys.argv[3] if len(sys.argv) > 3 else "hard"
    t0 = time.time()
    if what == "bots":
        for name, bot in make_bots(seed=2).items():
            scoreboard(bot, setting, n, name=name)
    else:
        from bzrl.eval.official_eval import load_policy
        scoreboard(load_policy(what), setting, n)
    print(f"{time.time() - t0:.0f} s")
