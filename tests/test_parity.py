"""Check that FastEnv gives exactly what the official battle_zones environment gives.

    python tests/test_parity.py [matches_per_setting]

Both environments start from the same seed and receive the same actions. Every step compares
rewards, observations of living agents, who died and who won. Also measures the speed of each.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import battle_zones as bz
from bzrl.env.fast_env import N, FastEnv, VecEnv, assemble

RED = [f"red_{i}" for i in range(N)]
BLUE = [f"blue_{i}" for i in range(N)]
ATT = np.array([(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)])


_y, _x = np.mgrid[-6:7, -6:7]
DIST = (_x ** 2 + _y ** 2).ravel()
MOVE = np.array([(0, -2), (-1, -1), (0, -1), (1, -1), (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0),
                 (-1, 1), (0, 1), (1, 1), (0, 2)])


def fight(obs, rng):
    """Simple aggressive actions, so that matches contain many attacks, kills and deaths."""
    n = len(obs)
    adjacent = obs[:, 6 + ATT[:, 1], 6 + ATT[:, 0], 3] > 0
    act = rng.integers(0, 13, n)                       # random move
    forward = rng.random(n) < 0.7
    act[forward] = 8                                   # two cells towards the enemy side
    seen = (obs[..., 3] > 0).reshape(n, -1)
    dist = np.where(seen, DIST, 99)
    chase = seen.any(1) & (rng.random(n) < 0.9)
    dy, dx = np.divmod(dist.argmin(1), 13)
    step = (MOVE[None] - np.stack([dx - 6, dy - 6], 1)[:, None]) ** 2
    act[chase] = step.sum(-1).argmin(1)[chase]         # towards the nearest enemy
    hit = adjacent.any(1)
    act[hit] = 13 + adjacent[hit].argmax(1)
    return act


def official_obs(d):
    return (np.stack([d.get(a, np.zeros((13, 13, 7), np.float32)) for a in RED]),
            np.stack([d.get(a, np.zeros((13, 13, 7), np.float32)) for a in BLUE]))


def compare(setting, seed, steps):
    """Seeds 0, 3, 6...: both teams attack. 1, 4...: blue stands still. 2, 5...: red stands still.

    A team that stands still is wiped out, which checks how a match ends by elimination.
    """
    off = bz.parallel_env(setting)
    fast = FastEnv(setting)
    obs, _ = off.reset(seed=seed)
    fast.reset(seed=seed)
    rng = np.random.default_rng(seed)
    view, zone = np.zeros((2, N, 13, 13, 5), np.float32), np.zeros((2, N, 13, 13, 2), np.float32)
    alive = np.zeros((2, N), bool)
    fast.observe(view, zone, alive)
    for t in range(steps):
        mine = assemble(view, zone)
        theirs = official_obs(obs)
        for team, names in enumerate((RED, BLUE)):
            live = np.array([a in off.agents for a in names])
            assert np.array_equal(live, alive[team]), f"{setting} seed {seed} step {t}: living agents differ"
            assert np.allclose(mine[team][live], theirs[team][live], atol=1e-6), \
                f"{setting} seed {seed} step {t}: observations differ (team {team})"
        acts = np.stack([fight(mine[0], rng), fight(mine[1], rng)])
        if seed % 3:
            acts[1 if seed % 3 == 1 else 0] = 6        # stand still
        before = set(off.agents)
        d = {a: int(acts[0][i]) for i, a in enumerate(RED) if a in before}
        d.update({a: int(acts[1][i]) for i, a in enumerate(BLUE) if a in before})
        obs, rew, *_ = off.step(d)
        r, died, done, _ = fast.step(acts)
        r_off = np.stack([[rew.get(a, 0.0) for a in RED], [rew.get(a, 0.0) for a in BLUE]])
        assert np.allclose(r, r_off, atol=1e-5), f"{setting} seed {seed} step {t}: rewards differ"
        if done:
            assert not off.agents, f"{setting} seed {seed} step {t}: official match not finished"
            s = off.get_stats()
            assert (s["red_alive"], s["blue_alive"], s["winner"], s["frames"]) == \
                   (fast.stats()["red_alive"], fast.stats()["blue_alive"], fast.stats()["winner"], fast.stats()["frames"])
            return t + 1, s
        assert off.agents, f"{setting} seed {seed} step {t}: official match finished early"
        fast.observe(view, zone, alive)
    raise AssertionError("match did not finish")


def speed():
    rng = np.random.default_rng(0)
    off = bz.parallel_env("hard")
    off.reset(seed=1)
    t0, n = time.time(), 0
    while time.time() - t0 < 5:
        off.step({a: int(rng.integers(21)) for a in off.agents})
        n += 1
        if not off.agents:
            off.reset()
    a = n / (time.time() - t0)
    vec = VecEnv(16)
    vec.reset()
    t0, n = time.time(), 0
    while time.time() - t0 < 5:
        vec.step(rng.integers(0, 21, (16, 2, N)))
        n += 16
    b = n / (time.time() - t0)
    print(f"speed, one core: official {a:.0f} steps/s | fast {b:.0f} steps/s | {b / a:.1f}x")


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    failed = eliminated = 0
    for setting in ("easy", "hard"):
        for seed in range(k):
            try:
                steps, s = compare(setting, seed, 600)
            except Exception as e:                     # keep going: one run should show every problem
                failed += 1
                print(f"FAILED {setting} seed {seed}: {type(e).__name__}: {e}", flush=True)
                continue
            eliminated += min(s["red_alive"], s["blue_alive"]) == 0
            print(f"ok {setting} seed {seed}: {steps} steps, winner {s['winner']}, "
                  f"red alive {s['red_alive']}, blue alive {s['blue_alive']}", flush=True)
    print(f"RESULT: {2 * k - failed}/{2 * k} matches identical, {eliminated} ended by elimination")
    speed()
    sys.exit(failed > 0)
