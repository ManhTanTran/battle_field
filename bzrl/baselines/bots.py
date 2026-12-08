"""Scripted opponents used to measure policies. Same interface as the course ``Policy`` class:
``act(obs (N, 13, 13, 7)) -> actions (N,)``. They use only the local observation.
"""
import numpy as np

# actions 0..12 move by (dx, dy), actions 13..20 attack the neighbour at (dx, dy)
MOVE = np.array([(0, -2), (-1, -1), (0, -1), (1, -1), (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0),
                 (-1, 1), (0, 1), (1, 1), (0, 2)])
ATTACK = np.array([(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)])
_dy, _dx = np.mgrid[-6:7, -6:7]
_DIST = np.hypot(_dx, _dy).ravel()


class Bot:
    """Attack the weakest adjacent enemy, otherwise walk towards the nearest visible enemy.

    hold     stay still while the nearest enemy is within this distance (wait for it to come)
    retreat  walk away from enemies when own health is below this fraction
    """

    def __init__(self, hold=0.0, retreat=0.0, seed=0):
        self.hold, self.retreat, self.rng = hold, retreat, np.random.default_rng(seed)

    def act(self, obs):
        n, rng = len(obs), self.rng
        enemy = obs[..., 3] > 0
        near_enemy = enemy[:, 6 + ATTACK[:, 1], 6 + ATTACK[:, 0]]
        health = np.where(near_enemy, obs[:, 6 + ATTACK[:, 1], 6 + ATTACK[:, 0], 4], 9.0)
        target = (health + rng.random((n, 8)) * 1e-3).argmin(1)

        dist = np.where(enemy.reshape(n, -1), _DIST, 99.0)
        j, nearest = dist.argmin(1), dist.min(1)
        seen = nearest < 90
        tx = np.where(seen, _dx.ravel()[j], 6)                          # nobody in view: go forward
        ty = np.where(seen, _dy.ravel()[j], rng.integers(-3, 4, n))
        taken = (obs[..., 0] > 0) | (obs[..., 1] > 0) | enemy
        blocked = taken[:, 6 + MOVE[:, 1], 6 + MOVE[:, 0]]
        blocked[:, 6] = False                                           # staying is always possible
        away = np.hypot(MOVE[:, 0] - tx[:, None], MOVE[:, 1] - ty[:, None])
        act = (away + blocked * 50 + rng.random((n, 13)) * 0.05).argmin(1)
        act = np.where(seen & (nearest <= self.hold), 6, act)
        act = np.where(near_enemy.any(1), 13 + target, act)
        if self.retreat:
            flee = (obs[:, 6, 6, 2] < self.retreat) & seen
            act = np.where(flee, (-away + blocked * 50).argmin(1), act)
        return act


class RandomBot:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        return self.rng.integers(0, 21, len(obs))


def make_bots(seed=0):
    """The fixed set of opponents every policy is measured against."""
    return {"random": RandomBot(seed), "rush": Bot(seed=seed), "hold3": Bot(hold=3, seed=seed),
            "retreat": Bot(retreat=0.3, seed=seed)}
