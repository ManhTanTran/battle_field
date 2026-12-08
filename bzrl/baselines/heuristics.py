"""Stronger scripted opponents for Subtask B practice. Evaluation only: never used for training.

Same interface as ``bots.py``: ``act(obs (N, 13, 13, 7)) -> actions (N,)``, local observation only.
Channels: 0 obstacle, 1 my_team, 2 my_team_hp, 3 enemy, 4 enemy_hp, 5 red_zone, 6 green_zone.
The observation is own-centric (blue is mirrored), so "forward" is always +x.

One configurable class ``Tactic`` covers the usual hand-written tactics of grid battles:
    focus      several agents hit the same weak enemy (the enemy with most of our agents next to it)
    phalanx    keep together: move towards the allies' centre, wait for allies before contact
    kite       hit while healthy, step back towards allies / green squares when wounded
    ambush     form a block and hold until the enemy is close, then focus fire
    flank      agents on the edges of the army swing outwards and forwards
    zone       optional (red_avoid, heal_hp): avoid red squares, heal on green when wounded

Measured 7/12: avoiding red squares or crowds costs tempo and makes a tactic weaker, so they are off
by default. Policies are compared as red against these tactics as blue, the Subtask B layout.
"""
import numpy as np

from bzrl.baselines.bots import ATTACK, MOVE

_dy, _dx = np.mgrid[-6:7, -6:7]
DX, DY = _dx.ravel().astype(np.float32), _dy.ravel().astype(np.float32)
DIST = np.hypot(DX, DY)
MX, MY = MOVE[:, 0], MOVE[:, 1]
CENTER = 6 * 13 + 6


def _box3(a):
    """Sum over the 3x3 neighbourhood of every cell. a: (n, 13, 13)."""
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    return sum(p[:, 1 + dy:14 + dy, 1 + dx:14 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))


class Tactic:
    def __init__(self, focus=1.0, cohesion=0.0, wait_allies=0, hold=0.0, retreat_hp=0.0,
                 heal_hp=0.0, flank=0.0, red_avoid=0.0, crowd=0.0, pick_weak=True, seed=0):
        self.focus, self.cohesion, self.wait_allies, self.hold = focus, cohesion, wait_allies, hold
        self.retreat_hp, self.heal_hp, self.flank, self.red_avoid = retreat_hp, heal_hp, flank, red_avoid
        self.crowd, self.pick_weak = crowd, pick_weak
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        obs = np.asarray(obs, np.float32)
        n, rng = len(obs), self.rng
        enemy = obs[..., 3] > 0
        ally = obs[..., 1] > 0
        ally[:, 6, 6] = False                                     # not myself
        my_hp = obs[:, 6, 6, 2]

        # ---- attack: weakest adjacent enemy, preferring enemies our agents already surround
        ey, ex = 6 + ATTACK[:, 1], 6 + ATTACK[:, 0]
        adj = enemy[:, ey, ex]
        helpers = _box3(ally.astype(np.float32))[:, ey, ex]        # allies next to that enemy
        tscore = np.where(adj, obs[:, ey, ex, 4] - 0.1 * self.focus * helpers, 9.0)
        target = (tscore + rng.random((n, 8)) * 1e-3).argmin(1)

        # ---- where to go
        e_flat, a_flat = enemy.reshape(n, -1), ally.reshape(n, -1)
        dist = np.where(e_flat, DIST, 99.0)
        nearest = dist.min(1)
        seen = nearest < 90
        # focus: walk to the weakest enemy among the close ones, not just the nearest
        ehp = obs[..., 4].reshape(n, -1)
        near_ok = e_flat & (dist <= nearest[:, None] + 1.5)
        pick = np.where(near_ok, ehp + 0.01 * dist, 99.0).argmin(1) if self.pick_weak else dist.argmin(1)
        gx = np.where(seen, DX[pick], 6.0)
        gy = np.where(seen, DY[pick], 0.0)
        na = a_flat.sum(1)
        cx = np.where(na > 0, (a_flat * DX).sum(1) / np.maximum(na, 1), 0.0)
        cy = np.where(na > 0, (a_flat * DY).sum(1) / np.maximum(na, 1), 0.0)
        if self.cohesion:
            c = self.cohesion
            gx, gy = (1 - c) * gx + c * cx, (1 - c) * gy + c * cy
        if self.flank:                                            # edge agents swing out
            gy = gy - self.flank * np.clip(cy, -3, 3) * (np.abs(cy) > 1.0)
            gx = gx + self.flank * 1.5 * (np.abs(cy) > 1.0)

        taken = (obs[..., 0] > 0) | ally | enemy
        blocked = taken[:, 6 + MY, 6 + MX]
        blocked[:, 6] = False
        red = obs[:, 6 + MY, 6 + MX, 5]
        green = obs[:, 6 + MY, 6 + MX, 6]
        # enemies that could hit me after the move (adjacent to the new cell), when I am alone there
        e_near = _box3(enemy.astype(np.float32))[:, 6 + MY, 6 + MX]
        a_near = _box3(ally.astype(np.float32))[:, 6 + MY, 6 + MX]
        cost = np.hypot(MX - gx[:, None], MY - gy[:, None])
        cost += blocked * 50 + self.red_avoid * red + rng.random((n, 13)) * 0.05
        cost += self.crowd * np.clip(e_near - a_near, 0, None)          # do not walk alone into a crowd
        act = cost.argmin(1)

        # wait for allies before contact (phalanx / ambush)
        if self.wait_allies:
            close_allies = (a_flat & (DIST <= 2.0)).sum(1)
            wait = seen & (nearest > 1.5) & (nearest <= 4.0) & (close_allies < self.wait_allies)
            act = np.where(wait, 6, act)
        if self.hold:
            act = np.where(seen & (nearest > 1.5) & (nearest <= self.hold), 6, act)

        # wounded: step back towards allies (kite) or heal on green when not in contact
        if self.retreat_hp or self.heal_hp:
            ex_m = np.where(seen, DX[dist.argmin(1)], 0.0)
            ey_m = np.where(seen, DY[dist.argmin(1)], 0.0)
            away = -np.hypot(MX - ex_m[:, None], MY - ey_m[:, None]) \
                + 0.5 * np.hypot(MX - cx[:, None], MY - cy[:, None])
            back = (away - 2.0 * green + blocked * 50 + self.red_avoid * red).argmin(1)
            if self.retreat_hp:
                act = np.where(seen & (my_hp < self.retreat_hp) & (nearest <= 3.0), back, act)
            if self.heal_hp:
                gflat = obs[..., 6].reshape(n, -1) > 0
                gd = np.where(gflat, DIST, 99.0)
                gj = gd.argmin(1)
                heal_cost = np.hypot(MX - DX[gj][:, None], MY - DY[gj][:, None]) + blocked * 50 + self.red_avoid * red
                go_heal = (my_hp < self.heal_hp) & (gd.min(1) < 90) & ~adj.any(1)
                on_green = obs[:, 6, 6, 6] > 0
                act = np.where(go_heal & ~on_green, heal_cost.argmin(1), act)
                act = np.where(go_heal & on_green & (nearest > 2.5), 6, act)

        attack = adj.any(1)
        if self.retreat_hp:                                       # kite: very low HP flees even in contact
            attack &= ~((my_hp < 0.5 * self.retreat_hp) & (adj.sum(1) >= 2))
        return np.where(attack, 13 + target, act)


PRESETS = {
    "focus":   dict(focus=1.0),
    "phalanx": dict(focus=1.0, cohesion=0.35, wait_allies=3),
    "kite":    dict(focus=1.0, retreat_hp=0.3),
    "ambush":  dict(focus=1.0, cohesion=0.5, wait_allies=4, hold=4.0),
    "flank":   dict(focus=1.0, cohesion=0.15, flank=1.0),
}


def make_heuristics(seed=0, names=None):
    return {k: Tactic(seed=seed, **v) for k, v in PRESETS.items() if names is None or k in names}
