"""Heuristic Lanchester chỉ dùng quan sát cục bộ và dành cho đánh giá."""

import numpy as np

from bzrl.baselines.bots import ATTACK, MOVE

DY, DX = np.mgrid[-6:7, -6:7].reshape(2, -1)
DISTANCE = np.hypot(DX, DY).astype(np.float32)
MOVE_X, MOVE_Y = MOVE.T
ATTACK_X, ATTACK_Y = ATTACK.T
CENTER = 6 * 13 + 6


class Lanchester:
    def __init__(self, r=4, k=1.2, hp_weight=0.0, seed=0):
        self.r = r
        self.k = k
        self.hp_weight = hp_weight
        self.rng = np.random.default_rng(seed)
        self.local_cells = np.flatnonzero(DISTANCE <= r)
        self.allies_x = DX[self.local_cells].astype(np.float32)
        self.allies_y = DY[self.local_cells].astype(np.float32)

    def act(self, obs):
        n = len(obs)
        actions = np.full(n, 6, dtype=np.int64)
        # Các slot đã chết có quan sát toàn số 0.
        alive = obs[:, 6, 6, 1] > 0
        cells = obs[alive].reshape(-1, 169, 7)
        if not len(cells):
            return actions

        allies = cells[..., 1] > 0
        enemies = cells[..., 3] > 0
        local_allies = allies[:, self.local_cells]
        local_enemies = enemies[:, self.local_cells]
        ally_count = local_allies.sum(axis=1)
        enemy_count = local_enemies.sum(axis=1)
        if self.hp_weight:
            ally_hp = (cells[:, self.local_cells, 2] * local_allies).sum(axis=1)
            enemy_hp = (cells[:, self.local_cells, 4] * local_enemies).sum(axis=1)
            a = (1 - self.hp_weight) * ally_count + self.hp_weight * ally_hp
            e = (1 - self.hp_weight) * enemy_count + self.hp_weight * enemy_hp
        else:
            a, e = ally_count, enemy_count
        engage = a ** 2 >= self.k * e ** 2

        distance = np.where(enemies, DISTANCE, np.inf)
        nearest = distance.argmin(axis=1)
        sees_enemy = enemies.any(axis=1)
        target_x = np.where(sees_enemy, DX[nearest], 6)
        target_y = np.where(sees_enemy, DY[nearest], 0)
        # Loại bản thân khỏi mẫu số khi tìm trọng tâm đồng đội.
        others = np.maximum(ally_count - allies[:, CENTER], 1)
        ally_x = (local_allies * self.allies_x).sum(axis=1) / others
        ally_y = (local_allies * self.allies_y).sum(axis=1) / others

        enemy_dist = np.hypot(MOVE_X - target_x[:, None], MOVE_Y - target_y[:, None])
        ally_dist = np.hypot(MOVE_X - ally_x[:, None], MOVE_Y - ally_y[:, None])
        cost = np.where(engage[:, None], enemy_dist, 0.75 * ally_dist - enemy_dist)
        taken = (cells[..., 0] > 0) | allies | enemies
        blocked = taken[:, CENTER + 13 * MOVE_Y + MOVE_X]
        blocked[:, 6] = False
        move = np.where(blocked, np.inf, cost + self.rng.random(cost.shape) * 1e-6).argmin(axis=1)

        attack_cells = CENTER + 13 * ATTACK_Y + ATTACK_X
        adjacent = enemies[:, attack_cells]
        health = np.where(adjacent, cells[:, attack_cells, 4], np.inf)
        weakest = adjacent & (health == health.min(axis=1, keepdims=True))
        target = np.where(weakest, self.rng.random(weakest.shape), -1).argmax(axis=1)
        actions[alive] = np.where(engage & adjacent.any(axis=1), 13 + target, move)
        return actions


PRESETS = {
    "lanchester_cautious": dict(r=5, k=1.6, hp_weight=0.5),
    "lanchester_balanced": dict(r=4, k=1.2, hp_weight=0.0),
    "lanchester_aggressive": dict(r=3, k=1.05, hp_weight=0.0),
}


def make_lanchester(seed=0):
    return {name: Lanchester(seed=seed, **params) for name, params in PRESETS.items()}
