"""Hai heuristic dùng làm đối thủ trong thí nghiệm QMIX."""

import numpy as np

from bzrl.baselines.bots import ATTACK, MOVE

CENTER = 6
STAY = 6
OBST, ALLY, ALLY_HP, ENEMY, ENEMY_HP, RED, GREEN = range(7)
TX, TY = CENTER + MOVE[:, 0], CENTER + MOVE[:, 1]


class _ArenaPolicy:
    def act(self, obs):
        """Trả về một hành động cho mỗi ô quân, bỏ qua quân đã chết."""
        actions = np.full(len(obs), STAY, dtype=np.int64)
        alive = np.any(obs, axis=(1, 2, 3))
        actions[alive] = [self._act_one(view) for view in obs[alive]]
        return actions

    def _move(self, obs, goal, hurt):
        blocked = (obs[TY, TX, OBST] > 0) | (obs[TY, TX, ALLY] > 0) | (obs[TY, TX, ENEMY] > 0)
        blocked[STAY] = False
        cost = np.hypot(TX - goal[0], TY - goal[1])
        if hurt:
            cost = cost + 3.0 * (obs[TY, TX, RED] > 0)
        cost = cost + 1e3 * blocked + 1e-3 * self.rng.random(len(MOVE))
        return int(cost.argmin())

    def _attack(self, obs, enemy):
        best, best_hp = None, 9.0
        for action, (dx, dy) in enumerate(ATTACK, start=len(MOVE)):
            y, x = CENTER + dy, CENTER + dx
            if enemy[y, x] and obs[y, x, ENEMY_HP] < best_hp:
                best, best_hp = action, obs[y, x, ENEMY_HP]
        return best


class HeuristicPolicy(_ArenaPolicy):
    """Ưu tiên đánh địch kề yếu nhất, rồi tiến hoặc rút về ô hồi máu."""

    def __init__(self, low_hp=0.2, heal_until=0.5, seed=None):
        self.low_hp, self.heal_until = low_hp, heal_until
        self.rng = np.random.default_rng(seed)

    def _act_one(self, obs):
        hp = obs[CENTER, CENTER, ALLY_HP]
        hurt = hp < 0.99
        enemy = obs[..., ENEMY] > 0
        green = (obs[..., GREEN] > 0) & (obs[..., RED] == 0)
        on_green = green[CENTER, CENTER]

        attack = self._attack(obs, enemy)
        if attack is not None:
            return attack

        ey, ex = np.nonzero(enemy)
        distance = np.hypot(ex - CENTER, ey - CENTER)
        if hp < self.low_hp and not on_green and (len(ey) == 0 or distance.min() > 3.0):
            gy, gx = np.nonzero(green)
            if len(gy) > 0:
                nearest = np.hypot(gx - CENTER, gy - CENTER).argmin()
                return self._move(obs, (gx[nearest], gy[nearest]), hurt=True)

        if len(ey) > 0:
            target = (distance + 0.5 * obs[ey, ex, ENEMY_HP]).argmin()
            return self._move(obs, (ex[target], ey[target]), hurt)

        if on_green and hp < self.heal_until:
            return STAY
        return self._move(obs, (CENTER + 10, CENTER), hurt)


class DefensiveHeuristicPolicy(_ArenaPolicy):
    """Rút lui khi ít máu, chỉ tiến khi đủ quân nếu địch còn ở xa."""

    def __init__(self, low_hp=0.4, odds=0.8, seed=None):
        self.low_hp, self.odds = low_hp, odds
        self.rng = np.random.default_rng(seed)

    def _act_one(self, obs):
        hp = obs[CENTER, CENTER, ALLY_HP]
        hurt = hp < 0.99
        enemy, ally = obs[..., ENEMY] > 0, obs[..., ALLY] > 0
        green = (obs[..., GREEN] > 0) & (obs[..., RED] == 0)
        on_green = green[CENTER, CENTER]

        if hp < self.low_hp and not on_green:
            gy, gx = np.nonzero(green)
            if len(gy) > 0:
                nearest = np.hypot(gx - CENTER, gy - CENTER).argmin()
                return self._move(obs, (gx[nearest], gy[nearest]), hurt=True)

        attack = self._attack(obs, enemy)
        if attack is not None:
            return attack

        n_enemies = enemy.sum()
        if n_enemies > 0:
            n_allies = ally.sum()
            if n_allies >= self.odds * n_enemies:
                ey, ex = np.nonzero(enemy)
                nearest = np.hypot(ex - CENTER, ey - CENTER).argmin()
                return self._move(obs, (ex[nearest], ey[nearest]), hurt)
            if n_allies > 1:
                ay, ax = np.nonzero(ally)
                return self._move(obs, (ax.mean() - 1, ay.mean()), hurt)
            return self._move(obs, (CENTER - 6, CENTER), hurt)

        if hurt and on_green:
            return STAY
        return self._move(obs, (CENTER + 10, CENTER), hurt)
