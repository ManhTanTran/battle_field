C = 6
OBST, ALLY, ALLY_HP, ENEMY, ENEMY_HP, RED, GREEN = range(7)

# dy là vòng ngoài, dx là vòng trong (đã xác nhận bằng kiểm tra thực tế)
MOVES   = [(dx, dy) for dy in range(-2, 3) for dx in range(-2, 3) if dx*dx + dy*dy <= 4]   # idx 6 = stay
ATTACKS = [(dx, dy) for dy in range(-1, 2) for dx in range(-1, 2) if (dx, dy) != (0, 0)]   # idx 13..20 (giả định)
MV = np.array(MOVES); STAY = 6
TX, TY = C + MV[:, 0], C + MV[:, 1]



class DefensiveHeuristicPolicy(Policy):
    """Heuristic CŨ (v2, phòng thủ): chỉ tiến khi quân mình >= odds*quân địch, nếu không thì lùi/tập hợp. Giữ lại để so sánh."""
    def __init__(self, low_hp=0.4, odds=0.8, seed=None):
        self.low_hp, self.odds = low_hp, odds
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        return np.array([self._act1(o) for o in obs], dtype=np.int64)

    def _move(self, o, goal, hurt):
        blocked = (o[TY, TX, OBST] > 0) | (o[TY, TX, ALLY] > 0) | (o[TY, TX, ENEMY] > 0)
        blocked[STAY] = False
        cost = np.hypot(TX - goal[0], TY - goal[1])
        if hurt:
            cost = cost + 3.0 * (o[TY, TX, RED] > 0)
        cost = cost + 1e3 * blocked + 1e-3 * self.rng.random(len(MV))
        return int(cost.argmin())

    def _act1(self, o):
        hp = o[C, C, ALLY_HP]
        hurt = hp < 0.99
        enemy, ally = o[..., ENEMY] > 0, o[..., ALLY] > 0
        on_green = o[C, C, GREEN] > 0 and o[C, C, RED] == 0
        gy, gx = np.nonzero((o[..., GREEN] > 0) & (o[..., RED] == 0))

        best, best_hp = None, 9.0
        for k, (dx, dy) in enumerate(ATTACKS):
            if enemy[C + dy, C + dx] and o[C + dy, C + dx, ENEMY_HP] < best_hp:
                best, best_hp = 13 + k, o[C + dy, C + dx, ENEMY_HP]

        if hp < self.low_hp and len(gy) > 0 and not on_green:
            i = np.hypot(gx - C, gy - C).argmin()
            return self._move(o, (gx[i], gy[i]), hurt=True)
        if best is not None:
            return best

        n_en = enemy.sum()
        if n_en > 0:
            ey, ex = np.nonzero(enemy)
            i = np.hypot(ex - C, ey - C).argmin()
            n_ally = ally.sum()
            if n_ally >= self.odds * n_en:
                return self._move(o, (ex[i], ey[i]), hurt)
            ay, ax = np.nonzero(ally)
            if n_ally > 1:
                return self._move(o, (ax.mean() - 1, ay.mean()), hurt)
            return self._move(o, (C - 6, C), hurt)
        if hurt and on_green:
            return STAY
        return self._move(o, (C + 10, C), hurt)