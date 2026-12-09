C = 6
OBST, ALLY, ALLY_HP, ENEMY, ENEMY_HP, RED, GREEN = range(7)

# dy là vòng ngoài, dx là vòng trong (đã xác nhận bằng kiểm tra thực tế)
MOVES   = [(dx, dy) for dy in range(-2, 3) for dx in range(-2, 3) if dx*dx + dy*dy <= 4]   # idx 6 = stay
ATTACKS = [(dx, dy) for dy in range(-1, 2) for dx in range(-1, 2) if (dx, dy) != (0, 0)]   # idx 13..20 (giả định)
MV = np.array(MOVES); STAY = 6
TX, TY = C + MV[:, 0], C + MV[:, 1]


class HeuristicPolicy(Policy):
    """HEURISTIC TẤN CÔNG (v3) - luật đơn giản, dễ để Q-network bắt chước / học đánh bại:
         1. Có địch sát cạnh        -> ĐÁNH NGAY (focus-fire: địch ít máu nhất).
         2. Máu rất thấp (< low_hp), không có địch trong tầm 3 ô, có ô xanh nhìn thấy -> rút về hồi máu.
         3. Thấy địch (xa hơn)      -> LAO THẲNG vào địch gần nhất (không đếm quân, không lùi, không dồn nhóm).
         4. Không thấy địch         -> đứng yên hồi máu nếu đang ở ô xanh và máu < heal_until, ngược lại tiến về phía trước.
       So với bản cũ (DefensiveHeuristicPolicy): bỏ luật 'chỉ tiến khi quân mình >= odds * quân địch', bỏ lùi về
       tập hợp / lùi về phía sau, và ngưỡng rút lui hạ từ 0.4 xuống 0.2 -> hành vi hung hãn, nhất quán, dễ học."""
    def __init__(self, low_hp=0.2, heal_until=0.5, seed=None):
        self.low_hp, self.heal_until = low_hp, heal_until
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        return np.array([self._act1(o) for o in obs], dtype=np.int64)

    def _move(self, o, goal, hurt):
        blocked = (o[TY, TX, OBST] > 0) | (o[TY, TX, ALLY] > 0) | (o[TY, TX, ENEMY] > 0)
        blocked[STAY] = False
        cost = np.hypot(TX - goal[0], TY - goal[1])
        if hurt:                                   # máu yếu thì tránh ô đỏ (không hồi máu)
            cost = cost + 3.0 * (o[TY, TX, RED] > 0)
        cost = cost + 1e3 * blocked + 1e-3 * self.rng.random(len(MV))
        return int(cost.argmin())

    def _act1(self, o):
        hp = o[C, C, ALLY_HP]
        hurt = hp < 0.99
        enemy = o[..., ENEMY] > 0
        on_green = o[C, C, GREEN] > 0 and o[C, C, RED] == 0

        # 1) có địch kề -> đánh, ưu tiên kẻ ít máu nhất
        best, best_hp = None, 9.0
        for k, (dx, dy) in enumerate(ATTACKS):
            if enemy[C + dy, C + dx] and o[C + dy, C + dx, ENEMY_HP] < best_hp:
                best, best_hp = 13 + k, o[C + dy, C + dx, ENEMY_HP]
        if best is not None:
            return best

        ey, ex = np.nonzero(enemy)
        # 2) máu cực thấp và địch chưa sát -> rút về ô xanh gần nhất
        if hp < self.low_hp and not on_green:
            gy, gx = np.nonzero((o[..., GREEN] > 0) & (o[..., RED] == 0))
            if len(gy) > 0 and (len(ey) == 0 or np.hypot(ex - C, ey - C).min() > 3.0):
                i = np.hypot(gx - C, gy - C).argmin()
                return self._move(o, (gx[i], gy[i]), hurt=True)

        # 3) thấy địch -> lao vào địch gần nhất (hòa: ít máu hơn)
        if len(ey) > 0:
            d = np.hypot(ex - C, ey - C) + 0.5 * o[ey, ex, ENEMY_HP]
            i = d.argmin()
            return self._move(o, (ex[i], ey[i]), hurt)

        # 4) không thấy địch
        if on_green and hp < self.heal_until:
            return STAY
        return self._move(o, (C + 10, C), hurt)
