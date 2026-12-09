import unittest

import numpy as np


class ArenaHeuristicTests(unittest.TestCase):
    def test_attack_and_defense_keep_their_original_priorities(self):
        from bzrl.baselines.Heuristic_attack import HeuristicPolicy
        from bzrl.baselines.Heuristic_defend import DefensiveHeuristicPolicy

        obs = np.zeros((4, 13, 13, 7), dtype=np.float32)
        obs[[0, 1, 3], 6, 6, 1:3] = (1, 1)
        obs[:2, 6, 7, 3:5] = (1, 0.2)  # Địch bên phải ít máu hơn.
        obs[:2, 5, 6, 3:5] = (1, 0.7)
        obs[1, 6, 6, 2] = 0.1
        obs[1, 6, 4, 6] = 1  # Có ô hồi máu bên trái.
        obs[3, 6, 10, 3:5] = (1, 1)
        obs[3, 7, 11, 3:5] = (1, 1)  # Hai địch ở xa, chỉ có một quân mình.

        np.testing.assert_array_equal(HeuristicPolicy(seed=11).act(obs), [17, 17, 6, 8])
        np.testing.assert_array_equal(DefensiveHeuristicPolicy(seed=22).act(obs), [17, 4, 6, 4])
