import unittest

import numpy as np

from bzrl.baselines.lanchester import Lanchester, make_lanchester


class LanchesterTests(unittest.TestCase):
    def test_shape_range_and_no_enemy(self):
        obs = np.zeros((4, 13, 13, 7), dtype=np.float32)
        obs[:3, 6, 6, 1:3] = 1
        for policy in make_lanchester(seed=5).values():
            actions = policy.act(obs)
            self.assertEqual(actions.shape, (4,))
            self.assertTrue(((0 <= actions) & (actions <= 20)).all())
            np.testing.assert_array_equal(actions, [8, 8, 8, 6])
            self.assertEqual(policy.act(obs[:0]).shape, (0,))

    def test_strength_threshold_and_weakest_enemy(self):
        obs = np.zeros((2, 13, 13, 7), dtype=np.float32)
        obs[:, 6, 6, 1:3] = 1
        obs[:, 6, 7, 3:5] = (1, 0.2)
        obs[0, 5, 7, 3:5] = (1, 0.8)
        obs[0, 5:8, 8, 1:3] = 1
        actions = Lanchester(seed=7).act(obs)
        self.assertEqual(actions[0], 17)
        self.assertEqual(actions[1], 4)
