import unittest

import numpy as np


class HoldPosition:
    def act(self, obs):
        return np.full(len(obs), 6, dtype=np.int64)


class ArenaPerspectiveTests(unittest.TestCase):
    def test_blue_metrics_describe_blue_even_when_red_wins(self):
        from bzrl.baselines.bots import Bot
        from bzrl.eval.measure import play

        red = play(Bot(seed=11), HoldPosition(), "hard", n=1, seed=76_000_000, max_cycles=150)
        blue = play(Bot(seed=11), HoldPosition(), "hard", n=1, seed=76_000_000, max_cycles=150,
                    perspective="blue")

        self.assertEqual((red["win"], red["draw"], red["loss"]), (1, 0, 0))
        self.assertGreater(red["kill_pct"], 0)
        self.assertEqual(red["death_pct"], 0)
        self.assertEqual((blue["win"], blue["draw"], blue["loss"]), (0, 0, 1))
        self.assertEqual((blue["kill_pct"], blue["death_pct"], blue["kd_ratio"]), (0, red["kill_pct"], 0))
