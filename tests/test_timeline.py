"""Kiểm tra tiến trình từ những tệp kết quả đã lưu."""

import unittest

from experiments.timeline import V01, comparison_text, load_configs, wilson


class TimelineTests(unittest.TestCase):
    def test_all_configs_resolve_ids_and_result_rows(self):
        configs = load_configs()
        self.assertEqual({c["id"] for c in configs if c["status"] == "candidate"}, {"v08b_mappo_lg3"})
        self.assertEqual({c["line"] for c in configs}, {"mappo", "vdn", "qmix", "mappo_heuristic"})

    def test_reverse_draw_is_not_a_win(self):
        config = next(c for c in load_configs() if c["id"] == "v05c_mappo_league2")
        result = comparison_text(config, "v04b_mappo_league", "../")
        self.assertIn("88% (88/100", result)
        self.assertIn("hòa 2/50", result)

    def test_both_evaluations_are_shown_for_v08b(self):
        config = next(c for c in load_configs() if c["id"] == "v08b_mappo_lg3")
        result = comparison_text(config, V01, "../")
        self.assertIn("80% (64/80", result)
        self.assertIn("69% (69/100", result)

    def test_wilson_for_no_wins_in_fifty_games(self):
        lower, upper = wilson(0, 50)
        self.assertAlmostEqual(lower, 0)
        self.assertAlmostEqual(upper, 0.0713476, places=6)
