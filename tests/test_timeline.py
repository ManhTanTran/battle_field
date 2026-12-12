"""Kiểm tra tiến trình từ những tệp kết quả đã lưu."""

import unittest

from experiments.timeline import (
    V01, comparison_text, family_configs, league_stage_table, load_configs, official_hard,
    same_official_base, wilson,
)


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

    def test_v09c_against_mappo_counts_both_sides(self):
        config = next(c for c in load_configs() if c["id"] == "v09c_qmix_s1")
        for opponent, outcome in (
            (V01, "63% (63/100"), ("v04b_mappo_league", "87% (87/100"),
            ("v05c_mappo_league2", "59% (59/100"), ("v08b_mappo_lg3", "22% (22/100"),
        ):
            self.assertIn(f"thắng TB {outcome}", comparison_text(config, opponent, "../"))

    def test_wilson_for_no_wins_in_fifty_games(self):
        lower, upper = wilson(0, 50)
        self.assertAlmostEqual(lower, 0)
        self.assertAlmostEqual(upper, 0.0713476, places=6)

    def test_value_based_ladder_reserves_rank_two_for_the_documented_diagnostic(self):
        configs = family_configs(load_configs(), "value_based")
        main = [(cfg["ladder_rank"], cfg["id"]) for cfg in configs if cfg["ladder_role"] == "main"]
        self.assertEqual(main, [
            (1, "v00d_vdn_hard35_old"), (3, "v00e_vdn_tau003_avg"), (4, "v02_vdn"),
        ])

    def test_policy_based_ladder_is_ordered_separately_from_line_and_parent(self):
        configs = family_configs(load_configs(), "policy_based")
        main = [cfg["id"] for cfg in configs if cfg["ladder_role"] == "main"]
        self.assertEqual(main, [
            "x01c_mappo_heur_mix", "v00c_mappo_chain_run2", V01, "v04a_mappo_league_plain",
            "v04b_mappo_league", "v05c_mappo_league2",
        ])

    def test_official_base_requires_both_seed_and_checksum(self):
        configs = {cfg["id"]: cfg for cfg in load_configs()}
        mix = official_hard(configs["x01c_mappo_heur_mix"])
        submitted = official_hard(configs[V01])
        self.assertEqual(mix[0]["eval_seed"], submitted[0]["eval_seed"])
        self.assertIsNone(submitted[1])
        self.assertFalse(same_official_base(mix, submitted))
        self.assertTrue(same_official_base(mix, mix))
        diff_seed = ({**mix[0], "eval_seed": mix[0]["eval_seed"] + 1}, mix[1], mix[2])
        self.assertFalse(same_official_base(mix, diff_seed))

    def test_league_table_compares_hard_avg_with_same_run_s1(self):
        rows = league_stage_table()[2:]
        self.assertEqual(len(rows), 4)
        for row, outcome in zip(rows, ("56% (56/100", "17% (17/100", "28,75% (23/80", "85% (68/80")):
            self.assertIn(f"thắng TB {outcome}", row)
