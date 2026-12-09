import hashlib
import json
import runpy
import sys
import unittest
from io import BytesIO, TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent


class QmixArenaTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Kiểm tra đầu ra Windows")
    def test_help_prints_vietnamese_when_stdout_starts_in_cp1252(self):
        script = ROOT / "experiments" / "qmix_arena.py"
        with TextIOWrapper(BytesIO(), encoding="cp1252") as stdout:
            with patch.object(sys, "stdout", stdout), patch.object(sys, "argv", [str(script), "--help"]):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(script), run_name="__main__")
            self.assertEqual(result.exception.code, 0)
            stdout.flush()
            self.assertIn("Đường dẫn lưu báo cáo JSON", stdout.buffer.getvalue().decode("utf-8"))

    def test_hard_smoke_records_both_sides_and_the_checkpoint_used(self):
        script = ROOT / "experiments" / "qmix_arena.py"
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke.json"
            with patch.object(sys, "argv", [str(script), "--setting", "hard", "--quick", "--out", str(out)]):
                runpy.run_path(str(script), run_name="__main__")
            report = json.loads(out.read_text(encoding="utf-8"))

        weights = "models/v00a_qmix/qmix_hard.pt"
        self.assertEqual(report["weights"], weights)
        self.assertEqual(report["weights_sha256"], hashlib.sha256((ROOT / weights).read_bytes()).hexdigest())
        self.assertEqual(set(report["opponents"]), {"attack", "defense"})
        for name, matchup in report["opponents"].items():
            for side in ("red", "blue"):
                with self.subTest(opponent=name, side=side):
                    row = matchup[side]
                    self.assertEqual(row["episodes"], 1)
                    self.assertEqual(row["setting"], "hard")
                    self.assertAlmostEqual(row["win"] + row["draw"] + row["loss"], 1)
                    self.assertLessEqual(row["mean_len"], 60)
