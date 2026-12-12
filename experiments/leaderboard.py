"""Sinh LEADERBOARD.md từ cấu hình và báo cáo đã lưu."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.timeline import (
    LINES, STATUS, V01, comparison_text, configure_stdout, load_configs, metrics, minutes_text, score_text,
    study_comparison,
)


def heuristic_study():
    study = Path("results/mappo_heuristic_study")
    root = ROOT / "experiments" / study
    lines = [
        "",
        "## MAPPO train với heuristic — đánh giá Hard",
        "",
        "Cả ba bản train Hard khoảng 30 phút từ đầu với seed `456`. "
        "Đối thủ đánh giá là cùng checkpoint Staff Base.",
        "Bộ chính thức gồm 50 trận cầm đỏ, seed đầu `20261216`. "
        "Bộ bổ sung gồm 25 seed kế tiếp, mỗi seed chơi cả hai phía.",
        "Tỷ lệ quân sống tính trên toàn bộ trận. Điểm bằng tỷ lệ thắng cộng nửa tỷ lệ hòa.",
        "",
        "| Cấu hình | Bộ đánh giá | Thắng / hòa / thua (trận) | Win rate | Quân sống | Điểm |",
        "|---|---|---:|---:|---:|---:|",
    ]
    variants = (
        ("fixed", "Heuristic cố định, tắt mask"),
        ("fixed_mask", "Heuristic cố định, bật mask"),
        ("mix_50_50", "50% heuristic, 50% snapshot self-play"),
    )
    for variant, label in variants:
        folder = root / variant
        official = json.loads((folder / "official.json").read_text(encoding="utf-8"))
        base = next(row["metrics"] for row in official["rows"]
                    if row["experiment"] == "hard_to_hard" and row["opponent"] == "base_policy")
        episodes = base["episodes"]
        wdl = " / ".join(str(round(episodes * base[key])) for key in ("win", "draw", "loss"))
        score = base["win"] + 0.5 * base["draw"]
        lines.append(
            f"| {label} | [Chính thức]({study.as_posix()}/{variant}/official.json) | {wdl} | "
            f"{base['win']:.1%} | {100 - base['death_pct']:.2f}% | {score:.3f} |"
        )
        with (folder / "held_out_episodes.csv").open(encoding="utf-8-sig", newline="") as stream:
            hard = [row for row in csv.DictReader(stream) if row["experiment"] == "hard_to_hard"]
        outcomes = Counter(row["outcome"] for row in hard)
        wdl = " / ".join(str(outcomes[key]) for key in ("win", "draw", "loss"))
        win = outcomes["win"] / len(hard)
        score = win + 0.5 * outcomes["draw"] / len(hard)
        survival = 100 - mean(float(row["learner_death_pct"]) for row in hard)
        lines.append(
            f"| {label} | [Bổ sung]({study.as_posix()}/{variant}/held_out_episodes.csv) | {wdl} | "
            f"{win:.1%} | {survival:.2f}% | {score:.3f} |"
        )
    lines += ["", f"[Kết quả Easy, phân tích theo seed và checkpoint]({study.as_posix()}/README.md)."]
    return lines


def main():
    configure_stdout()
    configs = load_configs()
    lines = [
        "# Bảng so sánh các phiên bản", "",
        "Tự sinh bằng `python experiments/leaderboard.py`. [Xem tiến trình và phương pháp tính](../docs/TIEN_TRINH_THI_NGHIEM.md).",
        "",
        "Đối đầu hai phía dùng tỷ lệ thắng từng lượt và Wilson 95%. S heuristic và S base tính khi mô hình cầm đỏ, "
        "theo giao thức của từng nguồn. Chỉ đối chiếu S giữa các lần dùng cùng giao thức.",
    ]
    for line, title in LINES.items():
        lines += [
            "", f"## {title}", "",
            "| Phiên bản | So với bản trước | So với v01 | S heuristic | S base | Phút train | Trạng thái | Nhận xét |",
            "|---|---|---|---|---|---:|---|---|",
        ]
        for cfg in (cfg for cfg in configs if cfg["line"] == line):
            heuristic, base = (score_text(score, "../") for score in metrics(cfg))
            parent = comparison_text(cfg, cfg["parent"], "../", name=True) + study_comparison(cfg, "../")
            reference = comparison_text(cfg, V01, "../") if cfg["id"] != V01 else "Mốc v01"
            if cfg["parent"] == V01:
                reference = "Xem cột bản trước"
            version = cfg["id"]
            lines.append(
                f"| [`{version}`](configs/{version}.json) | {parent} | {reference} | {heuristic} | {base} | "
                f"{minutes_text(cfg)} | {STATUS[cfg['status']]} | {cfg['verdict']} |"
            )
    lines += heuristic_study()
    out = ROOT / "experiments" / "LEADERBOARD.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Đã sinh bảng so sánh cho {len(configs)} phiên bản.")


if __name__ == "__main__":
    main()
