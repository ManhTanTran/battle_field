"""Sinh LEADERBOARD.md từ cấu hình và báo cáo đã lưu."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.timeline import (
    FAMILIES, LADDER_ROLES, STATUS, comparison_text, configure_stdout, family_configs, load_configs,
    metrics, minutes_text, score_text, study_comparison,
)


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
    for family, (title, details, submitted) in FAMILIES.items():
        if family == "policy_based":
            lines += ["", '<a id="mappo-train-với-heuristic--đánh-giá-hard"></a>']
        lines += [
            "", f"## {title}", "",
            f"[Mạch chính và dữ liệu theo từng bậc](../docs/{details}).", "",
            "| Bậc | Phiên bản | So với parent | So với bản nộp | S heuristic | S base | Phút train | Trạng thái | Nhận xét |",
            "|---:|---|---|---|---|---|---:|---|---|",
        ]
        for cfg in family_configs(configs, family):
            heuristic, base = (score_text(score, "../") for score in metrics(cfg))
            parent = comparison_text(cfg, cfg["parent"], "../", name=True) + study_comparison(cfg, "../")
            reference = comparison_text(cfg, submitted, "../") if cfg["id"] != submitted else "Mốc đã nộp"
            if cfg["parent"] == submitted:
                reference = "Xem cột parent"
            version = cfg["id"]
            rank = cfg["ladder_rank"] or "—"
            lines.append(
                f"| {rank} | [`{version}`](configs/{version}.json) | {parent} | {reference} | {heuristic} | {base} | "
                f"{minutes_text(cfg)} | {STATUS[cfg['status']]} · {LADDER_ROLES[cfg['ladder_role']]} | {cfg['verdict']} |"
            )
    out = ROOT / "experiments" / "LEADERBOARD.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Đã sinh bảng so sánh cho {len(configs)} phiên bản.")


if __name__ == "__main__":
    main()
