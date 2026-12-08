"""Rebuild experiments/LEADERBOARD.md from experiments/configs/*.json and experiments/results/<id>/.

    python experiments/leaderboard.py

For each version the numbers come from, in order of preference:
  1. results/<id>/benchmark.json      the standard benchmark (experiments/benchmark.py), comparable across versions
  2. results/<id>/giai_dau.json       the tournament run in that version's own Kaggle notebook (older versions);
                                      the row of the config's headline.candidate (e.g. "/hard_avg")
  3. the config's headline            numbers written by hand from the run's report
Older tournaments used their own seeds and opponent sets, so compare them only roughly; rerun benchmark.py to compare exactly.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF_KEYS = ("v01_mappo", "v01_mappo/hard", "mappo_chinh_thuc/hard")          # names the submitted MAPPO had over time
STATUS = {"adopted": "✅ đã nộp", "candidate": "🔶 ứng viên", "rejected": "❌ loại", "over_budget": "⏱ vượt 60 phút",
          "pool": "· mô hình cũ"}


def metrics(cfg):
    res = ROOT / (cfg.get("results_dir") or "-")
    bench = res / "benchmark.json"
    if bench.exists():
        s = json.loads(bench.read_text(encoding="utf-8"))["summary"]
        h2h = next((s["h2h_win_as_red"][k] for k in REF_KEYS if k in s["h2h_win_as_red"]), None)
        return dict(heur_S=s["heur_S"], base_S=s["base_S"], h2h=h2h, source="benchmark.json")
    hl = cfg.get("headline", {})
    cand = hl.get("candidate")
    legacy = res / "giai_dau.json"
    if cand and legacy.exists():
        rows = json.loads(legacy.read_text(encoding="utf-8"))["candidates"].get(cand)
        if rows:
            r = rows["rows"]
            h2h = next((r[k]["win"] for k in REF_KEYS if k in r), hl.get("h2h_vs_v01"))
            return dict(heur_S=rows["mean_S_heuristics"], base_S=r["base"]["score"] if "base" in r else hl.get("base_S"),
                        h2h=h2h, source=f"giai_dau.json {cand}")
    return dict(heur_S=hl.get("heur_S"), base_S=hl.get("base_S"), h2h=hl.get("h2h_vs_v01"), source="headline")


def f(x, pct=False):
    if x is None:
        return "—"
    return f"{100 * x:.0f}%" if pct else f"{x:.3f}"


def main():
    cfgs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "experiments" / "configs").glob("*.json"))]
    lines = ["# Bảng so sánh các phiên bản", "",
             "Tự sinh bởi `python experiments/leaderboard.py`, đừng sửa tay. Mọi số đo trên Hard, mô hình cầm **đỏ** (như Subtask B).",
             "S = 0.8 (W + 0.5 D) + 0.2 (kill% − death% + 100)/200. *S heuristic*: trung bình 5 heuristic (focus, phalanx, kite, ambush, flank).",
             "*Thắng v01*: tỉ lệ thắng khi cầm đỏ trước bản MAPPO đã nộp (cầm xanh). Base policy chỉ để tham khảo, không dùng để chọn.",
             "Cột *Nguồn*: `benchmark.json` = benchmark chuẩn (so được trực tiếp); còn lại là giải đấu riêng của từng lần chạy (seed/đối thủ khác nhau).", "",
             "| Phiên bản | Thuật toán | Mô tả | Phút train | ≤ 60' | S heuristic | S base | Thắng v01 | Trạng thái | Nguồn | Nhận xét |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        m = metrics(c) if c["status"] != "pool" else dict(heur_S=None, base_S=None, h2h=None, source="—")
        mins = c.get("train_minutes_total")
        within = {True: "✔", False: "✘", None: "—"}[c.get("within_60min")]
        lines.append(f"| `{c['id']}` | {c['algo'].upper()} | {c['summary']} | {mins if mins is not None else '—'} | {within} | "
                     f"{f(m['heur_S'])} | {f(m['base_S'])} | {f(m['h2h'], True)} | {STATUS.get(c['status'], c['status'])} | "
                     f"{m['source']} | {c['verdict']} |")
    lines += ["", "Chi tiết từng phiên bản (lệnh train, Kaggle slug, trọng số): `experiments/configs/<id>.json`; "
              "số liệu gốc: `experiments/results/<id>/`."]
    out = ROOT / "experiments" / "LEADERBOARD.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(cfgs)} versions)")


if __name__ == "__main__":
    main()
