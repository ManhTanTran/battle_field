"""Sinh tiến trình thí nghiệm từ cấu hình và các báo cáo đã lưu."""

import json
import sys
from functools import cache
from math import isclose, sqrt
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
LINES = {
    "mappo": "MAPPO",
    "vdn": "VDN",
    "qmix": "QMIX",
    "mappo_heuristic": "MAPPO + heuristic",
}
STATUS = {
    "adopted": "Đã nộp",
    "candidate": "Ứng viên",
    "rejected": "Loại",
    "over_budget": "Vượt 60 phút",
    "pool": "Đối chứng cũ",
    "ablation": "Ablation",
    "planned": "Chưa chạy",
}
MISSING = "chưa đo"
V01 = "v01_mappo"
RESULTS = "experiments/results"


def configure_stdout():
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


@cache
def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def result_link(path, prefix, label):
    return f"[{label}]({prefix}{path})"


class Match(NamedTuple):
    episodes: int
    wins: int
    draws: int
    losses: int


def match_at(file, pointer):
    """Đọc một hàng từ nguồn bằng JSON Pointer, có thể kèm tên tệp bên cạnh."""
    if pointer is None:
        return None
    if "#" in pointer:
        name, pointer = pointer.split("#", 1)
        file = (Path(file).parent / name).as_posix()
    source = Path(file)
    if source.is_absolute() or not source.is_relative_to(RESULTS) or ".." in source.parts:
        raise ValueError(f"Nguồn đối đầu phải nằm trong {RESULTS}: {file}")
    row = read_json(file)
    if not pointer.startswith("/"):
        raise ValueError(f"JSON Pointer không hợp lệ: {pointer}")
    for token in pointer[1:].split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        row = row[int(key)] if isinstance(row, list) else row[key]
    n = row["episodes"]
    if type(n) is not int or n <= 0 or row["setting"] != "hard":
        raise ValueError(f"Hàng đối đầu không hợp lệ: {file}#{pointer}")
    counts = []
    for outcome in ("win", "draw", "loss"):
        value = n * row[outcome]
        count = round(value)
        if not 0 <= count <= n or not isclose(value, count, abs_tol=1e-8):
            raise ValueError(f"Tỷ lệ {outcome} không khớp số trận: {file}#{pointer}")
        counts.append(count)
    if sum(counts) != n:
        raise ValueError(f"Tổng kết quả không khớp số trận: {file}#{pointer}")
    return Match(n, *counts)


def wilson(wins, n):
    """Khoảng Wilson 95% cho tỷ lệ thắng trên n trận."""
    z = 1.959963984540054
    p = wins / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    margin = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0, center - margin), min(1, center + margin)


def pct(value):
    return f"{100 * value:.2f}".rstrip("0").rstrip(".").replace(".", ",") + "%"


def outcome_text(wins, n):
    lo, hi = wilson(wins, n)
    return f"{pct(wins / n)} ({wins}/{n}, KTC {pct(lo)}–{pct(hi)})"


def balanced_text(red, reverse):
    if red.episodes != reverse.episodes:
        raise ValueError("Hai phía cần cùng số trận để tính Wilson gộp.")
    wins, n = red.wins + reverse.losses, red.episodes + reverse.episodes
    low, high = wilson(wins, n)
    label = "Tốt hơn" if low > 0.5 else "Kém hơn" if high < 0.5 else "Chưa phân biệt được"
    return f"**thắng TB {outcome_text(wins, n)} ({label})**"


def comparison_text(cfg, opponent, prefix, *, name=False):
    entries = []
    for cmp in cfg["compare"]:
        if cmp["vs"] != opponent:
            continue
        file = cmp["file"]
        red = match_at(file, cmp["cand_row"])
        reverse = match_at(file, cmp["opp_row"])
        if red is None:
            raise ValueError(f"Thiếu lượt ứng viên cầm đỏ: {file}")
        text = (f"đỏ thắng {outcome_text(red.wins, red.episodes)}, "
                f"hòa {red.draws}/{red.episodes}")
        if reverse is None:
            text += f", đảo phe và thắng TB: {MISSING}"
        else:
            text += (f", đối thủ đỏ thắng {outcome_text(reverse.wins, reverse.episodes)}, "
                     f"hòa {reverse.draws}/{reverse.episodes}, "
                     f"mô hình xanh thắng {outcome_text(reverse.losses, reverse.episodes)}, "
                     f"{balanced_text(red, reverse)}")
        text += f". {result_link(file, prefix, cmp['note'])}"
        second_file, cross_file, _ = (cmp["opp_row"] or "").partition("#")
        if cross_file:
            second = (Path(file).parent / second_file).as_posix()
            text += f" · {result_link(second, prefix, 'Lượt đảo phe')}"
        entries.append(text)
    body = "<br>".join(entries) or MISSING
    return f"`{opponent}`: {body}" if name and opponent else body


def load_configs():
    configs = {}
    orders = set()
    for path in sorted((ROOT / "experiments/configs").glob("*.json")):
        cfg = read_json(path)
        version = cfg["id"]
        line, order = cfg["line"], cfg["order"]
        if version != path.stem or version in configs:
            raise ValueError(f"ID không hợp lệ: {path}")
        if line not in LINES or type(order) is not int or order < 1 or (line, order) in orders:
            raise ValueError(f"Thứ tự không hợp lệ hoặc bị trùng: {version}")
        if cfg["status"] not in STATUS or not cfg["problem"] or not cfg["next"]:
            raise ValueError(f"Thiếu trạng thái hoặc mô tả tiến trình: {version}")
        orders.add((line, order))
        configs[version] = cfg
    for cfg in configs.values():
        for edge in ("parent", "init_from"):
            target = cfg[edge]
            if target is not None and target not in configs:
                raise ValueError(f"{cfg['id']}: {edge} trỏ tới ID không tồn tại: {target}")
        for cmp in cfg["compare"]:
            if cmp["vs"] not in configs or cmp["vs"] == cfg["id"]:
                raise ValueError(f"{cfg['id']}: đối thủ không hợp lệ: {cmp['vs']}")
            if match_at(cmp["file"], cmp["cand_row"]) is None:
                raise ValueError(f"{cfg['id']}: thiếu hàng ứng viên cầm đỏ")
            match_at(cmp["file"], cmp["opp_row"])

    visited = set()

    def visit(version, chain):
        if version in chain:
            raise ValueError(f"Vòng lặp parent/init_from tại {version}")
        if version in visited:
            return
        for edge in ("parent", "init_from"):
            if target := configs[version][edge]:
                visit(target, chain | {version})
        visited.add(version)

    for version in configs:
        visit(version, set())
    return sorted(configs.values(), key=lambda cfg: (list(LINES).index(cfg["line"]), cfg["order"]))


def metrics(cfg):
    """Trả điểm riêng theo từng giao thức, kèm đường dẫn nguồn của mỗi cột."""
    directory = cfg["results_dir"]
    if not directory or cfg["status"] == "planned":
        return None, None
    benchmark = f"{directory}/benchmark.json"
    if (ROOT / benchmark).exists():
        summary = read_json(benchmark)["summary"]
        return ((summary["heur_S"], benchmark, "Benchmark chuẩn"),
                (summary["base_S"], benchmark, "Benchmark chuẩn"))
    legacy = f"{directory}/giai_dau.json"
    if (ROOT / legacy).exists():
        candidate = read_json(legacy)["candidates"][cfg["headline"]["candidate"]]
        base = candidate["rows"].get("base", {}).get("score")
        return ((candidate["mean_S_heuristics"], legacy, "Giải riêng"),
                (base, legacy, "Giải riêng"))
    if cfg["status"] == "adopted":
        file = f"{directory}/heuristic_50.json"
        label = "mappo" if cfg["id"] == V01 else "vdn"
        candidate = read_json(file)["candidates"][f"{label}_chinh_thuc/hard"]
        official = f"{directory}/results_A.json"
        base = next(row["metrics"] for alg in read_json(official)["algorithms"] if alg["algorithm"] == label
                    for row in alg["rows"] if row["experiment"] == "hard_to_hard" and row["opponent"] == "base_policy")
        score = 0.8 * (base["win"] + 0.5 * base["draw"]) + 0.2 * (base["kill_pct"] - base["death_pct"] + 100) / 200
        return ((candidate["mean_S_heuristics"], file, "Bộ 5 heuristic"),
                (score, official, "Subtask A"))
    return None, None


def score_text(item, prefix):
    if item is None or item[0] is None:
        return MISSING
    score, file, label = item
    return f"{score:.3f} {result_link(file, prefix, label)}"


def seed_text(cfg):
    seeds = cfg["train_seeds"]
    if isinstance(seeds, dict):
        return "1 seed mỗi map: " + ", ".join(f"{name} {seed}" for name, seed in seeds.items())
    if seeds:
        return f"{len(seeds)} seed train: {', '.join(map(str, seeds))}"
    return "seed train chưa có"


def minutes_text(cfg):
    minutes = cfg["train_minutes_total"]
    if minutes is None:
        return MISSING
    return f"{minutes:g}" + (" (dự kiến)" if cfg["status"] == "planned" else "")


def mermaid(configs):
    colors = ("#c9f2d6", "#ffdf9b", "#f4cccc", "#f9d1ab", "#d9e7f7", "#e3d4f2", "#dddddd")
    text = ["```mermaid", "flowchart TD"]
    for line, title in LINES.items():
        text.append(f'    subgraph {line}_line["{title}"]')
        for cfg in configs:
            if cfg["line"] == line:
                version = cfg["id"]
                text.append(f'        {version}["{version}"]:::{cfg["status"]}')
        text.append("    end")
    for cfg in configs:
        version, parent, init = (cfg[k] for k in ("id", "parent", "init_from"))
        if parent:
            text.append(f"    {parent} --> {version}")
        if init and init != parent:
            text.append(f"    {init} -.-> {version}")
    for status, color in zip(STATUS, colors):
        text.append(f"    classDef {status} fill:{color},stroke:#555,color:#111")
    return text + ["```"]


def study_comparison(cfg, prefix):
    """Đối chiếu riêng trước cùng Staff Base từ JSON của nghiên cứu song song."""
    directory = cfg["results_dir"]
    comparisons = {
        "x01b_mappo_heur_mask": ("vs_fixed_held_out.json", "results", "score", "mask", "no_mask"),
        "x01c_mappo_heur_mix": ("vs_fixed_held_out.json", "rows", "metrics", "mix", "heuristic"),
    }
    if cfg["id"] not in comparisons:
        return ""
    filename, key, field, new, old = comparisons[cfg["id"]]
    file = f"{directory}/{filename}"
    row = next(row for row in read_json(file)[key] if row["experiment"] == "hard_to_hard")
    score = row[field] if field == "score" else row[field]["score"]
    return (f" · Điểm thắng + ½ hòa trước Staff Base: {score[new]:.2f} so với {score[old]:.2f}. "
            f"{result_link(file, prefix, '50 trận bổ sung mỗi checkpoint, đổi phe')}")


def table(configs):
    text = [
        "| Version | Vấn đề bản trước | Thay đổi | So với bản trước | So với v01 | S heuristic | S base | Phút train | Kết luận | Hướng tiếp theo |",
        "|---|---|---|---|---|---|---|---:|---|---|",
    ]
    for cfg in configs:
        version = cfg["id"]
        parent = comparison_text(cfg, cfg["parent"], "../", name=True) + study_comparison(cfg, "../")
        against_v01 = comparison_text(cfg, V01, "../") if version != V01 else "Mốc v01"
        if cfg["parent"] == V01:
            against_v01 = "Xem cột bản trước"
        other = list(dict.fromkeys(cmp["vs"] for cmp in cfg["compare"] if cmp["vs"] not in (V01, cfg["parent"])))
        extra = "".join("<br>" + comparison_text(cfg, ref, "../", name=True) for ref in other)
        changes = ", ".join(cfg["changes"]) or cfg["summary"]
        heuristic, base = (score_text(m, "../") for m in metrics(cfg))
        text.append(f"| [`{version}`](../experiments/configs/{version}.json) · {seed_text(cfg)} "
                    f"| {cfg['problem']} | {changes} | {parent} | {against_v01} | {heuristic} | {base} "
                    f"| {minutes_text(cfg)} | **{STATUS[cfg['status']]}**. {cfg['verdict']}{extra} | {cfg['next']} |")
    return text


def vdn_vs_qmix():
    file = f"{RESULTS}/v09_cross/benchmark.json"
    wins = n = 0
    for pair in read_json(file)["pairs"]:
        if "_vdn_" in pair["first"] and "_qmix_" in pair["second"]:
            wins += round(pair["red"]["win"] * pair["red"]["episodes"])
            wins += round(pair["blue"]["loss"] * pair["blue"]["episodes"])
            n += pair["red"]["episodes"] + pair["blue"]["episodes"]
    return f"VDN thắng {outcome_text(wins, n)} trong đấu chéo. {result_link(file, '../', 'JSON đấu chéo')}"


def snapshot_comparisons():
    """Hiển thị trận gặp checkpoint giữa chặng với đúng tên trong log."""
    lines = []
    for version in ("v08a_mappo_lg1", "v08b_mappo_lg3"):
        file = f"{RESULTS}/{version}/giai_dau.json"
        red = match_at(file, "/candidates/~1hard_avg/rows/~1s1a")
        reverse = match_at(file, "/candidates/~1s1a/rows/~1hard_avg")
        lines.append(
            f"- `{version}` trước `s1a`: đỏ thắng {outcome_text(red.wins, red.episodes)}, "
            f"s1a đỏ thắng {outcome_text(reverse.wins, reverse.episodes)}, "
            f"{balanced_text(red, reverse)}. "
            f"{result_link(file, '../', 'Giải đấu cũ')}"
        )
    return lines


def main():
    configure_stdout()
    configs = load_configs()
    ablation = [match_at(f"{RESULTS}/{version}/benchmark.json", f"/h2h/{V01}/red")
                for version in ("v09a_vdn_rerun_s1", "v09b_vdn_rerun_s2")]
    seed_win = " và ".join(pct(row.wins / row.episodes) for row in ablation)
    lines = [
        "# Tiến trình thí nghiệm Battle Field", "",
        "Tự sinh bằng `python experiments/timeline.py` từ cấu hình và kết quả đã lưu.", "",
        "## Tóm tắt", "",
        "- Bài nộp dùng `v01_mappo` và `v02_vdn` cho Phần A. Checkpoint Hard của v01 là policy đề cử Phần B.",
        "- Trong chuỗi đối đầu MAPPO đã đo, `v05c_mappo_league2` mạnh nhất. Tổng thời gian 125,3 phút vượt giới hạn 60 phút.",
        "- `v08b_mappo_lg3` là ứng viên trong 60 phút. Lượt T4 thắng v01 69/100. Bản này có một seed train và dùng đối thủ league train ngoài notebook.",
        "- Cùng công thức train riêng, v00a thắng v01 khi v01 cầm đỏ trong các phép đo một chiều đã lưu. Chưa đo chiều còn lại. "
        "[Đối chiếu một lượt 30 trận](../experiments/results/v05c_mappo_league2/cheo.json)",
        f"- Chạy lại cấu hình v02 với hai seed cho mức thắng v01 khi cầm đỏ là {seed_win}. Chênh lệch giữa các lần train lớn.",
        f"- VDN và QMIX cùng pipeline chưa phân biệt được qua nhóm đối thủ chung theo ngưỡng hai seed. {vdn_vs_qmix()}",
        "- Dòng MAPPO + heuristic là nghiên cứu song song với giao thức riêng.", "",
        "## Quan hệ giữa các phiên bản", "",
        "Mũi tên liền là `parent`. Nét đứt là `init_from` khi lấy trọng số từ một bản khác parent.", "",
        "Màu theo thứ tự: xanh lá đã nộp, vàng ứng viên, đỏ loại, cam vượt giờ, xanh lam đối chứng cũ, tím ablation, xám chưa chạy.", "",
        *mermaid(configs), "",
        "## Kết quả theo từng dòng", "",
        "Mỗi hướng đối đầu dùng số trận và tỷ lệ của hàng JSON gốc. Thắng TB là trung bình giữa tỷ lệ thắng khi mô hình cầm đỏ "
        "và tỷ lệ thua khi đối thủ cầm đỏ. Trận hòa không được tính là thắng. Khoảng Wilson 95% (KTC) tính trên số trận từng hướng và "
        "trên tổng số trận khi hai hướng có cùng cỡ mẫu. Nhãn so với 50% dùng KTC gộp. "
        "Khoảng này chỉ mô tả độ bất định theo số trận; hai hướng có thể dùng lại seed bản đồ, và khoảng không đo biến động giữa các lần train.", "",
        "S heuristic và S base có nguồn riêng. Giải đấu cũ, benchmark chuẩn T4, Subtask A và nghiên cứu MAPPO + heuristic có lịch "
        "seed hoặc giao thức riêng. Bảng không dùng chênh lệch S giữa các giao thức để xếp hạng.", "",
    ]
    for line, title in LINES.items():
        lines += [f"### {title}", ""]
        if line == "vdn":
            lines += ["Mốc không có ID giữa v00d và v00e: Munchausen τ=0,1 thắng base 0% trên Easy. "
                      "Thử bỏ Munchausen, tăng thưởng tiếp cận, kéo dài khám phá và hạ τ. "
                      "τ=0,03 đạt 70,0% trước ba bot trên Easy ở lượt dò; dùng cấu hình đó cho bước kế tiếp. "
                      "[Nguồn nhánh VDN](https://github.com/ManhTanTran/battle_field/blob/90a7957/README.md)", ""]
        if line == "mappo":
            lines += ["Lịch train và cặp đối đầu cũ v00a–v00c được ghi ở "
                      "[README nhánh MAPPO](https://github.com/ManhTanTran/battle_field/blob/6f421bf/README.md). "
                      "Nguồn ghi 80 trận mỗi cặp và chỉ công bố tỷ lệ gộp đã làm tròn cho v00a gặp v00c. "
                      "Chi tiết theo phe và Wilson: chưa đo.", ""]
        if line == "mappo_heuristic":
            lines += ["Phép so sánh với bản fixed dùng kết quả trước cùng Staff Base. Đấu trực tiếp giữa các checkpoint: chưa đo. "
                      "[Giao thức và kết quả gốc](../experiments/results/mappo_heuristic_study/README.md)", ""]
        lines += table([cfg for cfg in configs if cfg["line"] == line]) + [""]
    lines += [
        "## Bài học từ số liệu", "",
        "- **Đấu chéo tách được hiệu ứng phe.** v04b thắng v04a 67,5% gộp trên 40 trận, trong khi S heuristic giảm từ 0,923 xuống 0,918."
        " Hai con số trả lời hai câu hỏi khác nhau. [Đối đầu cục bộ](../experiments/results/v04b_mappo_league/local/cheo_ba.json)",
        "- **Ép learner cầm đỏ không bảo đảm checkpoint mạnh hơn.** v03b thua v01 ở cả hai lượt; "
        "v05d thắng 28,75% gộp trước v05c. [JSON v03b](../experiments/results/v03b_mappo_bots_red/giai_dau.json) · "
        "[JSON v05c–v05d](../experiments/results/v05c_mappo_league2/local/cheo_cd.json)",
        "- **Chi phí của league và độ ổn định cần đo riêng.** Hai lịch v06 thắng v04b 60% và 31% gộp. "
        "v08b thắng v01 ở cả hai phép đo, nhưng chỉ thắng v00b 2/30 khi cầm đỏ. "
        "[JSON v06a](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) · "
        "[JSON v06b](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) · "
        "[JSON v08b](../experiments/results/v08b_mappo_lg3/cheo.json)",
        f"- **Kết quả ablation phụ thuộc checkpoint.** {vdn_vs_qmix()} Phép đo này dùng bốn checkpoint cụ thể. "
        "[Đối chiếu trước đối thủ chung](ABLATION_VDN_QMIX.md)", "",
        "### Đối đầu với checkpoint s1a", "",
        "`s1a.pt` của v08a và v08b trùng SHA-256 với `s1.pt` ở mốc Hard 30 phút của v06a trong bản lưu cục bộ. "
        "Checksum MD5 `dbbea644252a5248d03c8691113c2edb` cũng khớp cả hai log v08. "
        "[Log v06a](../experiments/results/v06a_mappo_l60_30_15/kaggle_log.txt) · "
        "[Log v08a](../experiments/results/v08a_mappo_lg1/kaggle_log.txt) · "
        "[Log v08b](../experiments/results/v08b_mappo_lg3/kaggle_log.txt)", "",
        *snapshot_comparisons(), "",
        "## Kiểm chứng phụ Lanchester", "",
        "Đây là phép đánh giá riêng với ba preset `cautious`, `balanced`, `aggressive`. Bốn mô hình thắng **600/600** khi cầm đỏ. "
        "Ba preset thuộc mã đánh giá nội bộ do commit `c72353d` của Tran Manh Tan đưa vào. Repo chưa xác nhận ai viết mã hoặc đối chiếu với heuristic của đồng đội, "
        "nên kết luận chỉ áp dụng cho ba preset đã chạy. [Mã preset](../bzrl/baselines/lanchester.py) · "
        "[Báo cáo CPU và T4](../experiments/results/lanchester_check/lanchester.md)", "",
        "## Việc chưa làm", "",
        "- Chưa có đấu trực tiếp v03b–v03a, v07b–v07a, v08a–v06a hay v08b–v06a bản cuối.",
        "- Chưa chạy v09e. Chưa có log train cho QMIX đồng đội. Cần nhiều seed train hơn để đánh giá v08b và khái quát ablation.",
        "- Các cặp trước/sau chưa có nguồn hai chiều được ghi «chưa đo».", "",
    ]
    (ROOT / "docs/TIEN_TRINH_THI_NGHIEM.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Đã sinh tiến trình cho {len(configs)} phiên bản.")


if __name__ == "__main__":
    main()
