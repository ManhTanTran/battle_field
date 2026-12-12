"""Sinh tiến trình thí nghiệm từ cấu hình và các báo cáo đã lưu."""

import csv
import json
import sys
from collections import Counter
from functools import cache
from math import isclose, sqrt
from pathlib import Path
from statistics import mean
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
FAMILIES = {
    "value_based": ("Value-based", "TIEN_TRINH_VALUE_BASED.md", "v02_vdn"),
    "policy_based": ("Policy-based", "TIEN_TRINH_POLICY_BASED.md", "v01_mappo"),
}
LADDER_ROLES = {
    "main": "Mạch chính",
    "external_ref": "Mốc ngoài",
    "failed": "Hướng đã loại",
    "ablation": "Thử nghiệm đối chứng",
    "epilogue": "Ứng viên sau mạch chính",
    "outlier": "Ngoại lệ",
}
LEAGUE_VERSIONS = (
    "v06a_mappo_l60_30_15", "v06b_mappo_l60_25_20", "v08a_mappo_lg1", "v08b_mappo_lg3",
)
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
    ranks = set()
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
        family, rank, role = (cfg[key] for key in ("family", "ladder_rank", "ladder_role"))
        expected_family = "value_based" if line in ("vdn", "qmix") else "policy_based"
        if family != expected_family or role not in LADDER_ROLES:
            raise ValueError(f"Family hoặc vai trò trình bày không hợp lệ: {version}")
        if (role == "main") != (rank is not None):
            raise ValueError(f"Chỉ phiên bản trong mạch chính có bậc: {version}")
        if rank is not None:
            if type(rank) is not int or rank < 1 or (family, rank) in ranks:
                raise ValueError(f"Bậc trong family không hợp lệ hoặc bị trùng: {version}")
            ranks.add((family, rank))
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


def family_configs(configs, family):
    return sorted(
        (cfg for cfg in configs if cfg["family"] == family),
        key=lambda cfg: (cfg["ladder_rank"] is None, cfg["ladder_rank"] or 0, cfg["order"], cfg["id"]),
    )


def official_hard(cfg):
    directory = cfg["results_dir"]
    submitted = cfg["status"] == "adopted"
    file = f"{directory}/{'results_A.json' if submitted else 'official.json'}"
    report = read_json(file)
    model = next(model for model in report["algorithms"] if model["algorithm"] == cfg["algo"]) if submitted else report
    row = next(row for row in model["rows"] if row["experiment"] == "hard_to_hard" and row["opponent"] == "base_policy")
    checksum = (row.get("staff_base_policy_sha256") or model.get("staff_base_policy_sha256")
                or report.get("staff_base_policy_sha256"))
    return row, checksum, file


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
        row, _, official = official_hard(cfg)
        base = row["metrics"]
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
    versions = {cfg["id"] for cfg in configs}
    text = ["```mermaid", "flowchart TD"]
    for line, title in LINES.items():
        members = [cfg for cfg in configs if cfg["line"] == line]
        if not members:
            continue
        text.append(f'    subgraph {line}_line["{title}"]')
        for cfg in members:
            version = cfg["id"]
            text.append(f'        {version}["{version}"]:::{cfg["status"]}')
        text.append("    end")
    for cfg in configs:
        version, parent, init = (cfg[k] for k in ("id", "parent", "init_from"))
        if parent in versions:
            text.append(f"    {parent} --> {version}")
        if init in versions and init != parent:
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


def table(configs, reference):
    text = [
        f"| Version | Vấn đề bản trước | Thay đổi | So với parent | So với {reference} | S heuristic | S base | Phút train | Kết luận | Hướng tiếp theo |",
        "|---|---|---|---|---|---|---|---:|---|---|",
    ]
    for cfg in configs:
        version = cfg["id"]
        parent = comparison_text(cfg, cfg["parent"], "../", name=True) + study_comparison(cfg, "../")
        against_ref = comparison_text(cfg, reference, "../") if version != reference else "Mốc đã nộp"
        if cfg["parent"] == reference:
            against_ref = "Xem cột parent"
        other = list(dict.fromkeys(
            cmp["vs"] for cmp in cfg["compare"] if cmp["vs"] not in (V01, reference, cfg["parent"])
        ))
        extra = "".join("<br>" + comparison_text(cfg, ref, "../", name=True) for ref in other)
        changes = ", ".join(cfg["changes"]) or cfg["summary"]
        heuristic, base = (score_text(m, "../") for m in metrics(cfg))
        text.append(f"| [`{version}`](../experiments/configs/{version}.json) · {seed_text(cfg)} "
                    f"| {cfg['problem']} | {changes} | {parent} | {against_ref} | {heuristic} | {base} "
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


def qmix_vs_mappo():
    """Đối đầu hai phía giữa checkpoint QMIX v09c và các bản MAPPO, seed đánh giá 77000000."""
    file = f"{RESULTS}/v09c_qmix_s1/vs_mappo.json"
    lines = [
        "| Đối thủ MAPPO | v09c cầm đỏ thắng | Đối thủ cầm đỏ thắng | v09c cầm xanh thắng | v09c thắng TB |",
        "|---|---|---|---|---|",
    ]
    for i, pair in enumerate(read_json(file)["pairs"]):
        red, reverse = (match_at(file, f"/pairs/{i}/{side}") for side in ("red", "blue"))
        lines.append(
            f"| `{pair['second']}` | {outcome_text(red.wins, red.episodes)} | "
            f"{outcome_text(reverse.wins, reverse.episodes)} | {outcome_text(reverse.losses, reverse.episodes)} | "
            f"{balanced_text(red, reverse)} |"
        )
    return lines + ["", result_link(file, "../", "JSON 400 trận")]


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



def official_win(row):
    return outcome_text(round(row["episodes"] * row["metrics"]["win"]), row["episodes"])


def same_official_base(first, second):
    row, checksum, _ = first
    other, other_checksum, _ = second
    return bool(checksum and checksum == other_checksum and row["eval_seed"] == other["eval_seed"])


def x01c_official_context(by_id):
    mix = official_hard(by_id["x01c_mappo_heur_mix"])
    submitted = official_hard(by_id[V01])
    row, checksum, file = mix
    links = (result_link(file, "../", "H→H x01c") + " · "
             + result_link(submitted[2], "../", "H→H v01"))
    if same_official_base(mix, submitted):
        result = (f"Cùng seed {row['eval_seed']} và SHA-256 Staff Base. Cầm đỏ, x01c thắng {official_win(row)}, "
                  f"v01 thắng {official_win(submitted[0])}. Hai checkpoint được đo riêng trước Staff Base.")
    else:
        result = (f"Seed H→H của x01c và v01 lần lượt là `{row['eval_seed']}` và "
                  f"`{submitted[0]['eval_seed']}`. SHA-256 Staff Base của x01c là `{checksum or 'chưa có'}`; "
                  f"SHA-256 của v01 là `{submitted[1] or 'chưa có'}`. "
                  f"So sánh x01c với v01 chưa đủ điều kiện. Riêng x01c thắng {official_win(row)} khi cầm đỏ trước Staff Base.")
    return (result + " Hai pipeline còn khác code và cấu hình train, nên tỷ lệ thắng không cô lập tác động "
            f"của loại đối thủ. {links}")


def league_stage_table():
    lines = [
        "| Phiên bản | Sau league cầm đỏ thắng | s1 cầm đỏ thắng | Sau league cầm xanh thắng | Thắng TB | Nguồn |",
        "|---|---|---|---|---|---|",
    ]
    for version in LEAGUE_VERSIONS:
        file = f"{RESULTS}/{version}/giai_dau.json"
        red = match_at(file, "/candidates/~1hard_avg/rows/~1s1")
        reverse = match_at(file, "/candidates/~1s1/rows/~1hard_avg")
        lines.append(
            f"| `{version}` | {outcome_text(red.wins, red.episodes)} | {outcome_text(reverse.wins, reverse.episodes)} | "
            f"{outcome_text(reverse.losses, reverse.episodes)} | {balanced_text(red, reverse)} "
            f"| {result_link(file, '../', 'Giải cùng lần chạy')} |"
        )
    return lines


PRESENTATION = (
    "**Đây là thứ tự trình bày theo sức mạnh trong phạm vi dữ liệu đã đo.** "
    "Thứ tự thời gian và quan hệ kế thừa trọng số được mô tả riêng. "
    "Một số bậc là mốc chẩn đoán hoặc bản chính thức cùng công thức, với thứ tự sức mạnh chưa xác định."
)
MATCH_METHOD = (
    "Thắng TB tính bằng trung bình tỷ lệ thắng khi mô hình cầm đỏ và tỷ lệ thua khi đối thủ cầm đỏ. "
    "Trận hòa không được tính là thắng. KTC là Wilson 95% cho mỗi hướng hoặc cho tổng số trận "
    "khi hai hướng có cùng cỡ mẫu. KTC phản ánh số trận đánh giá, còn các lượt có thể dùng lại seed bản đồ. "
    "Độ dao động giữa các lần train cần nhiều seed train riêng."
)
VDN_SOURCE = "[README nhánh VDN](https://github.com/ManhTanTran/battle_field/blob/90a7957/README.md)"
MAPPO_SOURCE = "[README nhánh MAPPO](https://github.com/ManhTanTran/battle_field/blob/6f421bf/README.md)"


def rung_table(family, by_id):
    if family == "value_based":
        rows = [
            ("v00d_vdn_hard35_old", "Cần mốc Hard với VDN cũ.",
             "Mốc đầu của dòng.", "Checkpoint cũ để đối chiếu. Giữ riêng kết quả khi gặp bot và khi gặp Staff Base.",
             "phù hợp với số liệu"),
            (None, "v00d yếu trước một số bot. Cần kiểm tra V tập trung và Munchausen.",
             f"Đối đầu v00d: {MISSING}. Trên Easy trước Staff Base, cả bản cuối và bản trung bình thắng "
             f"{outcome_text(0, 20)} khi cầm đỏ. Cầm xanh: {MISSING}. {VDN_SOURCE}",
             "Bước chẩn đoán: log ghi Q âm và tránh giao tranh. Kết quả Easy sụp không xác lập bậc mạnh hơn v00d.",
             "phù hợp với số liệu"),
            ("v00e_vdn_tau003_avg", "Munchausen τ=0,1 làm cấu hình Easy sụp trong lượt trên.",
             f"Đối đầu τ=0,1: {MISSING}. Trước Staff Base trên Easy, bản trung bình τ=0,03 thắng "
             f"{outcome_text(17, 20)} khi đỏ; bản trung bình τ=0,1 thắng {outcome_text(0, 20)} khi đỏ. "
             f"Cầm xanh: {MISSING}. {VDN_SOURCE}",
             "Hạ τ làm giảm độ lớn phần thưởng Munchausen. Số trước Staff Base phù hợp với cách giải thích này; "
             "lượt dò còn thử các thay đổi khác, với một seed mỗi cấu hình.", "phù hợp với số liệu"),
            ("v02_vdn", "Cần chọn checkpoint và lưu kết quả của lần chạy chính thức.",
             comparison_text(by_id["v02_vdn"], "v00e_vdn_tau003_avg", "../", name=True),
             "Lần chạy chính thức của công thức v00e. Chưa xác định bản nào mạnh hơn trong đấu đối đầu.",
             "giả thuyết"),
        ]
    else:
        rows = [
            ("x01c_mappo_heur_mix", "Cần mốc MAPPO dùng trộn heuristic và snapshot trong nghiên cứu riêng.",
             "Mốc đầu. Đối chiếu điều kiện H→H với v01 ở mục bên dưới.",
             "Code, cấu hình train và giao thức của nghiên cứu riêng khác mạch MAPPO self-play.", "phù hợp với số liệu"),
            ("v00c_mappo_chain_run2", "Mốc x01c chưa thiết lập được cầu nối sang self-play của mạch chính.",
             comparison_text(by_id["v00c_mappo_chain_run2"], "x01c_mappo_heur_mix", "../", name=True),
             f"v00c thử dùng lại checkpoint Easy và giảm LR, entropy khi sang Hard. {MAPPO_SOURCE}",
             "giả thuyết"),
            (V01, "v00c thua bản train riêng cũ trong đấu chéo Hard.",
             f"Đối đầu v00c: {MISSING}. Nguồn cũ ghi v00a thắng v00c bản cuối khoảng 79% trên 80 trận; "
             f"số từng phía và Wilson: {MISSING}. {MAPPO_SOURCE}",
             "Quay về công thức v00a. Kết quả của v00a chỉ giải thích lựa chọn công thức cho v01.",
             "phù hợp với số liệu"),
            ("v04a_mappo_league_plain", "v01 chỉ gặp self-play và bản cũ của chính lần train.",
             comparison_text(by_id["v04a_mappo_league_plain"], V01, "../"),
             "Checkpoint sau league đấu tốt hơn v01 trong giao thức này. v04a có thêm khoảng 35 phút train "
             "nên chưa tách được tác động riêng của league.", "phù hợp với số liệu"),
            ("v04b_mappo_league", "v04a mất nhiều quân trước base.",
             comparison_text(by_id["v04b_mappo_league"], "v04a_mappo_league_plain", "../"),
             "Thêm bot, thưởng giữ quân và đổi phạt chết trong cùng lượt. Đối đầu và S base tăng; "
             "S heuristic giảm từ 0,923 xuống 0,918. Chưa tách đóng góp từng thay đổi.", "có đối chứng"),
            ("v05c_mappo_league2", "v04b còn yếu trước một số checkpoint cũ.",
             comparison_text(by_id["v05c_mappo_league2"], "v04b_mappo_league", "../"),
             "League 9 thành viên và PFSP đi cùng thêm thời gian train. Checkpoint mạnh nhất trong mạch chính MAPPO; "
             "125,3 phút vượt ngân sách.", "phù hợp với số liệu"),
        ]
    lines = [
        "| Bậc | Phiên bản | Vấn đề bậc trước | Thay đổi | Kết quả so với bậc trước | Giải thích | Mức bằng chứng |",
        "|---:|---|---|---|---|---|---|",
    ]
    for rank, (version, problem, comparison, explanation, evidence) in enumerate(rows, 1):
        if version is None:
            label = "VDN Munchausen τ=0,1 (mốc chưa có ID)"
            change = "Easy 20 → Hard 30 phút; dùng V tập trung và Munchausen τ=0,1."
        else:
            cfg = by_id[version]
            if cfg["family"] != family or cfg["ladder_rank"] != rank:
                raise ValueError(f"Bậc trình bày không khớp config: {version}")
            label = f"[`{version}`](../experiments/configs/{version}.json)"
            change = ", ".join(cfg["changes"]) or cfg["summary"]
        lines.append(f"| {rank} | {label} | {problem} | {change} | {comparison} | {explanation} | {evidence} |")
    return lines


def heuristic_study():
    study = Path("experiments/results/mappo_heuristic_study")
    root = ROOT / study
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
        official = read_json(study / variant / "official.json")
        base = next(row["metrics"] for row in official["rows"]
                    if row["experiment"] == "hard_to_hard" and row["opponent"] == "base_policy")
        episodes = base["episodes"]
        wdl = " / ".join(str(round(episodes * base[key])) for key in ("win", "draw", "loss"))
        score = base["win"] + 0.5 * base["draw"]
        lines.append(
            f"| {label} | [Chính thức](../{study.as_posix()}/{variant}/official.json) | {wdl} | "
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
            f"| {label} | [Bổ sung](../{study.as_posix()}/{variant}/held_out_episodes.csv) | {wdl} | "
            f"{win:.1%} | {survival:.2f}% | {score:.3f} |"
        )
    lines += ["", f"[Kết quả Easy, phân tích theo seed và checkpoint](../{study.as_posix()}/README.md)."]
    return lines


def family_report(configs, family, by_id):
    title, _, reference = FAMILIES[family]
    lines = [
        f"# Tiến trình {title}", "", PRESENTATION, "",
        "Tự sinh bằng `python experiments/timeline.py`. [So sánh hai nhánh](TIEN_TRINH_THI_NGHIEM.md).", "",
        "## Các bậc trình bày", "", MATCH_METHOD, "",
        "Mức bằng chứng «có đối chứng» nói về kết quả của checkpoint trong giao thức đo chung. "
        "Giải thích nguyên nhân được giới hạn theo những yếu tố đã thay đổi trong từng lượt.", "",
        *rung_table(family, by_id), "",
    ]
    if family == "value_based":
        lines += [
            "## Mốc ngoài và ablation", "",
            "- `v00a_qmix` là checkpoint đồng đội, chưa có log train. Thứ tự sức mạnh so với v00d: **chưa đo**. "
            "[Kết quả trước hai heuristic](../experiments/results/v00a_qmix/arena_hard_50_per_side_seed76000000.json)",
            f"- Qua đối thủ chung, ablation VDN–QMIX chưa phân biệt được theo ngưỡng hai seed. {vdn_vs_qmix()} "
            "Kết quả đấu chéo đại diện cho bốn checkpoint đã chạy. [Báo cáo ablation](ABLATION_VDN_QMIX.md)",
            "- v09c đấu thêm 400 trận với v01, v04b, v05c và v08b. [Bảng QMIX v09c gặp MAPPO](TIEN_TRINH_THI_NGHIEM.md#qmix-v09c-gặp-mappo)",
            "- `v09e` bỏ loss riêng từng agent (`own_loss=0`) so với v09c, cùng seed train 1. S heuristic giảm từ "
            f"{metrics(by_id['v09c_qmix_s1'])[0][0]:.3f} xuống {metrics(by_id['v09e_qmix_noown_s1'])[0][0]:.3f}. "
            "Chưa đo đối đầu trực tiếp với v09c và chưa chạy VDN với `own_loss=0`. "
            "[Bảng đối chiếu](ABLATION_VDN_QMIX.md#qmix-seed-1-với-own_loss0)",
            "",
        ]
    else:
        lines += [
            "## Đối chiếu x01c và v01 qua Staff Base", "", x01c_official_context(by_id), "",
            "## Trước và sau giai đoạn league", "",
            "Mỗi cặp so checkpoint `/hard_avg` sau league với `/s1` ngay trước league, trong cùng lượt huấn luyện. "
            "Phép đo ghi nhận tổng thay đổi sau giai đoạn này, gồm cả thời gian train thêm.", "",
            *league_stage_table(), "",
            "## Ứng viên và các hướng đã loại", "",
            "v08b là ứng viên sau mạch chính. Giải cũ và lượt T4 trước v01 được giữ riêng. "
            "v08a/v08b từng đấu với `s1a`: SHA-256 của checkpoint lưu cục bộ khớp `s1.pt` sau 30 phút đầu của v06a. "
            "Chưa đo đối đầu với v06a bản cuối. "
            "[Log v06a](../experiments/results/v06a_mappo_l60_30_15/kaggle_log.txt) · "
            "[Log v08b](../experiments/results/v08b_mappo_lg3/kaggle_log.txt)", "",
            *snapshot_comparisons(), "",
            *heuristic_study(), "",
            "Các hướng v03a/b, v05d, v06a/b, v07a/b và v08a được giữ để đối chiếu. "
            "Chưa đo trực tiếp v03b–v03a và v07b–v07a.", "",
            "**Ngoại lệ v00a.** Cùng công thức với v01, v00a thắng 24/30 khi cầm xanh trước v01. "
            "Chiều v00a cầm đỏ: chưa đo ở lượt này. [Giải đấu một chiều](../experiments/results/v05c_mappo_league2/cheo.json)", "",
            "## Giới hạn và kiểm chứng phụ", "",
            "- Thời gian train khác nhau: v01 55,3 phút, v04a/b 90,3 phút và v05c 125,3 phút. "
            "Chưa có đối chứng train thêm cùng thời gian mà không dùng league. v04b thay nhiều yếu tố cùng lúc.",
            "- Đa số phiên bản có một seed train. v08b có một seed, dùng các checkpoint league train ngoài notebook "
            "và chỉ thắng v00b 2/30 khi cầm đỏ. [Đấu chéo v08b](../experiments/results/v08b_mappo_lg3/cheo.json)",
            "- Lanchester là kiểm chứng phụ. Bốn mô hình thắng 600/600 khi cầm đỏ trước ba preset nội bộ "
            "trong commit `c72353d`. Chưa xác nhận ai viết preset hoặc chúng có tương ứng với heuristic của đồng đội. "
            "[Mã preset](../bzrl/baselines/lanchester.py) · [Báo cáo CPU và T4](../experiments/results/lanchester_check/lanchester.md)", "",
        ]
    lines += [
        "## Chi tiết từng phiên bản", "",
        "Bảng chi tiết đối chiếu theo `parent` và mốc đã nộp của family. S heuristic và S base có nguồn riêng. "
        "Chỉ so S giữa các lượt dùng cùng giao thức.", "",
        *table(configs, reference), "",
        "## Quan hệ ý tưởng và trọng số", "",
        "Sơ đồ này dùng quan hệ trong config. Nét liền là `parent`; nét đứt là `init_from` khác parent.", "",
        *mermaid(configs), "",
    ]
    return lines


def index_report(by_id):
    lines = [
        "# Tiến trình thí nghiệm Battle Field", "", PRESENTATION, "",
        "Tự sinh bằng `python experiments/timeline.py`.", "",
        "## Tóm tắt", "",
        "- [Value-based](TIEN_TRINH_VALUE_BASED.md). VDN cấu hình cũ, bước chẩn đoán τ=0,1, τ=0,03 và v02 đã nộp. "
        "QMIX đồng đội là mốc ngoài, còn các lượt v09 là đối chứng.",
        "- [Policy-based](TIEN_TRINH_POLICY_BASED.md). Từ x01c và MAPPO nối tiếp đến v01 đã nộp, rồi các lượt league. "
        "v05c mạnh nhất trong mạch chính MAPPO và vượt 60 phút; v08b là ứng viên trong 60 phút.", "",
        "## So sánh hai nhánh", "",
        "So sánh checkpoint đã nộp v01 và v02. Hard → Hard trước Staff Base lấy từ Subtask A, cầm đỏ với 50 trận "
        "mỗi checkpoint và seed bắt đầu `20261216`. Hai cột S dùng nguồn riêng đã ghi trong bảng.", "",
        "| Nhánh | Bản nộp | Trước Staff Base H→H, cầm đỏ | Mất quân H→H | S heuristic | S base H→H | Phút train |",
        "|---|---|---|---:|---|---|---:|",
    ]
    for title, _, version in FAMILIES.values():
        cfg = by_id[version]
        row, _, file = official_hard(cfg)
        heuristic, base = (score_text(score, "../") for score in metrics(cfg))
        death = pct(row["metrics"]["death_pct"] / 100)
        lines.append(f"| {title} | `{version}` | {official_win(row)} {result_link(file, '../', 'Subtask A')} "
                     f"| {death} | {heuristic} | {base} | {minutes_text(cfg)} |")
    lines += [
        "",
        "League mới được thử ở policy-based trong tập thí nghiệm này. Bảng mô tả hai checkpoint cụ thể. "
        "Một seed train mỗi checkpoint và các quy trình train khác nhau giới hạn kết luận ở hai bản đã nộp.",
        "",
        "## QMIX v09c gặp MAPPO", "",
        "Hard, 50 trận mỗi phía, seed bản đồ bắt đầu `77000000`, suy luận trên CPU. "
        "v09c là checkpoint QMIX tốt hơn trong hai seed train đã chạy.", "",
        *qmix_vs_mappo(), "",
        "- **Trước v01:** benchmark T4 với seed bản đồ khác cho kết quả cùng chiều. "
        f"{comparison_text(by_id['v09c_qmix_s1'], V01, '../').split('<br>')[0]}",
        "- **Thứ hạng không bắc cầu.** v05c thắng v08b và v08b thắng v09c, "
        "còn v09c và v05c chưa phân biệt được. Cần đánh giá trên nhiều đối thủ thay vì một thứ hạng duy nhất.",
        "- **Chưa phải kết luận QMIX tốt hơn MAPPO.** v09d cùng công thức nhưng seed 2 cho kết quả trước v01: "
        f"{comparison_text(by_id['v09d_qmix_s2'], V01, '../')}. "
        "v09c cũng có S heuristic thấp hơn v01 và mất nhiều quân hơn trước Staff Base, "
        "dù S heuristic của hai bản đến từ hai lượt đo khác seed. Bản nộp giữ nguyên.",
        "",
    ]
    return lines


def main():
    configure_stdout()
    configs = load_configs()
    by_id = {cfg["id"]: cfg for cfg in configs}
    reports = {"TIEN_TRINH_THI_NGHIEM.md": index_report(by_id)}
    for family, (_, filename, _) in FAMILIES.items():
        reports[filename] = family_report(family_configs(configs, family), family, by_id)
    for filename, lines in reports.items():
        (ROOT / "docs" / filename).write_text("\n".join(lines), encoding="utf-8")
    print(f"Đã sinh {len(reports)} tài liệu cho {len(configs)} phiên bản.")


if __name__ == "__main__":
    main()
