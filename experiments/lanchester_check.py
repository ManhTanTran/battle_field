"""Kiểm chứng Lanchester hai phía trên Hard, chỉ chạy suy luận.

    python experiments/lanchester_check.py
    python experiments/lanchester_check.py --revision <commit-chứa-checkpoint>
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.request import urlopen

import torch

from benchmark import ROOT, SEED, load_checkpoint_bytes, summary
from bzrl.baselines.bots import make_bots
from bzrl.baselines.heuristics import make_heuristics
from bzrl.baselines.lanchester import PRESETS, make_lanchester
from bzrl.eval.measure import play
from bzrl.eval.official_eval import DEVICE


MODELS = ("v01_mappo", "v02_vdn", "v05c_mappo_league2", "v08b_mappo_lg3")
OPPONENTS = (*PRESETS, "rush", "focus")
SIDES = ("red", "blue")
REPEAT = "lanchester_balanced"
REPEAT_SEED = SEED + 100_000
OUTPUT = ROOT / "experiments" / "results" / "lanchester_check"


def checkpoint(model, revision):
    path = f"models/{model}/hard.pt"
    if revision is None:
        return (ROOT / path).read_bytes()
    url = f"https://raw.githubusercontent.com/ManhTanTran/battle_field/{revision}/{path}"
    with urlopen(url, timeout=60) as response:
        return response.read()


def scripted(name, seed_offset=0):
    if name == "rush":
        return make_bots(seed=1 + seed_offset)[name]
    if name == "focus":
        return make_heuristics(seed=2 + seed_offset)[name]
    return make_lanchester(seed=3 + seed_offset)[name]


def measure(red, blue, n, seed, perspective):
    start = time.perf_counter()
    torch.manual_seed(seed)
    row = summary(play(red, blue, "hard", n, seed, perspective=perspective))
    row["seconds"] = round(time.perf_counter() - start, 2)
    return row


def model_row(model, opponent, side, n, seed):
    bot = scripted(opponent, int(seed != SEED) * 10)
    red, blue = (model, bot) if side == "red" else (bot, model)
    return measure(red, blue, n, seed, side)


def log(red, blue, perspective, row):
    print(f"{red} (đỏ) – {blue} (xanh) | góc nhìn {perspective}: thắng {row['win']:.0%}, "
          f"chết {row['death_pct']:.1f}%, S {row['score']:.3f} [{row['seconds']:.1f}s]", flush=True)


def save_json(output, data):
    path = output / "lanchester.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def metric(row):
    return f"{row['win']:.0%} / {row['death_pct']:.1f}% / {row['score']:.3f}"


def make_table(headers, rows):
    return ["| " + " | ".join(row) + " |" for row in (headers, ["---"] * len(headers), *rows)]


def write_markdown(output, data):
    desc = [
        "# Kiểm chứng Lanchester trên Hard",
        "",
        f"Mỗi ô dùng {data['matches_per_pair']} trận. Giá trị lần lượt là tỷ lệ thắng, tỷ lệ quân "
        "chết và điểm S. Cột đỏ/xanh chỉ phía của mô hình. Mỗi ô tính thống kê từ phía mô hình.",
        f"Seed chính `{data['seed']}`. Thiết bị suy luận `{data['device_name']}`. "
        f"Tổng thời gian đánh giá {data['seconds']:.1f} giây.",
        "Các cặp chính dùng chung dải seed bản đồ. Mỗi trận giới hạn 500 lượt. Mô hình lấy mẫu hành động "
        "từ logits của checkpoint. Tỷ lệ quân chết tính trên 81 quân ban đầu mỗi trận.",
        "Điểm S = 0.8 × (W + 0.5 × D) + 0.2 × (kill% − death% + 100) / 200, "
        "với W và D là tỷ lệ thắng và hòa trong [0, 1].",
        "",
    ]
    labels = {"red": "đỏ", "blue": "xanh"}
    for heading, opponents in (("Lanchester", PRESETS), ("Đối chứng", ("rush", "focus"))):
        columns = [(opp, side) for opp in opponents for side in SIDES]
        desc.extend([f"## {heading}", ""])
        desc.extend(make_table(
            ["Mô hình", *[f"{opp.removeprefix('lanchester_')} {labels[side]}" for opp, side in columns]],
            [[model, *[metric(pairs[opp][side]) for opp, side in columns]]
             for model, pairs in data["models"].items()],
        ))
        desc.append("")
    desc.extend(["## Đấu giữa các heuristic", "", "Các chỉ số dưới đây tính theo phía đỏ.", ""])
    desc.extend(make_table(
        ["Đỏ", "Xanh", "Thắng / chết / S của đỏ"],
        [[row["red"], row["blue"], metric(row)] for row in data["scripted_matches"]],
    ))
    desc.extend(["", "## Kiểm tra seed khác", "",
                 f"Preset `{REPEAT}` chạy lại với seed `{data['repeat_seed']}`. Δ là giá trị "
                 "ở lần chạy lại trừ giá trị ở lần đầu.", ""])
    rows = []
    for model, pairs in data["repeat"].items():
        for side, row in pairs.items():
            original = data["models"][model][REPEAT][side]
            rows.append([model, labels[side], metric(row),
                         f"{100 * (row['win'] - original['win']):+.0f} đpt",
                         f"{row['score'] - original['score']:+.3f}"])
    desc.extend(make_table(["Mô hình", "Phía", "Thắng / chết / S", "Δ thắng", "Δ S"], rows))
    if data["replays"]:
        desc.extend(["", "## Trận ghi lại từ môi trường chính thức", ""])
        for replay in data["replays"]:
            desc.append(f"- {replay['model']} đỏ gặp {replay['opponent']} xanh, seed {replay['seed']}. "
                        f"Đỏ mất {replay['stats']['red_deaths']} quân và hạ "
                        f"{replay['stats']['red_kills']} quân. [GIF]({replay['gif']}) · [Ảnh]({replay['png']}).")
    (output / "lanchester.md").write_text("\n".join(desc) + "\n", encoding="utf-8")


def record_losses(models, data, output):
    import battle_zones as bz
    from PIL import Image
    from bzrl.eval.official_eval import run_episode

    # Chọn tối đa hai mô hình đỏ có tỷ lệ thua quá nửa trước một preset.
    candidates = []
    for model, pairs in data["models"].items():
        for name in PRESETS:
            row = pairs[name]["red"]
            if row["loss"] > 0.5:
                candidates.append((row["score"], model, name))

    for _, model, opponent in sorted(candidates)[:2]:
        env = bz.parallel_env("hard", max_cycles=500)
        try:
            for seed in range(SEED, SEED + 10):
                torch.manual_seed(seed)
                stats, frames = run_episode(env, models[model], scripted(opponent), seed, record=True)
                if stats["winner"] == "blue":
                    break
            else:
                continue
        finally:
            env.close()
        name = f"{model}_{opponent}_{seed}"
        images = [Image.fromarray(frame) for frame in frames[::4]]
        images.append(Image.fromarray(frames[-1]))
        images[0].save(output / f"{name}.gif", save_all=True, append_images=images[1:],
                       loop=0, duration=110, optimize=True)
        images[-1].save(output / f"{name}.png")
        data["replays"].append(dict(model=model, opponent=opponent, seed=seed, stats=stats,
                                    gif=f"{name}.gif", png=f"{name}.png"))


def head_to_head(n, revision, output):
    """Đấu đúng hai checkpoint hard.pt, giữ cùng dải seed khi đổi phía."""
    if DEVICE != "cuda" or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Đánh giá đối đầu này yêu cầu GPU Tesla T4.")

    start = time.perf_counter()
    names = ("v08b_mappo_lg3", "v01_mappo")
    data = dict(setting="hard", matches_per_side=n, seed=SEED, revision=revision,
                device=DEVICE, device_name=torch.cuda.get_device_name(),
                torch_version=torch.__version__, checkpoint_sha256={}, matches=[])
    models = {}
    for name in names:
        raw = checkpoint(name, revision)
        data["checkpoint_sha256"][name] = hashlib.sha256(raw).hexdigest()
        models[name] = load_checkpoint_bytes(raw)

    print(f"Hard, {n} trận mỗi phía, {data['device_name']}, seed {SEED}–{SEED + n - 1}", flush=True)
    for red, blue in (names, names[::-1]):
        row = measure(models[red], models[blue], n, SEED, "red")
        log(red, blue, "red", row)
        data["matches"].append(dict(red=red, blue=blue, **row))

    data["seconds"] = round(time.perf_counter() - start, 2)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "v08b_vs_v01_t4.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Hoàn tất sau {data['seconds']:.1f} giây. Đã lưu {path}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--head-to-head", action="store_true", help="Chỉ đấu v08b hard.pt với v01 hard.pt trên T4")
    parser.add_argument("--revision", help="Commit GitHub chứa các checkpoint, dùng trên Kaggle")
    args = parser.parse_args()
    if args.n < 1 or (args.revision and not re.fullmatch(r"[0-9a-f]{40}", args.revision)):
        parser.error("Cần ít nhất một trận và SHA commit đủ 40 ký tự nếu có --revision.")

    torch.set_num_threads(1)
    if args.head_to_head:
        head_to_head(args.n, args.revision, args.out)
        return

    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    data = dict(setting="hard", matches_per_pair=args.n, seed=SEED, repeat_seed=REPEAT_SEED,
                revision=args.revision, device=DEVICE,
                device_name=torch.cuda.get_device_name() if DEVICE == "cuda" else "CPU",
                torch_version=torch.__version__, presets=PRESETS, checkpoint_sha256={}, models={},
                scripted_matches=[], repeat={}, replays=[], complete=False)
    models = {}
    for model in MODELS:
        raw = checkpoint(model, args.revision)
        data["checkpoint_sha256"][model] = hashlib.sha256(raw).hexdigest()
        models[model] = load_checkpoint_bytes(raw)

    print(f"Hard, {args.n} trận mỗi cặp, {data['device_name']}", flush=True)
    for name, model in models.items():
        pairs = data["models"][name] = {}
        for opponent in OPPONENTS:
            pairs[opponent] = {}
            for side in SIDES:
                row = pairs[opponent][side] = model_row(model, opponent, side, args.n, SEED)
                red, blue = (name, opponent) if side == "red" else (opponent, name)
                log(red, blue, side, row)
                save_json(args.out, data)

    pairings = [("rush", "rush")]
    for name in PRESETS:
        pairings.extend([(name, "rush"), ("rush", name), (name, name)])
    for red, blue in pairings:
        row = measure(scripted(red), scripted(blue), args.n, SEED, "red")
        data["scripted_matches"].append(dict(red=red, blue=blue, **row))
        log(red, blue, "red", row)
        save_json(args.out, data)

    for name, model in models.items():
        data["repeat"][name] = {}
        for side in SIDES:
            row = data["repeat"][name][side] = model_row(model, REPEAT, side, args.n, REPEAT_SEED)
            red, blue = (name, REPEAT) if side == "red" else (REPEAT, name)
            log(red, blue, side, row)
            save_json(args.out, data)

    record_losses(models, data, args.out)
    data["seconds"] = round(time.perf_counter() - start, 2)
    data["complete"] = True
    write_markdown(args.out, data)
    save_json(args.out, data)
    print(f"Hoàn tất sau {data['seconds']:.1f} giây", flush=True)


if __name__ == "__main__":
    main()
