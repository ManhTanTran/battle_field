"""Đánh giá checkpoint QMIX trước hai heuristic, đổi phe với cùng seed.

    python experiments/qmix_arena.py --quick    # Hard, 1 trận mỗi phe, tối đa 60 bước
    python experiments/qmix_arena.py --setting easy --n 50
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QMIX_ID = "v00a_qmix"


def main():
    if sys.platform == "win32":
        # Khi đầu ra được chuyển hướng, Python trên Windows có thể dùng CP1252.
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--setting", choices=["easy", "hard"], default="hard", help="Map đánh giá")
    parser.add_argument("--n", type=int, default=50, help="Số trận mỗi phe và mỗi đối thủ")
    parser.add_argument("--quick", action="store_true", help="Chạy 1 trận mỗi phe, tối đa 60 bước")
    parser.add_argument("--out", type=Path, help="Đường dẫn lưu báo cáo JSON")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n phải lớn hơn hoặc bằng 1")

    import torch
    from bzrl.baselines.arena import DefensiveHeuristicPolicy, HeuristicPolicy
    from bzrl.eval.measure import play
    from experiments.benchmark import SEED, load_checkpoint_bytes

    opponents = {
        "attack": (HeuristicPolicy, 11),
        "defense": (DefensiveHeuristicPolicy, 22),
    }

    config_path = ROOT / "experiments" / "configs" / f"{QMIX_ID}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weights = config["weights" if args.setting == "hard" else "weights_easy"]
    checkpoint = (ROOT / weights).read_bytes()
    policy = load_checkpoint_bytes(checkpoint)
    n, max_cycles = (1, 60) if args.quick else (args.n, 500)

    report = {
        "id": QMIX_ID,
        "setting": args.setting,
        "weights": weights,
        "weights_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "seed": SEED,
        "matches_per_side": n,
        "max_cycles": max_cycles,
        "opponents": {},
    }
    for name, (heuristic, opponent_seed) in opponents.items():
        matchup = {"seed": opponent_seed}
        for side, label in (("red", "đỏ"), ("blue", "xanh")):
            torch.manual_seed(SEED)
            opponent = heuristic(seed=opponent_seed)
            red, blue = (policy, opponent) if side == "red" else (opponent, policy)
            row = play(red, blue, args.setting, n, seed=SEED, max_cycles=max_cycles, perspective=side)
            matchup[side] = row
            print(f"QMIX gặp {name}, cầm {label} | thắng {row['win']:.0%}, hòa {row['draw']:.0%}, "
                  f"thua {row['loss']:.0%} | hạ {row['kill_pct']:.1f}%, mất {row['death_pct']:.1f}% quân",
                  flush=True)
        report["opponents"][name] = matchup

    run = "arena_smoke" if args.quick else "arena"
    out = args.out or ROOT / config["results_dir"] / f"{run}_{args.setting}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Đã lưu kết quả tại {out}", flush=True)


if __name__ == "__main__":
    main()
