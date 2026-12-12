"""Standard benchmark of one version: the same opponents, seeds and score for every version, so results compare.

    python experiments/benchmark.py v08b_mappo_lg3                       # weights from its config
    python experiments/benchmark.py v09_new --weights hard.pt --n 50 --base /path/base_policy_hard.pt
    python experiments/benchmark.py v09_new --weights hard.pt --quick    # 6 matches per pair, smoke test

The candidate plays red on Hard (as in Subtask B) against:
  * the scripted baselines: bots rush/hold3/retreat and heuristics focus/phalanx/kite/ambush/flank
  * the Lanchester presets (reported separately)
  * the base policy, if --base is given (evaluation only, never for training or checkpoint choice)
  * the reference versions: every config with status "adopted" or "candidate" (and "pool" with --pool),
    head-to-head on both sides (candidate red vs ref blue, then ref red vs candidate blue)
Writes experiments/results/<id>/benchmark.json; experiments/leaderboard.py then rebuilds LEADERBOARD.md.
Score of a pair: S = 0.8 (W + 0.5 D) + 0.2 (kill% - death% + 100) / 200 (Subtask B formula).
"""
import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bzrl.baselines.bots import make_bots
from bzrl.baselines.heuristics import make_heuristics
from bzrl.baselines.lanchester import PRESETS as LANCHESTER_PRESETS, make_lanchester
from bzrl.eval.measure import play
from bzrl.eval.tournament import score

SEED = 76_000_000                       # benchmark seeds; the official evaluation uses 20_261_216 and up
BOTS, HEURISTICS = ("rush", "hold3", "retreat"), ("focus", "phalanx", "kite", "ambush", "flank")
LANCHESTER = tuple(LANCHESTER_PRESETS)


def configs():
    return {json.loads(p.read_text(encoding="utf-8"))["id"]: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((ROOT / "experiments" / "configs").glob("*.json"))}


def load(path):
    with open(path, "rb") as f:
        return load_checkpoint_bytes(f.read())


def load_checkpoint_bytes(data):
    import io
    import torch
    from bzrl.eval.official_eval import DEVICE, TorchPolicy
    # torch.jit.load không đọc được một số đường dẫn Unicode trên Windows.
    return TorchPolicy(torch.jit.load(io.BytesIO(data), map_location=DEVICE))


def summary(r):
    r = {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in r.items()}
    r["score"] = score(r)
    return r


def head_to_head(me, other, n):
    red = summary(play(me, other, "hard", n, seed=SEED))
    blue = summary(play(other, me, "hard", n, seed=SEED))
    return dict(win_as_red=red["win"], ref_win_as_red=blue["win"], S_as_red=red["score"], red=red, blue=blue)


def cross(ids, n, out, cfg):
    actors = {i: load(ROOT / cfg[i]["weights"]) for i in ids}
    pairs = []
    for first, second in combinations(ids, 2):
        result = head_to_head(actors[first], actors[second], n)
        pairs.append(dict(first=first, second=second, **result))
        print(f"{first} và {second} | thắng khi cầm đỏ: {result['win_as_red']:.0%} / "
              f"{result['ref_win_as_red']:.0%}", flush=True)
    path = Path(out) if out else ROOT / "experiments/results/v09_cross/benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(setting="hard", seed=SEED, matches_per_side=n, pairs=pairs), indent=2),
                    encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id", nargs="?", help="version id (experiments/configs/<id>.json, or a new id with --weights)")
    ap.add_argument("--cross", nargs="+", help="đấu chéo mỗi cặp một lần, đổi bên đỏ và xanh")
    ap.add_argument("--weights", help=".pt of the version (default: the config's weights)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--quick", action="store_true", help="6 matches per pair")
    ap.add_argument("--base", help="base_policy_hard.pt (evaluation only)")
    ap.add_argument("--refs", nargs="*", help="reference version ids (default: adopted + candidate)")
    ap.add_argument("--pool", action="store_true", help="also play the development pool (status pool)")
    ap.add_argument("--out", help="default: experiments/results/<id>/benchmark.json")
    a = ap.parse_args()
    n = 6 if a.quick else a.n
    cfg = configs()
    if a.cross:
        if a.id or len(set(a.cross)) != len(a.cross) or len(a.cross) < 2:
            ap.error("--cross cần ít nhất hai ID khác nhau và không nhận ID riêng")
        return cross(a.cross, n, a.out, cfg)
    if not a.id:
        ap.error("cần ID phiên bản hoặc --cross")
    weights = a.weights or cfg[a.id]["weights"]
    if not weights:
        sys.exit(f"{a.id}: no weights in its config, pass --weights")
    me = load(ROOT / weights if not Path(weights).is_absolute() and (ROOT / weights).exists() else weights)

    statuses = {"adopted", "candidate"} | ({"pool"} if a.pool else set())
    refs = a.refs if a.refs is not None else [k for k, c in cfg.items() if c["status"] in statuses and c.get("weights")]
    refs = [r for r in refs if r != a.id]
    opps = {k: v for k, v in {**make_bots(seed=1), **make_heuristics(seed=2)}.items() if k in BOTS + HEURISTICS}
    if a.base:
        opps["base"] = load(a.base)

    t0, rows, h2h = time.time(), {}, {}
    for name, opp in opps.items():
        rows[name] = summary(play(me, opp, "hard", n, seed=SEED))
        print(f"  {a.id} vs {name:24s} win {100 * rows[name]['win']:5.1f}% death {rows[name]['death_pct']:5.1f}%"
              f" S {rows[name]['score']:.3f}  [{time.time() - t0:.0f}s]", flush=True)
    for ref in refs:
        other = load(ROOT / cfg[ref]["weights"])
        h2h[ref] = row = head_to_head(me, other, n)
        print(f"  {a.id} vs {ref:24s} as red win {100 * row['win_as_red']:5.1f}% | {ref} as red wins {100 * row['ref_win_as_red']:5.1f}%"
              f"  [{time.time() - t0:.0f}s]", flush=True)

    # Chạy cuối để giữ nguyên thứ tự tiêu thụ RNG của benchmark cũ.
    for name, opp in make_lanchester(seed=3).items():
        rows[name] = summary(play(me, opp, "hard", n, seed=SEED))
        print(f"  {a.id} vs {name:24s} win {100 * rows[name]['win']:5.1f}% death {rows[name]['death_pct']:5.1f}%"
              f" S {rows[name]['score']:.3f}  [{time.time() - t0:.0f}s]", flush=True)

    mean = lambda keys: float(np.mean([rows[k]["score"] for k in keys if k in rows])) if any(k in rows for k in keys) else None
    out = dict(id=a.id, weights=str(weights), matches_per_pair=n, seed=SEED, setting="hard", candidate_side="red",
               summary=dict(bots_S=mean(BOTS), heur_S=mean(HEURISTICS), lanchester_S=mean(LANCHESTER),
                            base_S=rows["base"]["score"] if "base" in rows else None,
                            base_death=rows["base"]["death_pct"] if "base" in rows else None,
                            h2h_win_as_red={k: v["win_as_red"] for k, v in h2h.items()},
                            h2h_ref_win_as_red={k: v["ref_win_as_red"] for k, v in h2h.items()}),
               rows=rows, h2h=h2h, seconds=time.time() - t0)
    path = Path(a.out) if a.out else ROOT / "experiments" / "results" / a.id / "benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    s = out["summary"]
    print(f"\n{a.id}: bots S {s['bots_S']:.3f} | heuristics S {s['heur_S']:.3f} | Lanchester S {s['lanchester_S']:.3f} | base S {s['base_S']}"
          f" | h2h as red {s['h2h_win_as_red']}\nsaved {path}")


if __name__ == "__main__":
    main()
