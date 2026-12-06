"""2つの player の試合を、配置を変えて並列に回し、集計する。

陣営(Red / Blue)は試合ごとに入れ替える。

    python -m acac.evaluation.arena benchmark_random benchmark_fixed -n 16 -w 8
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ..training.env.matchmaking import MatchMaker
from ..training.env.players import PLAYERS
from ..training.env.score import TEAMS
from ..training.env.vec_env import VecEnv
from ..training.paths import INTERIM_DIR

NUM_FIGHTERS = 4


def run_matches(
    player: str, opponent: str, num_matches: int, num_workers: int, seed: int, log=print
) -> list[dict[str, Any]]:
    """2つの player の試合を、陣営を入れ替えながら並列に回す。

    Args:
        player: 集計の主体になる player 名。
        opponent: 相手の player 名。
        num_matches: 試合数。
        num_workers: ワーカーの数。
        seed: 対戦カードの seed。
        log: 途中経過を出す関数。

    Returns:
        試合ごとの結果。player が付いた陣営を "side" として足したもの。

    Raises:
        RuntimeError: ワーカーの失敗が試合数を超えた場合。
    """
    maker = MatchMaker(seed)
    cards = []
    for i in range(num_matches):
        side = TEAMS[i % 2]
        other = TEAMS[1 - i % 2]
        card = maker.make({side: player, other: opponent})
        card["side"] = side
        cards.append(card)

    results: list[dict[str, Any]] = []
    pending = list(reversed(cards))
    running: dict[int, dict[str, Any]] = {}
    failures = 0
    with VecEnv(min(num_workers, num_matches)) as env:
        for index in range(env.num_workers):
            running[index] = pending.pop()
            env.reset(index, running[index], remote=[])
        while running:
            for received in env.receive():
                card = running.pop(received.index)
                if received.output is None:
                    # 落ちた試合は、同じカードでやり直す
                    failures += 1
                    log(f"ワーカー {received.index} が失敗した。やり直す:\n{received.error}")
                    if failures > num_matches:
                        raise RuntimeError("失敗が多すぎる")
                    pending.append(card)
                else:
                    result = dict(received.output.result, side=card["side"])
                    results.append(result)
                    log(_format(result, len(results), num_matches))
                if pending:
                    running[received.index] = pending.pop()
                    env.reset(received.index, running[received.index], remote=[])
    return results


def _format(result, done, total) -> str:
    side = result["side"]
    return (
        f"[{done}/{total}] {side}: {result['scores'][side]:.3f} "
        f"{result['end_reason']} {result['elapsed']:.0f}s"
    )


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """player(結果の "side" の陣営)から見て集計する。

    Args:
        results: run_matches の結果。

    Returns:
        平均得点、勝敗、命中率などの集計。
    """
    total = len(results)
    if total == 0:
        return {"matches": 0}
    scores, outcomes, endings = [], Counter(), Counter()
    hits = launched = enemy_hits = enemy_launched = kills = losses = 0
    for r in results:
        me, other = r["side"], TEAMS[1 - TEAMS.index(r["side"])]
        scores.append(r["scores"][me])
        outcome = "win" if r["winner"] == me else "loss" if r["winner"] == other else "draw"
        outcomes[outcome] += 1
        endings[f"{r['end_reason']}:{outcome}"] += 1
        hits += r["hits"][me]
        launched += r["launched"][me]
        enemy_hits += r["hits"][other]
        enemy_launched += r["launched"][other]
        kills += NUM_FIGHTERS - r["alive"][other]
        losses += NUM_FIGHTERS - r["alive"][me]
    mean = sum(scores) / total
    std = (sum((s - mean) ** 2 for s in scores) / max(total - 1, 1)) ** 0.5
    return {
        "matches": total,
        "mean_score": mean,
        "stderr": std / total**0.5,
        "win": outcomes["win"],
        "draw": outcomes["draw"],
        "loss": outcomes["loss"],
        "endings": dict(sorted(endings.items())),
        # 命中数には護衛対象機への命中も含む(得点の命中率と同じ数え方)
        "accuracy": hits / launched if launched else None,
        "launched_per_match": launched / total,
        "enemy_accuracy": enemy_hits / enemy_launched if enemy_launched else None,
        "kills_per_match": kills / total,
        "losses_per_match": losses / total,
        "mean_elapsed": sum(r["elapsed"] for r in results) / total,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("player", choices=sorted(PLAYERS))
    parser.add_argument("opponent", choices=sorted(PLAYERS))
    parser.add_argument("-n", "--num-matches", type=int, default=16)
    parser.add_argument("-w", "--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="既定は data/interim/arena/")
    args = parser.parse_args()

    start = time.time()
    results = run_matches(args.player, args.opponent, args.num_matches, args.num_workers, args.seed)
    summary = summarize(results)
    summary["wall_seconds"] = time.time() - start
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    out = args.out or INTERIM_DIR / "arena" / f"{args.player}_vs_{args.opponent}_s{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args) | {"out": str(out)}, "summary": summary,
                               "results": results}, indent=2, ensure_ascii=False))  # fmt: skip
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
