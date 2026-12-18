"""2つの player の試合を、配置を変えて並列に回し、集計する。

陣営(Red / Blue)は試合ごとに入れ替える。player には ``players.PLAYERS`` の名前か、
``ckpt:<チェックポイントのパス>`` を指定する。チェックポイントは TokenAgent の陣営として学習側で推論し、
届いた観測をまとめて1回の推論にする。

    python -m acac.evaluation.arena benchmark_random benchmark_fixed -n 16 -w 8
    python -m acac.evaluation.arena ckpt:data/interim/bc/first/<日時>/best.pt benchmark_fixed
"""

import argparse
import json
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..training.env.batching import gather, requests_of, respond, send_responses
from ..training.env.matchmaking import MatchMaker
from ..training.env.players import PLAYERS
from ..training.env.score import TEAMS
from ..training.env.vec_env import VecEnv
from ..training.env.worker import team_of
from ..training.paths import INTERIM_DIR

NUM_FIGHTERS = 4
CHECKPOINT_PREFIX = "ckpt:"
# 開始直後のルール(agents/opening.py)を使うチェックポイント
OPENING_PREFIX = "open:"
# 開始直後のルールと場外のルール(agents/boundary.py)を使うチェックポイント
GUARD_PREFIX = "guard:"


@dataclass(frozen=True)
class Entrant:
    """試合に出すもの。

    Attributes:
        player: 対戦カードに書く player 名(``players.PLAYERS`` のキー)。
        label: 記録に使う名前。
        policy: 学習側で動かす Policy(``act`` を持つもの)。None ならワーカーの中で動く。
    """

    player: str
    label: str
    policy: Any = None


def make_entrant(spec: str, device: str = "cpu", deterministic: bool = False) -> Entrant:
    """player の指定から Entrant を作る。

    Args:
        spec: ``players.PLAYERS`` の名前か ``ckpt:<パス>``。
        device: チェックポイントの推論に使うデバイス。
        deterministic: チェックポイントの行動を代表値にするか。

    Returns:
        Entrant。

    Raises:
        ValueError: 名前が ``players.PLAYERS`` にない場合。
    """
    if spec.startswith((CHECKPOINT_PREFIX, OPENING_PREFIX, GUARD_PREFIX)):
        from ..policies.neural import NeuralPolicy

        path = Path(spec.split(":", 1)[1])
        policy = NeuralPolicy.load(path, device, deterministic)
        # 例: data/interim/bc/first/20261208-185301/best.pt → first-20261208-185301-best
        label = f"{path.parent.parent.name}-{path.parent.name}-{path.stem}-{policy.mode}"
        prefixes = {OPENING_PREFIX: "token_open", GUARD_PREFIX: "token_guard"}
        player = next((v for k, v in prefixes.items() if spec.startswith(k)), "token")
        return Entrant(player, label, policy)
    if spec not in PLAYERS:
        raise ValueError(f"不明な player: {spec}")
    return Entrant(spec, spec)


def run_matches(
    player: Entrant | str,
    opponent: Entrant | str,
    num_matches: int,
    num_workers: int,
    seed: int,
    log=print,
    max_wait: float = 0.005,
    env: VecEnv | None = None,
) -> list[dict[str, Any]]:
    """2つの player の試合を、陣営を入れ替えながら並列に回す。

    Args:
        player: 集計の主体になる player。文字列なら ``players.PLAYERS`` の名前。
        opponent: 相手の player。
        num_matches: 試合数。
        num_workers: ワーカーの数。
        seed: 対戦カードの seed。
        log: 途中経過を出す関数。
        max_wait: 観測をまとめるとき、最初の1件が届いてから待つ秒数の上限。
        env: 使い回すワーカー(PPO の学習中の評価など)。None なら num_workers 個を起動して、終わったら
            閉じる。渡したときは num_workers を使わない。

    Returns:
        試合ごとの結果。player が付いた陣営を "side" として足したもの。

    Raises:
        RuntimeError: ワーカーの失敗が試合数を超えた場合。
    """
    player = player if isinstance(player, Entrant) else make_entrant(player)
    opponent = opponent if isinstance(opponent, Entrant) else make_entrant(opponent)
    maker = MatchMaker(seed)
    cards = []
    for i in range(num_matches):
        side = TEAMS[i % 2]
        other = TEAMS[1 - i % 2]
        card = maker.make({side: player.player, other: opponent.player})
        card["side"] = side
        cards.append(card)

    def policies_of(card):
        entrants = {card["side"]: player}
        entrants[TEAMS[1 - TEAMS.index(card["side"])]] = opponent
        return {team: e.policy for team, e in entrants.items() if e.policy is not None}

    # 記憶を持つ Policy の記憶は (ワーカー, Agent) と試合の番号で引く。試合の番号はこの関数の中で
    # 数え直すので、前の呼び出しの記憶を消しておく
    for entrant in (player, opponent):
        if hasattr(entrant.policy, "reset"):
            entrant.policy.reset()
    results: list[dict[str, Any]] = []
    pending = list(reversed(cards))
    running: dict[int, dict[str, Any]] = {}
    # ワーカーごとの今の試合(何試合目か)と、その試合での観測の回数。古い応答を送らないために使う
    episodes: dict[int, int] = {}
    steps: dict[int, int] = {}
    failures = 0

    context = nullcontext(env) if env is not None else VecEnv(min(num_workers, num_matches))
    with context as env:

        def start(index):
            running[index] = pending.pop()
            episodes[index] = episodes.get(index, -1) + 1
            steps[index] = 0
            env.reset(index, running[index], remote=sorted(policies_of(running[index])))

        for index in range(min(env.num_workers, len(pending))):
            start(index)
        while running:
            requests = []
            for received in gather(env, env.num_workers, max_wait):
                index = received.index
                card = running[index]
                if received.output is None:
                    # 落ちた試合は、同じカードでやり直す
                    running.pop(index)
                    failures += 1
                    log(f"ワーカー {index} が失敗した。やり直す:\n{received.error}")
                    if failures > num_matches:
                        raise RuntimeError("失敗が多すぎる")
                    pending.append(card)
                elif received.output.done:
                    running.pop(index)
                    result = dict(received.output.result, side=card["side"])
                    results.append(result)
                    log(_format(result, len(results), num_matches))
                else:
                    requests += requests_of(received, episodes[index], steps[index], team_of)
                    continue
                if pending:
                    start(index)
            # 陣営は試合ごとに入れ替わるので、そのワーカーの今のカードで Policy を引く
            responses = respond(lambda r: policies_of(running[r.worker])[r.team], requests)
            send_responses(env, responses, episodes, steps)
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
    parser.add_argument("player", help="players.PLAYERS の名前か ckpt:<パス>")
    parser.add_argument("opponent", help="players.PLAYERS の名前か ckpt:<パス>")
    parser.add_argument("-n", "--num-matches", type=int, default=16)
    parser.add_argument("-w", "--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda", help="チェックポイントの推論のデバイス")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="チェックポイントの行動を代表値にする(既定は分布からサンプル)",
    )
    parser.add_argument("--out", type=Path, default=None, help="既定は data/interim/arena/")
    args = parser.parse_args()

    player = make_entrant(args.player, args.device, args.deterministic)
    opponent = make_entrant(args.opponent, args.device, args.deterministic)
    start = time.time()
    results = run_matches(player, opponent, args.num_matches, args.num_workers, args.seed)
    summary = summarize(results)
    summary["wall_seconds"] = time.time() - start
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    name = f"{player.label}_vs_{opponent.label}_s{args.seed}.json"
    out = args.out or INTERIM_DIR / "arena" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    # 行動の選び方は評価条件なので、結果に残す
    modes = {e.label: e.policy.mode for e in (player, opponent) if e.policy is not None}
    out.write_text(json.dumps({"args": vars(args) | {"out": str(out)}, "modes": modes,
                               "summary": summary,
                               "results": results}, indent=2, ensure_ascii=False))  # fmt: skip
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
