"""BenchMark どうしの試合を並列に回し、BC の教師データを集める。

    python -m acac.training.bc.collect <名前> -n 1000 -w 12

保存先は ``data/processed/bc/<名前>/``。試合ごとに ``<試合 ID>.npz`` を1つ作り、集め方の設定を
``collection.json`` に残す。

- 試合 ID と対戦カードは、親プロセスが seed と試合の番号から決める。同じ設定で再実行すると同じカードになる
- 再実行では、読み込めて形式の版と試合 ID が合うファイルを完了済みとして飛ばす。壊れたファイルは集め直す
- 1つの保存先には、同時に1つの collect だけを動かす(同じ試合 ID を別のプロセスが書かないため)
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from ..env.matchmaking import MatchMaker
from ..env.vec_env import VecEnv
from ..paths import PROCESSED_DIR
from .dataset import FORMAT_VERSION, load_match

# 対戦の組み合わせ。陣営も入れ替えて、試合の番号の順に繰り返す
PAIRINGS = (
    {"Blue": "benchmark_fixed", "Red": "benchmark_fixed"},
    {"Blue": "benchmark_fixed", "Red": "benchmark_random"},
    {"Blue": "benchmark_random", "Red": "benchmark_fixed"},
    {"Blue": "benchmark_random", "Red": "benchmark_random"},
)


def match_id(index: int) -> str:
    """試合の番号から試合 ID を作る。

    Args:
        index: 試合の番号(0 から)。

    Returns:
        試合 ID。ファイル名にも使う。
    """
    return f"m{index:06d}"


def make_cards(num_matches: int, seed: int) -> list[dict[str, Any]]:
    """試合 ID を付けた対戦カードを作る。

    Args:
        num_matches: 試合数。
        seed: 対戦カードの seed。

    Returns:
        試合の番号の順の対戦カード。
    """
    maker = MatchMaker(seed)
    cards = []
    for index in range(num_matches):
        card = maker.make(PAIRINGS[index % len(PAIRINGS)])
        card["match_id"] = match_id(index)
        cards.append(card)
    return cards


def is_complete(path: Path, expected_id: str) -> bool:
    """保存済みの試合ファイルを、完了済みとして扱えるかを返す。

    Args:
        path: 試合ファイル。
        expected_id: その場所にあるべき試合 ID。

    Returns:
        読み込めて、形式の版と試合 ID が合えば True。
    """
    if not path.exists():
        return False
    try:
        data = load_match(path)
    except Exception:
        return False
    return data.meta.get("match_id") == expected_id


def prepare(out_dir: Path, settings: dict[str, Any]) -> None:
    """保存先を用意する。設定が前回と違う場合は止める。

    Args:
        out_dir: 保存先。
        settings: 集め方の設定(``collection.json`` に保存する)。

    Raises:
        ValueError: 保存先に、違う設定で集めたデータがある場合や、試合数を減らそうとした場合。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "collection.json"
    if path.exists():
        previous = json.loads(path.read_text())
        # 試合数だけは増やしてよい(同じ seed なら前の試合のカードは変わらない)
        keys = set(previous) | set(settings)
        changed = sorted(k for k in keys - {"num_matches"} if previous.get(k) != settings.get(k))
        if changed:
            raise ValueError(f"{out_dir} は違う設定で集めたデータ: {changed}")
        # 減らすと、設定の試合数より多いファイルが保存先に残る
        if settings["num_matches"] < previous["num_matches"]:
            raise ValueError(
                f"試合数は減らせない: 前回 {previous['num_matches']}、今回 {settings['num_matches']}"
            )
    path.write_text(json.dumps(settings, indent=2, ensure_ascii=False))
    # 前回の中断で残った一時ファイル。完了済みのファイルとは名前が違うので読まれないが、片付ける
    for tmp in out_dir.glob("*.tmp"):
        tmp.unlink()


def collect(out_dir: Path, num_matches: int, num_workers: int, seed: int, log=print) -> int:
    """試合を並列に回して保存する。完了済みの試合は飛ばす。

    Args:
        out_dir: 保存先。
        num_matches: 試合数。
        num_workers: ワーカーの数。
        seed: 対戦カードの seed。
        log: 途中経過を出す関数。

    Returns:
        今回保存した試合の数。

    Raises:
        RuntimeError: ワーカーの失敗が試合数を超えた場合。
    """
    settings = {
        "format_version": FORMAT_VERSION,
        "seed": seed,
        "num_matches": num_matches,
        "pairings": list(PAIRINGS),
    }
    prepare(out_dir, settings)
    cards = make_cards(num_matches, seed)
    pending = [c for c in cards if not is_complete(out_dir / f"{c['match_id']}.npz", c["match_id"])]
    log(f"{num_matches} 試合のうち {num_matches - len(pending)} 試合は完了済み")
    if not pending:
        return 0

    pending.reverse()
    running: dict[int, dict[str, Any]] = {}
    saved = failures = 0
    start = time.time()

    def launch(env, index):
        running[index] = card = pending.pop()
        env.reset(index, card, remote=[], record_to=str(out_dir / f"{card['match_id']}.npz"))

    total = len(pending)
    with VecEnv(min(num_workers, total)) as env:
        for index in range(env.num_workers):
            launch(env, index)
        while running:
            for received in env.receive():
                card = running.pop(received.index)
                if received.output is None:
                    failures += 1
                    log(f"{card['match_id']} が失敗した。やり直す:\n{received.error}")
                    if failures > total:
                        raise RuntimeError("失敗が多すぎる")
                    pending.append(card)
                else:
                    saved += 1
                    result = received.output.result
                    log(
                        f"[{saved}/{total}] {card['match_id']} {result['end_reason']} "
                        f"{result['elapsed']:.0f}s ({time.time() - start:.0f}s 経過)"
                    )
                if pending:
                    launch(env, received.index)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="保存先 data/processed/bc/<name>/ の名前")
    parser.add_argument("-n", "--num-matches", type=int, default=100)
    parser.add_argument("-w", "--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    collect(PROCESSED_DIR / "bc" / args.name, args.num_matches, args.num_workers, args.seed)


if __name__ == "__main__":
    main()
