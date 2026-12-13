"""PPO の対戦相手を選ぶ。自己対戦、過去のチェックポイント(プール)、固定の anchor、BenchMark。"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...evaluation.arena import Entrant
from ..env.players import PLAYERS
from .rollout import SELF_PLAY


@dataclass
class LeagueConfig:
    """相手の割合とプールの大きさ。

    Attributes:
        self_play: 自己対戦の割合。
        pool: 過去のチェックポイントの割合。プールが空の間は自己対戦にする。
        anchor: anchor(BC のモデル)の割合。
        pool_size: 相手として選ぶ、新しいほうからのチェックポイントの数。
        benchmark: BenchMark(ワーカーの中で動くルールベースの相手)の割合。BenchMark との試合では、
            学習の記録は学習中のモデルの陣営の分だけ(自己対戦の半分)になる。
        benchmark_players: BenchMark の player 名(``players.PLAYERS`` のキー)。試合ごとに一様に選ぶ。
    """

    self_play: float = 0.5
    pool: float = 0.3
    anchor: float = 0.2
    pool_size: int = 20
    benchmark: float = 0.0
    benchmark_players: list[str] = field(default_factory=lambda: ["benchmark_fixed"])

    def __post_init__(self):
        # 収集を始めてから分かりにくいエラーで止まらないよう、起動時に確かめる
        if self.benchmark > 0 and not self.benchmark_players:
            raise ValueError("league.benchmark が0より大きいのに league.benchmark_players が空")
        unknown = [p for p in self.benchmark_players if p not in PLAYERS or p == "token"]
        if unknown:
            raise ValueError(
                f"league.benchmark_players に登録されていない player がある: {unknown}"
                f"(使えるもの: {sorted(p for p in PLAYERS if p != 'token')})"
            )


def _counts(total: int, ratios: list[float]) -> list[int]:
    """total を割合で分けた整数の個数(最大剰余方式。合計は total になる)。"""
    ratios = np.asarray(ratios, dtype=np.float64)
    exact = total * ratios / ratios.sum()
    counts = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - counts), kind="stable")[: total - counts.sum()]:
        counts[i] += 1
    return counts.tolist()


class League:
    """対戦相手の割り当て。

    Args:
        config: 相手の割合とプールの大きさ。
        anchor: anchor の相手(``collect`` に渡す Entrant)。
        load: チェックポイントのパスから相手(Entrant)を作る関数。

    Attributes:
        pool: プールに入れたチェックポイントのパス(古い順)。
    """

    def __init__(self, config: LeagueConfig, anchor: Any, load: Callable[[str], Any]):
        self.config = config
        self.anchor = anchor
        self.load = load
        self.pool: list[str] = []
        self._loaded: dict[str, Any] = {}

    def add(self, path: str):
        """チェックポイントをプールに足す。

        Args:
            path: チェックポイントのパス。
        """
        self.pool.append(str(path))

    def candidates(self) -> list[str]:
        """相手として選ぶチェックポイント(新しいほうから pool_size 個)。"""
        return self.pool[-self.config.pool_size :]

    def opponents(self, num_matches: int, rng: np.random.Generator) -> list[Any]:
        """1回の更新の試合ごとの相手を決める。

        自己対戦・プール・anchor・BenchMark の数は割合どおりに分け、並びはシャッフルする。プールの
        相手と BenchMark の種類は、候補から一様に選ぶ。

        Args:
            num_matches: 試合数。
            rng: 乱数。

        Returns:
            試合ごとの相手(``"self"`` か Entrant)。
        """
        config = self.config
        n_self, n_pool, n_anchor, n_benchmark = _counts(
            num_matches, [config.self_play, config.pool, config.anchor, config.benchmark]
        )
        candidates = self.candidates()
        if not candidates:
            n_self, n_pool = n_self + n_pool, 0
        picked = [candidates[i] for i in rng.integers(len(candidates), size=n_pool)]
        # 使わなくなったチェックポイントの推論を持ち続けないよう、今回の分だけ残す
        self._loaded = {p: self._loaded.get(p) or self.load(p) for p in sorted(set(picked))}
        opponents = [SELF_PLAY] * n_self + [self._loaded[p] for p in picked]
        opponents += [self.anchor] * n_anchor
        # BenchMark はワーカーの中で動くので、学習側の推論(policy)を持たない
        players = config.benchmark_players
        opponents += [
            Entrant(players[i], players[i]) for i in rng.integers(len(players), size=n_benchmark)
        ]
        order = rng.permutation(len(opponents))
        return [opponents[i] for i in order]

    def state_dict(self) -> dict[str, Any]:
        """再開に必要な状態。"""
        return {"pool": list(self.pool)}

    def load_state_dict(self, state: dict[str, Any]):
        """state_dict で保存した状態を戻す。

        Args:
            state: state_dict の戻り値。
        """
        self.pool = list(state["pool"])
        self._loaded = {}
