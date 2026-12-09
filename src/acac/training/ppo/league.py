"""PPO の対戦相手を選ぶ。自己対戦、過去のチェックポイント(プール)、固定の anchor(BC のモデル)。"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .rollout import SELF_PLAY


@dataclass
class LeagueConfig:
    """相手の割合とプールの大きさ。

    Attributes:
        self_play: 自己対戦の割合。
        pool: 過去のチェックポイントの割合。プールが空の間は自己対戦にする。
        anchor: anchor(BC のモデル)の割合。
        pool_size: 相手として選ぶ、新しいほうからのチェックポイントの数。
    """

    self_play: float = 0.5
    pool: float = 0.3
    anchor: float = 0.2
    pool_size: int = 20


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

        自己対戦・プール・anchor の数は割合どおりに分け、並びはシャッフルする。プールの相手は
        候補から一様に選ぶ。

        Args:
            num_matches: 試合数。
            rng: 乱数。

        Returns:
            試合ごとの相手(``"self"`` か Entrant)。
        """
        config = self.config
        n_self, n_pool, n_anchor = _counts(
            num_matches, [config.self_play, config.pool, config.anchor]
        )
        candidates = self.candidates()
        if not candidates:
            n_self, n_pool = n_self + n_pool, 0
        picked = [candidates[i] for i in rng.integers(len(candidates), size=n_pool)]
        # 使わなくなったチェックポイントの推論を持ち続けないよう、今回の分だけ残す
        self._loaded = {p: self._loaded.get(p) or self.load(p) for p in sorted(set(picked))}
        opponents = [SELF_PLAY] * n_self + [self._loaded[p] for p in picked]
        opponents += [self.anchor] * n_anchor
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
