"""初期配置の抽選。評価と同じ配置にするため、配布物のマッチメーカーで抽選する。

マッチメーカーは MatchMaker プラグイン経由で ray を読み込むので、ワーカーではなく学習側のプロセスで使う。
対戦カードは JSON にできる dict で、ワーカーに渡す。
"""

import copy
from typing import Any

import numpy as np

from .players import PLAYERS, agent_dispatcher

TEAMS = ("Blue", "Red")

# src/fight.py の Fight.__init__ にある初期配置の設定(ユース部門)
MATCH_CONFIG = {
    "youth": True,
    "asset_slots": ["Fighter1", "Fighter2", "Fighter3", "Fighter4", "Escorted1"],
    "initial_states": [
        {
            "number": 4,
            "type": "normal",
            "asset_slots": ["Fighter1", "Fighter2", "Fighter3", "Fighter4"],
            "symmetric": True,
            "lower": {"pos": [-20000.0, 95000.0, -12000.0], "vel": 260.0, "heading": 225.0},
            "upper": {"pos": [20000.0, 105000.0, -6000.0], "vel": 280.0, "heading": 315.0},
        },
        {
            "number": 1,
            "type": "escorted",
            "asset_slots": ["Escorted1"],
            "symmetric": False,
            "p1": [100000.0, 120000.0, -10000.0],
            "p2": [-100000.0, 120000.0, -10000.0],
            "radius": 5000.0,
            "vel": 250.0,
        },
    ],
}


def _to_json(value):
    if isinstance(value, dict):
        return {k: _to_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_to_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class MatchMaker:
    """対戦カードを作る。

    配置の抽選は配布物のマッチメーカー、Agent の割り当てはこちらで行う。

    Args:
        seed: 配置の抽選と、試合ごとの seed の乱数の seed。
    """

    def __init__(self, seed: int):
        from r8_contest_models.R8ContestTwoTeamCombatMatchMaker import (
            R8ContestTwoTeamCombatMatchMaker,
        )

        class PlacementOnly(R8ContestTwoTeamCombatMatchMaker):
            def setAgent(self, ret, matchType, worker_index):
                return ret

        config = copy.deepcopy(MATCH_CONFIG)
        config["teams"] = {team: {} for team in TEAMS}
        self._maker = PlacementOnly({"match_config": config})
        # 配布物のマッチメーカーは np.random の大域の状態で抽選するので、自分の状態を出し入れして使う
        self._state = np.random.RandomState(seed).get_state()
        self._seeds = np.random.default_rng(seed)

    def make(self, players: dict[str, str]) -> dict[str, Any]:
        """次の試合の対戦カードを作る。

        Args:
            players: 陣営名から player 名(`players.PLAYERS` のキー)への対応。両陣営が必要。

        Returns:
            JSON にできる対戦カード。``teams``、``common``、``players``、``seed`` を持つ。

        Raises:
            ValueError: players に両陣営がそろっていない場合。
        """
        if set(players) != set(TEAMS):
            raise ValueError(f"players には {TEAMS} の両方が必要: {players}")
        saved = np.random.get_state()
        np.random.set_state(self._state)
        try:
            card = _to_json(self._maker.makeNextMatch("", 0))
        finally:
            self._state = np.random.get_state()
            np.random.set_state(saved)
        for team, name in players.items():
            card["teams"][team]["Agent"] = agent_dispatcher(team, PLAYERS[name])
        card["players"] = dict(players)
        card["seed"] = int(self._seeds.integers(2**31))
        return card
