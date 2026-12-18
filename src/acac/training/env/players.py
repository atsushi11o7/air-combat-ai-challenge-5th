"""対戦に出せる行動判断モデル(player)の一覧。

player は Agent クラス・modelConfig・方式(S/M)・Policy の組。ワーカーは起動時に全員を Factory に登録し、
対戦カードでは名前だけで指す。Policy を学習側で動かす陣営(remote)はワーカーの中で Policy を持たない。
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..paths import SIMULATOR_DIST


@dataclass(frozen=True)
class Player:
    """対戦に出せる行動判断モデル。

    Attributes:
        model_id: Agent 名や Policy 名の一部になる識別子。fight.py と同じく名前を "_" で区切って
            陣営を取り出すので "_" を含めない。
        agent_class: Agent クラスを返す関数。
        model_config: modelConfig を返す関数。
        is_single: S方式なら True、M方式なら False。
        policy: Policy を作る関数。None なら行動を返さない(BenchMark のように Agent の中で判断が
            完結するもの)。
    """

    model_id: str
    agent_class: Callable[[], type]
    model_config: Callable[[], dict[str, Any]]
    is_single: bool
    policy: Callable[[], Any] | None


def _token_agent():
    from ...agents.token_agent import TokenAgent

    return TokenAgent


# 判断周期の秒数。学習中は固定にする(docs/rl-design.md の「未決のこと」)
TOKEN_AGENT_INTERVAL = 1.0


def _token_config() -> dict[str, Any]:
    step = TOKEN_AGENT_INTERVAL
    return {
        "interval": {
            "unit": "time",
            "step": step,
            "perceive": step,
            "control": step,
            "behave": step,
        }
    }


def _opening_config() -> dict[str, Any]:
    # 開始直後のルール(agents/opening.py)を使う。外側は80秒、内側は40秒まで外へ50度
    return _token_config() | {
        "opening_seconds": 250.0,
        "opening_degrees": 50.0,
        "opening_inner_return": 40.0,
        "opening_outer_return": 80.0,
        "opening_handoff_degrees": 10.0,
        "opening_inner_accel": 0.5,
        "opening_outer_accel": 1.0,
    }


def _guard_config() -> dict[str, Any]:
    # 開始直後のルールに、場外の失格を防ぐルール(agents/boundary.py)を足す
    return _opening_config() | {"boundary_penalty": 2.0, "boundary_margin": 5000.0}


def _benchmark_agent():
    from BasicAirToAirCombatModels01 import BasicAACRuleBasedAgent01

    return BasicAACRuleBasedAgent01


def _read_json(path) -> Callable[[], dict[str, Any]]:
    def load():
        with open(path) as f:
            return json.load(f)

    return load


def _benchmark_config(model_type: str) -> Callable[[], dict[str, Any]]:
    load = _read_json(SIMULATOR_DIST / "Agents" / "BenchMark" / "config.json")
    return lambda: load()[model_type]


PLAYERS = {
    # 行動は学習側(remote)のポリシーが決める。ワーカーの中で動かす Policy はまだない
    "token": Player(
        model_id="token",
        agent_class=_token_agent,
        model_config=_token_config,
        is_single=False,
        policy=None,
    ),
    # token に開始直後のルールを足したもの
    "token_open": Player(
        model_id="tokenopen",
        agent_class=_token_agent,
        model_config=_opening_config,
        is_single=False,
        policy=None,
    ),
    "token_guard": Player(
        model_id="tokenguard",
        agent_class=_token_agent,
        model_config=_guard_config,
        is_single=False,
        policy=None,
    ),
    "benchmark_fixed": Player(
        model_id="bmfixed",
        agent_class=_benchmark_agent,
        model_config=_benchmark_config("Fixed"),
        is_single=True,
        policy=None,
    ),
    # パラメータをエピソードごとにランダムに選ぶ BenchMark
    "benchmark_random": Player(
        model_id="bmrandom",
        agent_class=_benchmark_agent,
        model_config=_benchmark_config("Random"),
        is_single=True,
        policy=None,
    ),
}

NUM_FIGHTERS = 4


def agent_dispatcher(team: str, player: Player) -> dict[str, Any]:
    """陣営の AgentConfigDispatcher を作る。

    src/fight.py の R8ContestMatchMakerForEvaluation.setAgent と同じ形にする。

    Args:
        team: 陣営名。
        player: その陣営の player。

    Returns:
        AgentConfigDispatcher の group の設定。
    """
    model, policy = "Agent_" + player.model_id, "Policy_" + player.model_id
    if player.is_single:
        # 1機に1インスタンス。name を変え、port はすべて "0"
        elements = [
            {"type": "External", "model": model, "policy": policy, "port": "0",
             "name": f"{team}_{player.model_id}_{i + 1}"}
            for i in range(NUM_FIGHTERS)
        ]  # fmt: skip
    else:
        # 同じ name で4機を1インスタンスにまとめ、port で機体を分ける
        elements = [
            {"type": "External", "model": model, "policy": policy, "port": str(i),
             "name": f"{team}_{player.model_id}"}
            for i in range(NUM_FIGHTERS)
        ]  # fmt: skip
    return {"type": "group", "order": "fixed", "elements": elements}
