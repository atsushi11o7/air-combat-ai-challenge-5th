"""対戦に出せる行動判断モデル(player)の一覧。

player は Agent クラス・modelConfig・方式(S/M)・Policy の組。ワーカーは起動時に全員を Factory に登録し、
対戦カードでは名前だけで指す。Policy を学習側で動かす陣営(remote)はワーカーの中で Policy を持たない。
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..paths import REPO_ROOT, SIMULATOR_DIST


@dataclass(frozen=True)
class Player:
    # Agent 名や Policy 名の一部になる。fight.py と同じく名前を "_" で区切って陣営を取り出すので "_" を含めない
    model_id: str
    agent_class: Callable[[], type]
    model_config: Callable[[], dict[str, Any]]
    is_single: bool
    # None の Policy は行動を返さない(BenchMark のように Agent の中で判断が完結するもの)
    policy: Callable[[], Any] | None


def _formation_agent():
    from ...agents.formation_agent import FormationAgent

    return FormationAgent


def _rule_based_policy():
    from ...policies.rule_based import RuleBasedPolicy

    return RuleBasedPolicy()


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
    "rule_based": Player(
        model_id="rulebased",
        agent_class=_formation_agent,
        model_config=_read_json(REPO_ROOT / "submission" / "rule_based" / "config.json"),
        is_single=False,
        policy=_rule_based_policy,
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
    """陣営の AgentConfigDispatcher を作る。src/fight.py の R8ContestMatchMakerForEvaluation.setAgent と同じ形。"""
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
