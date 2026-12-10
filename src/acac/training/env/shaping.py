"""途中の報酬(報酬の整形)。初級セミナー教材の SeminarShaping01 / 02 と同じ報酬を使う。

報酬の計算は配布物のサンプルの報酬(``R8ContestPyRewardSample01`` / ``02``)に任せる。サンプルの
パッケージ ``r8_contest_sample`` は C++ のビルドと ray を要するのでインストールせず、2つの Python
ファイルだけを読み込んで Factory に登録する。報酬はシミュレータの内部の情報から計算するが、使うのは
学習時の Agent の外側(報酬)だけなので、ルール上問題ない。
"""

import importlib.util
from typing import Any

from ..paths import SIMULATOR_DIST

SAMPLE_DIR = SIMULATOR_DIST / "simulator/sample/modules/r8_contest_sample/r8_contest_sample"

# 係数は初級セミナー教材(data/raw/tutorial/configs/seminar_reward_models.json)と同じ
SHAPING_MODELS: dict[str, dict[str, Any]] = {
    "SeminarShaping01": {
        "class": "R8ContestPyRewardSample01",
        "config": {
            "interval": {"unit": "time", "value": 0.1},
            "pBite": 0.05,
            "pMemT": 0.0,
            "pDetect": 0.002,
            "pVel": 0.0,
            "pOmega": 0.0,
            "pLine": 1e-05,
            "pEnergy": 0.0,
            "pLineAsPeak": True,
        },
    },
    "SeminarShaping02": {
        "class": "R8ContestPyRewardSample02",
        "config": {
            "interval": {"unit": "time", "value": 0.1},
            "pAvoid": 0.0,
            "pHitE_head": -0.0,
            "pHitE_tail": 0.0,
            "pCrash": -0.5,
            "pHit_head": 0.1,
            "pHit_tail": 0.1,
            "pOut": -0.01,
            "regardDefenseLineAsPenaltyLine": True,
            "pAlive": 0.2,
            "pFuelShortage": 0.0,
        },
    },
}


def _load_class(name: str):
    spec = importlib.util.spec_from_file_location(f"acac_shaping_{name}", SAMPLE_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def register_shaping():
    """サンプルの報酬クラスと、セミナーの係数のモデルを Factory に登録する。"""
    from ASRCAISim1.common import addPythonClass
    from ASRCAISim1.core import Factory

    for model, spec in SHAPING_MODELS.items():
        addPythonClass("Reward", spec["class"], _load_class(spec["class"]))
        Factory.addDefaultModel("Reward", model, spec)


def shaping_rewards_config() -> list[dict[str, str]]:
    """Manager の ``Rewards`` に置く設定。"""
    return [{"model": model, "target": "All"} for model in SHAPING_MODELS]


def shaping_totals(manager, teams) -> dict[str, dict[str, float]]:
    """試合の開始からの途中の報酬の累計を、陣営ごと・報酬のモデルごとに返す。

    1ステップ分の報酬は、この累計の前のステップとの差で求める。報酬の ``reward`` (直前のステップの
    分)を毎ステップ読んで足すと、全機が撃墜された陣営の Agent の分がリセットされずに残り、試合の
    終わりまで毎ステップ同じ値を数えてしまう(学習中に1試合で +130 の外れ値が出た)。累計
    ``totalReward`` はシミュレータが数えるので、この重複がない。

    陣営単位の報酬(TeamReward)は陣営名のキーを、機体単位の報酬(AgentReward)は Agent の fullName の
    キーを陣営ごとに足して使う。TeamReward には陣営の各 Agent のキーにも陣営の値が複製されて入って
    いるので(実測)、そちらは足さない。

    Args:
        manager: SimulationManager。
        teams: 集計する陣営。

    Returns:
        陣営ごとの、報酬のモデル名(``SHAPING_MODELS`` のキー)ごとの累計。
    """
    from ASRCAISim1.core import TeamReward

    from .worker import team_of

    total = {team: {} for team in teams}
    for weak in manager.getRewardGenerators():
        generator = weak() if callable(weak) else weak
        model = generator.getFactoryModelName()
        team_level = isinstance(generator, TeamReward)
        for key, value in generator.totalReward.items():
            if team_level:
                team = key if key in total else None
            else:
                team = team_of(key) if ":" in key and team_of(key) in total else None
            if team is not None:
                total[team][model] = total[team].get(model, 0.0) + float(value)
    return total


def shaping_delta(
    previous: dict[str, dict[str, float]], current: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """2つの累計(``shaping_totals``)の差を、陣営ごと・報酬のモデルごとに返す。"""
    return {
        team: {
            model: value - previous.get(team, {}).get(model, 0.0) for model, value in terms.items()
        }
        for team, terms in current.items()
    }
