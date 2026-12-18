"""シミュレータを動かすワーカー。torch を読み込まない。

1つの Worker が1つの環境を持ち、対戦カードを受け取って1試合ずつ進める。
Policy を学習側で動かす陣営(remote)の観測だけを返し、それ以外の陣営はワーカーの中の Policy で動かす。
remote の陣営に観測がない間(全機が落ちた後など)は、ワーカーの中で試合を進める。
"""

import copy
import os
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..paths import COMMON_DIR
from .players import PLAYERS
from .privileged import AssetIndex, build_privileged_teams
from .score import TEAMS, episode_scores
from .shaping import register_shaping, shaping_delta, shaping_rewards_config, shaping_totals


def _import_simulator():
    # core plugin の自動読み込みを止める。止めないと MatchMaker プラグインから ray と torch が入り、約700MB 増える
    os.environ.setdefault("ASRCAISim1_disable_automatic_import_of_core_plugins", "1")
    import ASRCAISim1  # noqa: F401
    import BasicAgentUtility  # noqa: F401
    import BasicAirToAirCombatModels01  # noqa: F401
    import r8_contest_models  # noqa: F401


def _is_escort(fighter) -> bool:
    # 護衛対象機も Fighter で、名前は "Red/RedE"(戦闘機は "Red/RedF1" など)
    return fighter.getFullName().endswith("E")


def team_of(agent_name: str) -> str:
    """Agent の fullName から陣営を取り出す。

    Args:
        agent_name: Agent の fullName("Red_bmfixed_1:Agent_bmfixed:Policy_bmfixed" など)。

    Returns:
        陣営名。
    """
    return agent_name.split("_", 1)[0]


# 護衛対象機を守った撃墜とみなす、撃墜時の敵の戦闘機と自陣営の護衛対象機の水平距離 [m]。
# BenchMark の発射の多くは 50〜60km から(u100 との20試合の実測)なので、それより少し外側
GUARD_RADIUS = 60_000.0


def _empty_pending() -> dict[str, float]:
    return {
        "reward": 0.0,
        "kills": 0,
        "losses": 0,
        "guard_kills": 0,
        "shaping": 0.0,
        "shaping_terms": {},
    }


@dataclass
class StepOutput:
    """ワーカーが1回の reset / step で返すもの。

    Attributes:
        obs: remote の陣営の Agent ごとの観測。
        agent_done: remote の陣営の Agent ごとの終了。終了した Agent は次の obs に含まれない。
        done: 試合が終わったか。
        spaces: reset の直後だけ入る。Agent ごとの (observation_space, action_space)。
        result: 試合の終了時だけ入る。
        rewards: 陣営ごとの、前回その陣営に返してから今回までの報酬。試合の終了時に
            「得点 − 0.5」が入り、途中は0。観測のある陣営(試合の終了時は remote の全陣営)だけ。
        events: 陣営ごとの、前回その陣営に返してから今回までの ``kills``(敵の戦闘機が減った数)、
            ``losses``(自陣営の戦闘機が減った数)、``guard_kills``(``kills`` のうち、撃墜時に
            自陣営の護衛対象機から ``GUARD_RADIUS`` 以内にいた敵の数)、``shaping``(途中の報酬。shaping.py)と
            ``shaping_terms``(``shaping`` の報酬のモデルごとの内訳。ログ用)。途中の報酬は学習側で
            ``shaping`` に重みを掛けて rewards に足す。rewards と同じ陣営だけ。
        privileged: reset で privileged=True にしたとき、観測のある remote の陣営ごとの特権情報
            (privileged.build_privileged の形)。試合の終了時は入らない。
    """

    obs: dict[str, Any]
    agent_done: dict[str, bool]
    done: bool
    spaces: dict[str, tuple[Any, Any]] | None = None
    result: dict[str, Any] | None = None
    rewards: dict[str, float] = field(default_factory=dict)
    events: dict[str, dict[str, Any]] = field(default_factory=dict)
    privileged: dict[str, dict] | None = None


class Worker:
    """1つの環境を持ち、対戦カードを受け取って1試合ずつ進める。"""

    def __init__(self):
        _import_simulator()
        from ASRCAISim1.common import addPythonClass
        from ASRCAISim1.core import Factory
        from ASRCAISim1.GymManager import GymManager

        from ..bc.recorder import BCRecorder

        addPythonClass("Callback", "BCRecorder", BCRecorder)
        register_shaping()
        for player in PLAYERS.values():
            model = "Agent_" + player.model_id
            addPythonClass("Agent", model, player.agent_class())
            Factory.addDefaultModel(
                "Agent", model, {"class": model, "config": player.model_config()}
            )
        configs = [
            str(COMMON_DIR / "R8_contest_youth_mission_config.json"),
            str(COMMON_DIR / "R8_contest_youth_asset_placeholder.json"),
            {
                "Manager": {
                    "Rewards": [],
                    "seed": 0,
                    "ViewerType": "None",
                    # 最初の試合から BCRecorder を置く(_apply_card)
                    "Loggers": {
                        "BCRecorder": {"class": "BCRecorder", "config": {"enabled": False}}
                    },
                    "AgentConfigDispatcher": {},
                }
            },
        ]
        self.env = GymManager({"config": configs, "worker_index": 0, "vector_index": 0})
        self.card: dict[str, Any] | None = None
        self.remote: set[str] = set()
        self.record = False
        self.record_to: str | None = None
        self.policies: dict[str, Any] = {}
        self.warmed_up = False
        self.with_privileged = False

    def _apply_card(self, card, record: bool, shaping: bool = False):
        """対戦カードを環境の設定に反映する。

        src/fight.py の managerConfigReplacer / factoryConfigReplacer と同じ置き換えをする。

        Args:
            card: 対戦カード。
            record: BC の教師データを記録するか。
            shaping: 途中の報酬(shaping.py)を計算するか。計算すると1ステップが約3割遅くなり、
                シミュレータ内部の乱数の進み方も変わるので、同じカードでも計算しない場合と違う試合になる
                (実測)。
        """
        from ASRCAISim1.core import nljson

        manager = self.env.manager
        manager_config = copy.deepcopy(manager.getManagerConfig()())
        # reset(seed=...) で渡した seed は、その後の再設定で設定の seed に上書きされる
        # (SimulationManager の reset → reconfigure、初回は configure も)。設定にも対戦カードの seed を入れる
        manager_config["seed"] = card["seed"]
        manager_config["Rewards"] = shaping_rewards_config() if shaping else []
        # 設定の変更は JSON Merge Patch を重ねて予約されるので(requestReconfigure)、null で Logger を
        # 消すことはできない。そこで BCRecorder は常に置き、記録しない試合は enabled で止める。
        # 記録の有無でシミュレータの構成が変わらないようにする意味もある
        manager_config["Loggers"] = {
            "BCRecorder": {"class": "BCRecorder", "config": {"enabled": record}}
        }
        # 使い回される既存のインスタンスは config を読み直さないので、直接書き換える
        existing = self._logger()
        if existing is not None:
            existing.enabled = record
        for team, info in card["teams"].items():
            manager_config["AgentConfigDispatcher"][team + "Agents"] = info["Agent"]
            elements = manager_config["AssetConfigDispatcher"][team + "InitialState"]["elements"]
            for element, state in zip(elements, info["InitialState"], strict=True):
                element["value"]["instanceConfig"] = state
        factory_config = nljson(manager.getFactoryModelConfig(True)())
        if "Factory" in card.get("common", {}):
            factory_config.merge_patch(card["common"]["Factory"])
        self.env.requestReconfigure(manager_config, factory_config)

    def reset(
        self,
        card: dict[str, Any],
        remote: list[str],
        record: bool = False,
        record_to: str | None = None,
        privileged: bool = False,
        shaping: bool = False,
    ) -> StepOutput:
        """対戦カードの試合を始める。

        Args:
            card: 対戦カード。
            remote: Policy を学習側で動かす陣営の一覧。
            record: BC の教師データを記録するか。記録は ``recorder()`` で読む。
            record_to: 指定すると記録し、試合の終了時にこのパスに保存する。試合 ID は
                ``card["match_id"]``。
            privileged: remote の陣営の観測と一緒に特権情報も返すか。
            shaping: 途中の報酬を計算して events の ``shaping`` に入れるか。計算しないときは0。

        Returns:
            remote の陣営の最初の観測と、観測・行動の空間。
        """
        self.record_to = record_to
        self.with_privileged = privileged
        record = record or record_to is not None
        self.card, self.remote, self.record = card, set(remote), record
        if not self.warmed_up:
            # 新しいワーカーの最初の reset だけ、シミュレータ内部の乱数の進み方が違い、同じカードでも
            # 2回目以降の reset と違う試合になる(センサの誤差など。実測)。記録せずに捨ての reset を
            # 1回挟み、その後に本番の設定を当てる
            self._apply_card(card, record=False, shaping=shaping)
            self.env.reset(seed=card["seed"])
            self.warmed_up = True
        self._apply_card(card, record, shaping)
        self.policies = {}
        for team, name in card["players"].items():
            player = PLAYERS[name]
            if team not in self.remote and player.policy is not None:
                self.policies[team] = player.policy()
        self.obs, _ = self.env.reset(seed=card["seed"])
        for policy in self.policies.values():
            policy.reset()
        self.spaces = {
            k: (self.env.observation_space[k], self.env.action_space[k]) for k in self.obs
        }
        self.rewards = {k: 0.0 for k in self.obs}
        self.dones = {k: False for k in self.obs}
        self.infos = {k: None for k in self.obs}
        self.steps = 0
        self._begin_scoring()
        self.assets = AssetIndex(self.env.manager)
        self.alive = self.assets.fighters_alive()
        self.alive_names = self.assets.fighter_names_alive()
        self.shaping_totals = shaping_totals(self.env.manager, self.remote)
        self.pending = {t: _empty_pending() for t in self.remote}
        output = self._advance(None)
        output.spaces = {k: v for k, v in self.spaces.items() if team_of(k) in self.remote}
        return output

    def step(self, actions: dict[str, Any]) -> StepOutput:
        """remote の陣営の行動で試合を進める。

        Args:
            actions: remote の陣営の Agent ごとの行動。

        Returns:
            次の観測。試合が終わった場合は結果も入る。

        Raises:
            KeyError: 観測のあった Agent の行動が足りない場合。
        """
        return self._advance(actions)

    def _advance(self, remote_actions: dict[str, Any] | None) -> StepOutput:
        """remote の陣営の行動で1ステップ進め、次に remote の観測が来るか試合が終わるまで進める。

        Args:
            remote_actions: remote の陣営の Agent ごとの行動。None のときは、remote の観測があれば
                すぐ返す(reset の直後)。

        Returns:
            次の観測。試合が終わった場合は結果も入る。

        Raises:
            KeyError: 観測のあった Agent の行動が足りない場合。
        """
        while True:
            remote_obs = {k: o for k, o in self.obs.items() if team_of(k) in self.remote}
            if remote_obs and remote_actions is None:
                output = StepOutput(
                    obs=remote_obs, agent_done={k: self.dones[k] for k in remote_obs}, done=False
                )
                return self._attach(output, {team_of(k) for k in remote_obs})
            actions = {}
            if remote_obs:
                missing = set(remote_obs) - set(remote_actions)
                if missing:
                    raise KeyError(f"remote の行動がない: {sorted(missing)}")
                actions.update({k: remote_actions[k] for k in remote_obs})
            remote_actions = None
            for k, o in self.obs.items():
                policy = self.policies.get(team_of(k))
                if policy is not None:
                    o_space, a_space = self.spaces[k]
                    actions[k] = policy.step(
                        o, self.rewards[k], self.dones[k], self.infos[k], k, o_space, a_space
                    )
            self.obs, self.rewards, terminated, truncated, self.infos = self.env.step(actions)
            self.steps += 1
            self._count_events()
            totals = shaping_totals(self.env.manager, self.remote)
            step = shaping_delta(self.shaping_totals, totals)
            self.shaping_totals = totals
            for team, terms in step.items():
                pending = self.pending[team]
                for model, value in terms.items():
                    pending["shaping"] += value
                    pending["shaping_terms"][model] = (
                        pending["shaping_terms"].get(model, 0.0) + value
                    )
            self.dones = {k: terminated.get(k, False) or truncated.get(k, False) for k in self.obs}
            if terminated.get("__all__") or truncated.get("__all__"):
                remote_obs = {k: o for k, o in self.obs.items() if team_of(k) in self.remote}
                result = self._result()
                if self.record_to is not None:
                    self._save_record(result)
                for team in self.remote:
                    self.pending[team]["reward"] += result["scores"][team] - 0.5
                output = StepOutput(
                    obs=remote_obs,
                    agent_done={k: True for k in remote_obs},
                    done=True,
                    result=result,
                )
                return self._attach(output, set(self.remote))

    def _count_events(self):
        """戦闘機の生存数の変化を、remote の陣営の撃墜・被撃墜として数える。"""
        alive = self.assets.fighters_alive()
        if alive == self.alive:
            return
        guard = self.assets.guard_kills(self.alive_names, GUARD_RADIUS)
        for team in self.remote:
            enemy = next(t for t in TEAMS if t != team)
            self.pending[team]["kills"] += self.alive[enemy] - alive[enemy]
            self.pending[team]["losses"] += self.alive[team] - alive[team]
            self.pending[team]["guard_kills"] += guard[team]
        self.alive = alive
        self.alive_names = self.assets.fighter_names_alive()

    def _attach(self, output: StepOutput, teams: set[str]) -> StepOutput:
        """返す陣営の報酬・出来事(と特権情報)を出力に付け、溜めていた分を0に戻す。"""
        for team in teams:
            pending = self.pending[team]
            output.rewards[team] = pending["reward"]
            output.events[team] = {
                k: pending[k]
                for k in ("kills", "losses", "guard_kills", "shaping", "shaping_terms")
            }
            self.pending[team] = _empty_pending()
        if self.with_privileged and not output.done:
            output.privileged = build_privileged_teams(self.env.manager, self.assets, sorted(teams))
        return output

    def _save_record(self, result: dict[str, Any]):
        from ..bc.dataset import build_match, save_match

        samples = self.recorder().samples
        data = build_match(self.card["match_id"], self.card, result, samples)
        save_match(Path(self.record_to), data)

    def recorder(self):
        """BC の教師データを記録している Callback を返す。

        Callback は試合をまたいで使い回され、次の ``reset`` で記録が作り直される。記録は次の試合を
        始める前に取り出す。

        Returns:
            ``reset`` で ``record=True`` にした試合なら BCRecorder、そうでなければ None。
        """
        return self._logger() if self.record else None

    def _logger(self):
        for weak in self.env.manager.getLoggers():
            logger = weak() if callable(weak) else weak
            if logger is not None and logger.getName() == "BCRecorder":
                return logger
        return None

    def _fighters(self, team):
        from ASRCAISim1.core import Fighter

        return [
            w()
            for w in self.env.manager.getAssets(
                lambda a: a.getTeam() == team and isinstance(a, Fighter)
            )
        ]

    def _begin_scoring(self):
        # 戦闘機も護衛対象機も Fighter クラス。得点の命中率には両方の弾を数える(fight.py と同じ)
        self.initial_missiles = {t: sum(f.numMsls for f in self._fighters(t)) for t in TEAMS}
        self.hits = {t: 0 for t in TEAMS}
        from ASRCAISim1.core import Entity

        def on_hit(args):
            self.hits[Entity.from_json(args["wpn"]).getTeam()] += 1

        # イベントハンドラは SimulationManagerAccessorForCallback からしか追加できないので Ruler 経由で追加する
        self.env.manager.getRuler()().manager.addEventHandler("Hit", on_hit)

    def _result(self) -> dict[str, Any]:
        ruler = self.env.manager.getRuler()()
        remaining = {t: sum(f.remMsls for f in self._fighters(t)) for t in TEAMS}
        launched = {t: self.initial_missiles[t] - remaining[t] for t in TEAMS}
        winner = ruler.winner if ruler.winner in TEAMS else "Draw"
        end_reason = ruler.endReason.name
        elapsed = self.env.manager.getElapsedTime()
        return {
            "players": dict(self.card["players"]),
            "winner": winner,
            "end_reason": end_reason,
            "elapsed": elapsed,
            "steps": self.steps,
            "scores": episode_scores(winner, end_reason, self.hits, launched, elapsed),
            "hits": dict(self.hits),
            "launched": launched,
            "alive": {
                t: sum(f.isAlive() for f in self._fighters(t) if not _is_escort(f)) for t in TEAMS
            },
            "escort_alive": {
                t: any(f.isAlive() for f in self._fighters(t) if _is_escort(f)) for t in TEAMS
            },
        }


def run_worker(conn):
    """子プロセスの入口。メッセージを受けて Worker を動かし、結果を返す。

    受けるメッセージは ("reset", 名前付き引数の辞書) / ("step", actions) / ("close",)。
    返すメッセージは ("ok", StepOutput) か ("error", traceback)。エラーの後は終了する。

    Args:
        conn: 親プロセスとの Pipe。
    """
    worker = Worker()
    conn.send(("ready", None))
    while True:
        message = conn.recv()
        try:
            if message[0] == "reset":
                conn.send(("ok", worker.reset(**message[1])))
            elif message[0] == "step":
                conn.send(("ok", worker.step(message[1])))
            elif message[0] == "close":
                break
            else:
                raise ValueError(f"不明なメッセージ: {message[0]}")
        except Exception:
            # 例外の後は環境の状態が信用できないので、送ってから終了し、作り直してもらう
            conn.send(("error", traceback.format_exc()))
            break
    conn.close()
