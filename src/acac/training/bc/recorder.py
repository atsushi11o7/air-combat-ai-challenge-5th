"""BC の教師データを記録する Callback。

両陣営について、毎秒 TokenAgent と同じ観測を作り、その時刻から1秒の間に機体が受けた指令を行動のラベルにする。
Agent の外側で、学習のためだけに動くので、シミュレータ内部の情報(飛行制御器の指令)を使ってよい
(docs/agent-implementation.md の「観測情報の利用に関するルール」の「学習時の扱い」)。

時刻の対応(実測): 時刻 T の観測で Agent が決めた指令は、T から T+1 の間に機体を動かし、
T+1 の ``onStepEnd`` で読める。そこで、T の観測を手元に置いておき、T+1 でラベルを付けて記録する。
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from ASRCAISim1.core import Callback
from BasicAgentUtility.util import TeamOrigin

from ...agents import obs_spec as spec
from ...agents.observer import TokenObserver


@dataclass
class Sample:
    """ラベルを付けた1ステップ分の観測。

    Attributes:
        obs: ``obs_spec.observation_space()`` の形の観測。
        time: 観測の時刻(秒)。
        label_time: ラベルを取った時刻(秒)。``time`` の1秒後。
        motion: (機体, 2) の旋回率・加減速のラベル(-1〜+1)。
        motion_valid: (機体,) の bool。観測の時刻とラベルの時刻の両方で生存していた機体。
        target: (機体,) の射撃目標のラベル。0 は撃たない、j は航跡の枠 j-1。
        target_valid: (機体,) の bool。``motion_valid`` から、TokenAgent では出せない射撃を除いたもの。
    """

    obs: dict
    time: float
    label_time: float
    motion: np.ndarray
    motion_valid: np.ndarray
    target: np.ndarray
    target_valid: np.ndarray


@dataclass
class _Pending:
    """ラベルを付ける前の観測と、ラベルの計算に使う観測の時刻の状態。"""

    obs: dict
    time: float
    yaw_limits: list[float | None]
    accel_ranges: list[tuple[float, float] | None]
    launchable: list[bool]
    slot_truths: list[str]


def yaw_label(yaw_rate: float, yaw_limit: float) -> float:
    """飛行制御器の旋回率(rad/s)を、direct モードの ``yaw``(-1〜+1)にする。

    Args:
        yaw_rate: 飛行制御器が出した旋回率。右が正。
        yaw_limit: 指令を出した時刻の旋回率の上限。

    Returns:
        -1〜+1 の旋回率。
    """
    return float(np.clip(yaw_rate / yaw_limit, -1.0, 1.0))


def accel_label(p_cmd: float, accel_min: float, accel_max: float) -> float:
    """飛行制御器のスロットル(0〜1)を、direct モードの ``accel``(-1〜+1)にする。

    direct モードは、``accel`` が正なら最大加速度、負なら最大減速度を掛けて加速度にし、
    加速度の範囲の中の位置をスロットルにする(``PlanarFighter.cpp`` の ``calcDirect``)。その逆。

    Args:
        p_cmd: 飛行制御器が出したスロットル。
        accel_min: 指令を出した時刻の加速度の下限(減速なら負)。
        accel_max: 指令を出した時刻の加速度の上限。

    Returns:
        -1〜+1 の加減速。
    """
    accel = accel_min + p_cmd * (accel_max - accel_min)
    if accel >= 0.0:
        value = accel / accel_max if accel_max > 0.0 else 1.0
    else:
        value = accel / abs(accel_min) if accel_min < 0.0 else -1.0
    return float(np.clip(value, -1.0, 1.0))


def target_label(
    launch: bool, truth: str, launchable: bool, slot_truths: list[str]
) -> tuple[int, bool]:
    """射撃の指令を、射撃目標のラベルにする。

    Args:
        launch: 射撃の指令を出したか。
        truth: 射撃の目標の航跡の truth。
        launchable: 指令を出した時刻に射撃できたか(観測の ``launchable``)。
        slot_truths: 観測で航跡の枠に入れた順の truth。

    Returns:
        (ラベル, 有効か)。撃てない状態の射撃と、枠にない航跡への射撃は TokenAgent では出せないので、
        「撃たない」とは学習させず無効にする。
    """
    if not launch:
        return 0, True
    visible = slot_truths[: spec.MAX_TRACKS]
    if not launchable or truth not in visible:
        return 0, False
    return visible.index(truth) + 1, True


class BCRecorder(Callback):
    """両陣営の観測と行動のラベルを記録する。

    Attributes:
        samples: 陣営ごとの Sample の列。
    """

    def onEpisodeBegin(self):
        ruler = self.manager.getRuler()().observables()
        self.samples: dict[str, list[Sample]] = {}
        self.teams: dict[str, dict] = {}
        self.pending: dict[str, _Pending | None] = {}
        assets = {a().getFullName(): a() for a in self.manager.getAssets()}
        for team in self.manager.getTeams():
            entries = []
            for weak in self.manager.getAgents():
                agent = weak()
                if agent.getTeam() != team:
                    continue
                for port, parent in agent.parents.items():
                    if not parent.getFullName().endswith("E"):
                        entries.append((agent.getFullName(), port, agent, parent))
            if not entries:
                continue
            # TokenAgent と同じ順(M方式は port 順。S方式は Agent の名前の順)
            entries.sort(key=lambda e: (e[0], e[1]))
            if len(entries) != spec.NUM_FIGHTERS:
                raise ValueError(f"{team} の戦闘機が {len(entries)} 機")
            self.teams[team] = {
                "agents": [e[2] for e in entries],
                "parents": [e[3] for e in entries],
                "fighters": [assets[e[3].getFullName()] for e in entries],
                "crs": entries[0][2].getLocalCRS(),
                "observer": TokenObserver(TeamOrigin(team == ruler["eastSider"], ruler["dLine"])),
            }
            self.samples[team] = []
            self.pending[team] = None
        self._observe()

    def onStepEnd(self):
        now = self.manager.getElapsedTime()
        for team in self.teams:
            pending = self.pending[team]
            if pending is not None:
                self.samples[team].append(self._label(team, pending, now))
        self._observe()

    def _observe(self):
        now = self.manager.getElapsedTime()
        for team, info in self.teams.items():
            obs = info["observer"].observe(info["parents"], info["crs"], now)
            yaw_limits, accel_ranges = [], []
            for parent, fighter in zip(info["parents"], info["fighters"], strict=True):
                if not fighter.isAlive():
                    yaw_limits.append(None)
                    accel_ranges.append(None)
                    continue
                yaw_limits.append(_yaw_limit(parent, fighter))
                extra = parent.getExtraDynamicsState()
                accel_ranges.append(tuple(parent.getAccelRange(fighter.motion, extra)))
            own = spec.TOKEN_SPECS["own"]
            self.pending[team] = _Pending(
                obs=obs,
                time=now,
                yaw_limits=yaw_limits,
                accel_ranges=accel_ranges,
                launchable=[bool(v) for v in obs["tokens"]["own"][:, own.index("launchable")]],
                slot_truths=[str(t.truth) for t in info["observer"].tracks],
            )

    def _label(self, team: str, pending: _Pending, now: float) -> Sample:
        info = self.teams[team]
        n = spec.NUM_FIGHTERS
        motion = np.zeros((n, 2), dtype=spec.FLOAT)
        motion_valid = np.zeros(n, dtype=bool)
        target = np.zeros(n, dtype=np.int64)
        target_valid = np.zeros(n, dtype=bool)
        for i, (agent, parent, fighter) in enumerate(
            zip(info["agents"], info["parents"], info["fighters"], strict=True)
        ):
            if pending.yaw_limits[i] is None or not fighter.isAlive():
                continue
            # 飛行制御器が、観測の時刻の状態で指令を変換した結果(yaw は rad/s、pCmd は 0〜1)
            command = _controller_command(fighter)
            accel_min, accel_max = pending.accel_ranges[i]
            motion[i] = (
                yaw_label(float(command["yaw"]), pending.yaw_limits[i]),
                accel_label(float(command["pCmd"]), accel_min, accel_max),
            )
            motion_valid[i] = bool(np.isfinite(motion[i]).all())
            weapon = agent.commands()[parent.getFullName()]["weapon"]
            launch = bool(weapon["launch"])
            # BenchMark の目標は Track3D を拡張した TrackInfo。どちらも truth を持つ
            truth = str(weapon["target"]["truth"]) if launch else ""
            target[i], valid = target_label(
                launch, truth, pending.launchable[i], pending.slot_truths
            )
            target_valid[i] = motion_valid[i] and valid
        return Sample(
            obs=pending.obs,
            time=pending.time,
            label_time=now,
            motion=motion,
            motion_valid=motion_valid,
            target=target,
            target_valid=target_valid,
        )


def _yaw_limit(parent, fighter) -> float:
    # 飛行制御器と同じく、ピッチ・ヨー角速度の上下限の絶対値の最大値(PlanarFighter.cpp)。
    # 性能の表は Agent から渡される機体(parent)から引き、運動状態は機体の内部の値を使う
    extra = parent.getExtraDynamicsState()
    pitch = parent.getPitchRateRange(fighter.motion, extra)
    yaw = parent.getYawRateRange(fighter.motion, extra)
    limit = max(abs(pitch[0]), abs(pitch[1]), abs(yaw[0]), abs(yaw[1]))
    if not isfinite(limit) or limit <= 0.0:
        raise ValueError(f"旋回率の上限が不正: {limit}")
    return limit


def _controller_command(fighter) -> dict:
    controller = fighter.controllers["FlightController"]
    controller = controller() if callable(controller) else controller
    return controller.commands()["motion"]
