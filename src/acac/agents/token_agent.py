"""シミュレータとポリシーの仲立ちをする Agent(M方式で自陣営の4機を扱う)。

makeObs で observer.TokenObserver を使って観測を作る。
deploy / control でポリシーの行動を direct モードの指令と射撃の命令にする。判断はしない。

使ってよいのは自機・味方機の observables と、時刻・ルールなどの公開情報だけ
(docs/agent-implementation.md の「観測情報の利用に関するルール」)。
"""

import numpy as np
from ASRCAISim1.core import Agent, Track3D
from BasicAgentUtility.util import TeamOrigin

from . import obs_spec as spec
from .observer import TokenObserver


class TokenAgent(Agent):
    """観測を token に、行動を指令に変換する Agent。"""

    def initialize(self):
        super().initialize()
        self.observer: TokenObserver | None = None
        self.motion_commands = np.zeros((spec.NUM_FIGHTERS, 2), dtype=np.float64)
        self.launch_targets: list[Track3D | None] = [None] * spec.NUM_FIGHTERS

    def validate(self):
        ruler = self.manager.getRuler()().observables()
        team_origin = TeamOrigin(self.getTeam() == ruler["eastSider"], ruler["dLine"])
        self.observer = TokenObserver(team_origin)
        for parent in self.parents.values():
            parent.setFlightControllerMode("direct")

    def observation_space(self):
        return spec.observation_space()

    def action_space(self):
        return spec.action_space()

    # --- 観測 ---

    def makeObs(self):
        return self.observer.observe(
            self._ordered_parents(), self.getLocalCRS(), self.manager.getElapsedTime()
        )

    def _ordered_parents(self):
        # port は "0"〜"3"。試合中は変わらないので、own の token の順と射撃・指令の対応に使う
        return [self.parents[port] for port in sorted(self.parents.keys())]

    # --- 行動 ---

    def deploy(self, action):
        motion = np.asarray(action["motion"], dtype=np.float64).reshape(spec.NUM_FIGHTERS, 2)
        targets = np.asarray(action["target"], dtype=np.int64).reshape(spec.NUM_FIGHTERS)
        # 範囲外の値はシミュレータがクリップするので、ここでは書き換えない
        self.motion_commands = motion.copy()
        visible = self.observer.tracks[: spec.MAX_TRACKS]
        for index, parent in enumerate(self._ordered_parents()):
            self.launch_targets[index] = None
            slot = int(targets[index]) - 1
            if not parent.isAlive() or not 0 <= slot < len(visible):
                continue
            # 合法 mask で選べない目標は選ばれない前提。ここでは発射できるかだけ確かめる
            if parent.isLaunchableAt(visible[slot]):
                self.launch_targets[index] = visible[slot]

    def control(self):
        for index, parent in enumerate(self._ordered_parents()):
            if not parent.isAlive():
                continue
            yaw, accel = self.motion_commands[index]
            target = self.launch_targets[index]
            self.commands[parent.getFullName()] = {
                # roll / pitch はユース部門では無視されるが、direct モードでは指定が要る
                "motion": {"roll": 0.0, "pitch": 0.0, "yaw": float(yaw), "accel": float(accel)},
                "weapon": {
                    "launch": target is not None,
                    "target": (target if target is not None else Track3D()).to_json(),
                },
            }
            # 射撃指示は1回だけ出す。人間介入モデルが記憶し、3秒後に承認する
            self.launch_targets[index] = None
