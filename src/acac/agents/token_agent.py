"""シミュレータとポリシーの仲立ちをする Agent(M方式で自陣営の4機を扱う)。

makeObs で observer.TokenObserver を使って観測を作る。
deploy / control でポリシーの行動を direct モードの指令と射撃の命令にする。判断はしない。

使ってよいのは自機・味方機の observables と、時刻・ルールなどの公開情報だけ
(docs/agent-implementation.md の「観測情報の利用に関するルール」)。
"""

from math import radians

import numpy as np
from ASRCAISim1.core import Agent, Track3D
from BasicAgentUtility.util import TeamOrigin

from . import obs_spec as spec
from .boundary import BoundaryGuard
from .observer import TokenObserver
from .opening import OpeningPlan, assign_roles, command, finished


class TokenAgent(Agent):
    """観測を token に、行動を指令に変換する Agent。"""

    def initialize(self):
        super().initialize()
        self.observer: TokenObserver | None = None
        self.motion_commands = np.zeros((spec.NUM_FIGHTERS, 2), dtype=np.float64)
        self.launch_targets: list[Track3D | None] = [None] * spec.NUM_FIGHTERS
        # 開始から opening_seconds 秒は、向きと加減速をルール(opening.py)で決める。0なら使わない
        config = self.modelConfig()
        self.opening_seconds = (
            float(config["opening_seconds"]) if "opening_seconds" in config else 0.0
        )

        def option(key, default):
            return float(config[key]) if key in config else default

        self.opening_plan = OpeningPlan(
            angle=radians(option("opening_degrees", 90.0)),
            inner_return=option("opening_inner_return", 60.0),
            outer_return=option("opening_outer_return", 100.0),
            handoff=radians(option("opening_handoff_degrees", 10.0)),
            inner_accel=option("opening_inner_accel", 0.0),
            outer_accel=option("opening_outer_accel", 1.0),
        )
        # 場外の失格を防ぐルール(boundary.py)。boundary_penalty がなければ使わない
        self.boundary_guard = (
            BoundaryGuard(float(config["boundary_penalty"]), option("boundary_margin", 5000.0))
            if "boundary_penalty" in config
            else None
        )
        self.opening_roles: tuple[list[int], list[bool]] | None = None
        self.opening_done = [False] * spec.NUM_FIGHTERS
        # ルールが決めた [使うか, yaw, accel]。観測に入れて、Policy が実行される行動を知れるようにする
        self.forced = np.zeros((spec.NUM_FIGHTERS, 3), dtype=spec.FLOAT)

    def validate(self):
        ruler = self.manager.getRuler()().observables()
        team_origin = TeamOrigin(self.getTeam() == ruler["eastSider"], ruler["dLine"])
        self.observer = TokenObserver(team_origin)
        for parent in self.parents.values():
            parent.setFlightControllerMode("direct")

    def observation_space(self):
        return spec.observation_space(forced=self._uses_rules())

    def action_space(self):
        return spec.action_space()

    # --- 観測 ---

    def makeObs(self):
        obs = self.observer.observe(
            self._ordered_parents(), self.getLocalCRS(), self.manager.getElapsedTime()
        )
        if self._uses_rules():
            self._update_forced()
            obs["forced"] = self.forced.copy()
        return obs

    def _ordered_parents(self):
        # port は "0"〜"3"。試合中は変わらないので、own の token の順と射撃・指令の対応に使う
        return [self.parents[port] for port in sorted(self.parents.keys())]

    def _uses_rules(self) -> bool:
        return self.opening_seconds > 0 or self.boundary_guard is not None

    def _update_forced(self):
        """この観測の時点で、ルールが向きと加減速を決める機体を求める。"""
        self.forced[:] = 0.0
        self._apply_opening()
        self._apply_boundary_guard()

    def _apply_boundary_guard(self):
        if self.boundary_guard is None:
            return
        for index, fighter in enumerate(self.observer.fighters):
            if not fighter.alive:
                continue
            forced = self.boundary_guard.command(
                fighter.x, fighter.y, fighter.heading, self.observer.penalty_total
            )
            if forced is not None:
                self.forced[index] = 1.0, *forced

    def _apply_opening(self):
        now = self.manager.getElapsedTime()
        if now >= self.opening_seconds:
            return
        fighters = self.observer.fighters
        if self.opening_roles is None:
            self.opening_roles = assign_roles(fighters)
        sides, inner = self.opening_roles
        for index, fighter in enumerate(fighters):
            if not fighter.alive or self.opening_done[index]:
                continue
            if finished(self.opening_plan, fighter.heading, inner[index], now):
                self.opening_done[index] = True
                continue
            yaw, accel = command(
                self.opening_plan, fighter.heading, sides[index], inner[index], now
            )
            self.forced[index] = 1.0, yaw, accel

    # --- 行動 ---

    def deploy(self, action):
        motion = np.asarray(action["motion"], dtype=np.float64).reshape(spec.NUM_FIGHTERS, 2)
        targets = np.asarray(action["target"], dtype=np.int64).reshape(spec.NUM_FIGHTERS)
        # 範囲外の値はシミュレータがクリップするので、ここでは書き換えない
        self.motion_commands = motion.copy()
        for index, (flag, yaw, accel) in enumerate(self.forced):
            if flag:
                self.motion_commands[index] = yaw, accel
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
