"""シミュレータとポリシーの仲立ちをする Agent(M方式で自陣営の4機を扱う)。

makeObs で observables から値を取り出して陣営座標系に変換し、tokens.build_observation で観測を作る。
deploy / control でポリシーの行動を direct モードの指令と射撃の命令にする。判断はしない。

使ってよいのは自機・味方機の observables と、時刻・ルールなどの公開情報だけ
(docs/agent-implementation.md の「観測情報の利用に関するルール」)。
"""

from math import atan2, hypot

import numpy as np
from ASRCAISim1.core import Agent, MotionState, Track2D, Track3D
from BasicAgentUtility.util import TeamOrigin, calcRNorm

from . import obs_spec as spec
from .tokens import (
    Bearing,
    Escort,
    Fighter,
    Missile,
    Snapshot,
    Track,
    build_observation,
    order_tracks,
    penalty_increment,
)


class TokenAgent(Agent):
    """観測を token に、行動を指令に変換する Agent。"""

    def initialize(self):
        super().initialize()
        # 射撃目標の番号から航跡を引くため、makeObs で枠に入れた順の航跡を覚えておく
        self.tracks: list[Track3D] = []
        self.motion_commands = np.zeros((spec.NUM_FIGHTERS, 2), dtype=np.float64)
        self.launch_targets: list[Track3D | None] = [None] * spec.NUM_FIGHTERS
        self.penalty_total = 0.0
        self.last_penalty_time: float | None = None

    def validate(self):
        ruler = self.manager.getRuler()().observables()
        self.team_origin = TeamOrigin(self.getTeam() == ruler["eastSider"], ruler["dLine"])
        for parent in self.parents.values():
            parent.setFlightControllerMode("direct")

    def observation_space(self):
        return spec.observation_space()

    def action_space(self):
        return spec.action_space()

    # --- 観測 ---

    def makeObs(self):
        now = self.manager.getElapsedTime()
        parents = self._ordered_parents()
        motions = [
            MotionState(p.observables["motion"]).transformTo(self.getLocalCRS())
            if p.isAlive()
            else None
            for p in parents
        ]
        shared = self._shared(parents)
        missiles, flying = self._missiles(parents, shared, now)
        fighters = tuple(
            self._fighter(p, m, flying[i])
            for i, (p, m) in enumerate(zip(parents, motions, strict=True))
        )
        tracks = self._tracks(parents, motions, fighters)
        # 自弾の目標は、枠に入れた順の航跡と truth で照合する
        slot_of = {str(t.truth): j for j, t in enumerate(self.tracks)}
        missiles = tuple(Missile(**{**m, "target": slot_of.get(m["target"])}) for m in missiles)

        if self.last_penalty_time is not None:
            self.penalty_total += penalty_increment(fighters, now - self.last_penalty_time)
        self.last_penalty_time = now

        snapshot = Snapshot(
            time=now,
            fighters=fighters,
            escort=self._escort(shared),
            tracks=tracks,
            missiles=missiles,
            mws=self._bearings(parents, motions, fighters, "/sensor/mws/track"),
            irst=self._bearings(parents, motions, fighters, "/sensor/irst/track"),
            penalty_total=self.penalty_total,
        )
        return build_observation(snapshot)

    def _ordered_parents(self):
        # port は "0"〜"3"。試合中は変わらないので、own の token の順と射撃・指令の対応に使う
        return [self.parents[port] for port in sorted(self.parents.keys())]

    def _shared(self, parents):
        """味方の機体(護衛対象機と、撃墜された自機を含む)の observables を返す。"""
        source = next((p for p in parents if p.isAlive()), None)
        if source is None:
            return {}
        shared = source.observables.at_p("/shared/fighter")
        return {name: shared[name] for name in shared.keys()}

    def _team_pos(self, pos) -> tuple[float, float]:
        # relPtoB は回転だけ。ローカル座標系の原点は戦域中心なので、陣営座標系の原点も戦域中心になる
        v = self.team_origin.relPtoB(np.asarray(pos))
        return float(v[0]), float(v[1])

    def _team_heading(self, vel) -> tuple[float, float]:
        """速度ベクトルから、陣営座標系の (速度, 針路) を返す。"""
        v = self.team_origin.relPtoB(np.asarray(vel))
        return float(hypot(v[0], v[1])), float(atan2(v[1], v[0]))

    def _fighter(self, parent, motion, flying: int) -> Fighter:
        if motion is None:
            return Fighter(alive=False)
        x, y = self._team_pos(motion.pos())
        speed, heading = self._team_heading(motion.vel())
        return Fighter(
            alive=True,
            x=x,
            y=y,
            heading=heading,
            speed=speed,
            missiles=int(parent.observables.at_p("/weapon/remMsls")()),
            launchable=bool(parent.observables.at_p("/weapon/launchable")()),
            flying_missiles=flying,
            mws_count=len(parent.observables.at_p("/sensor/mws/track")),
        )

    def _escort(self, shared) -> Escort:
        # 護衛対象機の名前は "<陣営>/<陣営>E"(戦闘機は "<陣営>/<陣営>F1" など)
        escort = next((v for name, v in shared.items() if name.endswith("E")), None)
        if escort is None or not escort.at("isAlive")():
            return Escort(alive=False)
        motion = MotionState(escort.at("motion")).transformTo(self.getLocalCRS())
        x, y = self._team_pos(motion.pos())
        speed, heading = self._team_heading(motion.vel())
        return Escort(alive=True, x=x, y=y, heading=heading, speed=speed)

    def _tracks(self, parents, motions, fighters) -> tuple[Track, ...]:
        """編隊で共有された敵の航跡を、枠に入れる順に並べて返す。self.tracks も同じ順にする。"""
        source = next((p for p in parents if p.isAlive()), None)
        if source is None:
            self.tracks = []
            return ()
        raw = [
            Track3D(t).transformTo(self.getLocalCRS())
            for t in source.observables.at_p("/sensor/track")
        ]
        tracks = []
        for track in raw:
            x, y = self._team_pos(track.pos())
            speed, heading = self._team_heading(track.vel())
            rnorm = tuple(
                float(calcRNorm(p, m, track, False)) if m is not None else None
                for p, m in zip(parents, motions, strict=True)
            )
            tracks.append(Track(x=x, y=y, heading=heading, speed=speed, rnorm=rnorm))
        order = order_tracks(tracks, fighters)
        self.tracks = [raw[i] for i in order]
        return tuple(tracks[i] for i in order)

    def _missiles(self, parents, shared, now: float):
        """飛行中の自弾と、自機ごとの飛行中の弾の数を返す。

        撃墜された自機の弾も飛び続けるので、自機の observables ではなく shared から読む。
        目標は truth の文字列のまま返し、航跡を並べた後で枠の位置に置き換える。
        """
        missiles, flying = [], [0] * spec.NUM_FIGHTERS
        for owner, parent in enumerate(parents):
            info = shared.get(parent.getFullName())
            if info is None:
                continue
            for m in info.at_p("/weapon/missiles"):
                if not (m.at("isAlive")() and m.at("hasLaunched")()):
                    continue
                motion = MotionState(m.at("motion")).transformTo(self.getLocalCRS())
                x, y = self._team_pos(motion.pos())
                speed, heading = self._team_heading(motion.vel())
                missiles.append(
                    {
                        "x": x,
                        "y": y,
                        "heading": heading,
                        "speed": speed,
                        "time_since_launch": now - float(m.at_p("/launchedT/value")()),
                        # observables では "GUIDED" / "SELF" / "MEMORY"
                        "mode": str(m.at("mode")()).lower(),
                        "owner": owner,
                        "target": str(Track3D(m.at("target")).truth),
                    }
                )
                flying[owner] += 1
        return missiles, flying

    def _bearings(self, parents, motions, fighters, pointer: str) -> tuple[Bearing, ...]:
        """方位だけの航跡(MWS か IRST)を返す。並び順は tokens 側で並べ直す。"""
        bearings = []
        for owner, (parent, motion) in enumerate(zip(parents, motions, strict=True)):
            if motion is None:
                continue
            for raw in parent.observables.at_p(pointer):
                # 生の origin はセンサの座標系の原点(0)。ローカル座標系に変換すると自機の位置になる
                track = Track2D(raw).transformTo(self.getLocalCRS())
                x, y = self._team_pos(track.origin())
                d = self.team_origin.relPtoB(np.asarray(track.dir()))
                omega = self.team_origin.relPtoB(np.asarray(track.omega()))
                bearings.append(
                    Bearing(
                        owner=owner,
                        origin_x=x,
                        origin_y=y,
                        bearing=float(atan2(d[1], d[0])),
                        owner_heading=fighters[owner].heading,
                        # 鉛直軸まわりの角速度。陣営座標系も z が下向きなので、正が右回り(方位が増える向き)
                        rate=float(omega[2]),
                    )
                )
        return tuple(bearings)

    # --- 行動 ---

    def deploy(self, action):
        motion = np.asarray(action["motion"], dtype=np.float64).reshape(spec.NUM_FIGHTERS, 2)
        targets = np.asarray(action["target"], dtype=np.int64).reshape(spec.NUM_FIGHTERS)
        # 範囲外の値はシミュレータがクリップするので、ここでは書き換えない
        self.motion_commands = motion.copy()
        visible = self.tracks[: spec.MAX_TRACKS]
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
