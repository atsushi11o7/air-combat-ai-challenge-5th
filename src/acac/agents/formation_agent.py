"""観測を Policy 向けに変換し、Policy の行動を機体への指令に変換する Agent(M方式)。

位置・方位はすべて陣営座標系(x: 敵陣方向 [km]、y: 横方向 [km]、方位は x 軸から [deg])。
"""

from math import atan2, cos, degrees, radians, sin

import numpy as np
from ASRCAISim1.core import Agent, MotionState, Track2D, Track3D
from BasicAgentUtility.util import TeamOrigin, calcRNorm
from gymnasium import spaces

NUM_FIGHTERS = 4
# 彼機は戦闘機4機と護衛対象機1機
MAX_TRACKS = 5

# observation["own"] の列
OWN_COLUMNS = (
    "alive",
    "x",
    "y",
    "speed",
    "heading",
    "remMsls",
    "launchable",
    "flyingMsls",
    "mwsCount",
    "mwsBearing",
)
# observation["enemy"] の列
ENEMY_COLUMNS = ("valid", "x", "y", "speed", "heading", "escort")
# observation["escort"] の列。護衛対象機と推定した航跡を最後に見た位置と、その経過秒
ESCORT_COLUMNS = ("known", "x", "y", "age")
# observation["rNorm"] の、自機が死んでいるか航跡がない組の値
NO_RANGE = 99.0

# action の列。target は狙う航跡の番号(observation["enemy"] の行)。負なら撃たない
ACTION_COLUMNS = ("heading", "speed", "target")

# 護衛対象機の推定に使う値
# 護衛対象機は RCS が戦闘機の16倍で、戦闘機(約80km)の倍の約160kmで探知される。
# 味方のどの機体からも 110km 以上離れて探知された航跡は護衛対象機とみなす
ESCORT_DETECTION_RANGE_KM = 110.0
# 護衛対象機は敵陣側 120km の線分(南北 ±100km)の周りを 250m/s で周回する
ESCORT_ORBIT_X_KM = 120.0
ESCORT_ORBIT_X_TOLERANCE_KM = 20.0
ESCORT_ORBIT_Y_LIMIT_KM = 120.0
ESCORT_SPEED = 250.0
ESCORT_SPEED_TOLERANCE = 5.0


def _col(columns, name):
    return columns.index(name)


class FormationAgent(Agent):
    def initialize(self):
        super().initialize()
        self.dstHeadings = np.zeros(NUM_FIGHTERS, dtype=np.float64)
        self.dstSpeeds = np.full(NUM_FIGHTERS, 280.0, dtype=np.float64)
        self.launchTargets = [None] * NUM_FIGHTERS
        self.tracks = []
        # 航跡の truth(機体ごとの UUID)のうち、護衛対象機と推定したもの
        self.escortTruths = set()
        self.lastEscort = None  # (x [km], y [km], 経過時間 [s])

    def validate(self):
        ruler = self.manager.getRuler()().observables()
        self.teamOrigin = TeamOrigin(self.getTeam() == ruler["eastSider"], ruler["dLine"])

    def observation_space(self):
        return spaces.Dict(
            {
                "own": spaces.Box(
                    -np.inf, np.inf, shape=(NUM_FIGHTERS, len(OWN_COLUMNS)), dtype=np.float32
                ),
                "enemy": spaces.Box(
                    -np.inf, np.inf, shape=(MAX_TRACKS, len(ENEMY_COLUMNS)), dtype=np.float32
                ),
                "escort": spaces.Box(
                    -np.inf, np.inf, shape=(len(ESCORT_COLUMNS),), dtype=np.float32
                ),
                "rNorm": spaces.Box(
                    -np.inf, np.inf, shape=(NUM_FIGHTERS, MAX_TRACKS), dtype=np.float32
                ),
            }
        )

    def action_space(self):
        low = np.tile([-180.0, 0.0, -1.0], (NUM_FIGHTERS, 1))
        high = np.tile([180.0, 500.0, MAX_TRACKS - 1], (NUM_FIGHTERS, 1))
        return spaces.Box(low, high, shape=(NUM_FIGHTERS, len(ACTION_COLUMNS)), dtype=np.float64)

    def makeObs(self):
        parents = self._orderedParents()
        motions = [
            MotionState(p.observables["motion"]).transformTo(self.getLocalCRS())
            if p.isAlive()
            else None
            for p in parents
        ]
        self.tracks = self._collectTracks(parents, motions)
        return {
            "own": self._ownObs(parents, motions),
            "enemy": self._enemyObs(),
            "escort": self._escortObs(),
            "rNorm": self._rNormObs(parents, motions),
        }

    def deploy(self, action):
        action = np.asarray(action, dtype=np.float64)
        self.dstHeadings = action[:, _col(ACTION_COLUMNS, "heading")]
        self.dstSpeeds = action[:, _col(ACTION_COLUMNS, "speed")]
        for index, parent in enumerate(self._orderedParents()):
            self.launchTargets[index] = None
            target = int(round(action[index, _col(ACTION_COLUMNS, "target")]))
            if not parent.isAlive() or not 0 <= target < len(self.tracks):
                continue
            track = self.tracks[target]
            if parent.isLaunchableAt(track):
                self.launchTargets[index] = track

    def control(self):
        for index, parent in enumerate(self._orderedParents()):
            if not parent.isAlive():
                continue
            az = radians(float(self.dstHeadings[index]))
            dstDir = self.teamOrigin.relBtoP(np.array([cos(az), sin(az), 0.0]))
            original = MotionState(parent.observables["motion"])
            local = original.transformTo(self.getLocalCRS())
            target = self.launchTargets[index]
            self.commands[parent.getFullName()] = {
                "motion": {
                    "dstDir": original.dirAtoP(dstDir, local.pos(), self.getLocalCRS()),
                    "dstV": float(self.dstSpeeds[index]),
                },
                "weapon": {
                    "launch": target is not None,
                    "target": (target if target is not None else Track3D()).to_json(),
                },
            }
            # 射撃指示は1回だけ出す。人間介入モデルが記憶し、3秒後に承認する
            self.launchTargets[index] = None

    def _orderedParents(self):
        return [self.parents[port] for port in sorted(self.parents.keys())]

    def _collectTracks(self, parents, motions):
        """編隊で共有された彼機の航跡を、編隊の中心に近い順に最大 MAX_TRACKS 個返す。"""
        source = next((p for p in parents if p.isAlive()), None)
        if source is None:
            return []
        tracks = [
            Track3D(t).transformTo(self.getLocalCRS())
            for t in source.observables.at_p("/sensor/track")
        ]
        alivePos = [self._teamPos(m.pos()) for m in motions if m is not None]
        center = np.mean(alivePos, axis=0)
        for track in tracks:
            if self._looksLikeEscort(track, alivePos):
                self.escortTruths.add(str(track.truth))
        tracks.sort(key=lambda t: float(np.linalg.norm(self._teamPos(t.pos()) - center)))
        return tracks[:MAX_TRACKS]

    def _looksLikeEscort(self, track, alivePos):
        pos = self._teamPos(track.pos())
        nearest = min(float(np.linalg.norm(pos - p)) for p in alivePos)
        if nearest >= ESCORT_DETECTION_RANGE_KM:
            return True
        vel = self.teamOrigin.relPtoB(track.vel())
        speed = float(np.linalg.norm(vel[:2]))
        return (
            abs(pos[0] - ESCORT_ORBIT_X_KM) <= ESCORT_ORBIT_X_TOLERANCE_KM
            and abs(pos[1]) <= ESCORT_ORBIT_Y_LIMIT_KM
            and abs(speed - ESCORT_SPEED) <= ESCORT_SPEED_TOLERANCE
        )

    def _ownObs(self, parents, motions):
        obs = np.zeros((NUM_FIGHTERS, len(OWN_COLUMNS)), dtype=np.float32)
        for index, (parent, motion) in enumerate(zip(parents, motions, strict=True)):
            if motion is None:
                continue
            pos = self._teamPos(motion.pos())
            speed, heading = self._speedAndHeading(motion.vel())
            mws = [
                Track2D(t).transformTo(self.getLocalCRS())
                for t in parent.observables.at_p("/sensor/mws/track")
            ]
            mwsBearing = 0.0
            if mws:
                d = self.teamOrigin.relPtoB(mws[0].dir())
                mwsBearing = degrees(atan2(d[1], d[0]))
            row = {
                "alive": 1.0,
                "x": pos[0],
                "y": pos[1],
                "speed": speed,
                "heading": heading,
                "remMsls": parent.observables.at_p("/weapon/remMsls")(),
                "launchable": float(parent.observables.at_p("/weapon/launchable")()),
                "flyingMsls": self._countFlyingMissiles(parent),
                "mwsCount": len(mws),
                "mwsBearing": mwsBearing,
            }
            obs[index] = [row[c] for c in OWN_COLUMNS]
        return obs

    def _enemyObs(self):
        obs = np.zeros((MAX_TRACKS, len(ENEMY_COLUMNS)), dtype=np.float32)
        for index, track in enumerate(self.tracks):
            pos = self._teamPos(track.pos())
            speed, heading = self._speedAndHeading(track.vel())
            row = {
                "valid": 1.0,
                "x": pos[0],
                "y": pos[1],
                "speed": speed,
                "heading": heading,
                "escort": float(str(track.truth) in self.escortTruths),
            }
            obs[index] = [row[c] for c in ENEMY_COLUMNS]
        return obs

    def _escortObs(self):
        now = self.manager.getElapsedTime()
        for track in self.tracks:
            if str(track.truth) in self.escortTruths:
                pos = self._teamPos(track.pos())
                self.lastEscort = (pos[0], pos[1], now)
                break
        if self.lastEscort is None:
            return np.zeros(len(ESCORT_COLUMNS), dtype=np.float32)
        x, y, seen = self.lastEscort
        return np.array([1.0, x, y, now - seen], dtype=np.float32)

    def _rNormObs(self, parents, motions):
        obs = np.full((NUM_FIGHTERS, MAX_TRACKS), NO_RANGE, dtype=np.float32)
        for i, (parent, motion) in enumerate(zip(parents, motions, strict=True)):
            if motion is None:
                continue
            for j, track in enumerate(self.tracks):
                obs[i, j] = calcRNorm(parent, motion, track, False)
        return obs

    def _teamPos(self, pos):
        """ローカル座標の位置 [m] を陣営座標系の水平位置 [km] にする。"""
        return self.teamOrigin.relPtoB(pos)[:2] / 1000.0

    def _speedAndHeading(self, vel):
        v = self.teamOrigin.relPtoB(vel)
        return float(np.linalg.norm(v[:2])), degrees(atan2(v[1], v[0]))

    @staticmethod
    def _countFlyingMissiles(parent):
        return sum(
            1
            for m in parent.observables.at_p("/weapon/missiles")
            if m.at("isAlive")() and m.at("hasLaunched")()
        )
