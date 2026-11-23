"""観測を Policy 向けに変換し、Policy の行動を機体への指令に変換する Agent(M方式)。"""

from math import atan2, cos, degrees, radians, sin

import numpy as np
from ASRCAISim1.core import Agent, MotionState, Track3D
from BasicAgentUtility.util import TeamOrigin
from gymnasium import spaces

NUM_FIGHTERS = 4
OWN_FEATURES = 5
ACTION_FEATURES = 2


class FormationAgent(Agent):
    def initialize(self):
        super().initialize()
        self.dstHeadings = np.zeros(NUM_FIGHTERS, dtype=np.float64)
        self.dstSpeeds = np.full(NUM_FIGHTERS, 280.0, dtype=np.float64)

    def validate(self):
        ruler = self.manager.getRuler()().observables()
        self.teamOrigin = TeamOrigin(self.getTeam() == ruler["eastSider"], ruler["dLine"])

    def observation_space(self):
        return spaces.Box(-np.inf, np.inf, shape=(NUM_FIGHTERS, OWN_FEATURES), dtype=np.float32)

    def action_space(self):
        low = np.tile([-180.0, 0.0], (NUM_FIGHTERS, 1))
        high = np.tile([180.0, 500.0], (NUM_FIGHTERS, 1))
        return spaces.Box(low, high, shape=(NUM_FIGHTERS, ACTION_FEATURES), dtype=np.float64)

    def makeObs(self):
        """機体ごとに [生存, 前方位置km, 横位置km, 速度m/s, 進行方位deg](陣営座標系)を返す。"""
        obs = np.zeros((NUM_FIGHTERS, OWN_FEATURES), dtype=np.float32)
        for index, parent in enumerate(self._orderedParents()):
            if not parent.isAlive():
                continue
            motion = MotionState(parent.observables["motion"]).transformTo(self.getLocalCRS())
            pos = self.teamOrigin.relPtoB(motion.pos())
            vel = self.teamOrigin.relPtoB(motion.vel())
            obs[index] = [
                1.0,
                pos[0] / 1000.0,
                pos[1] / 1000.0,
                float(np.linalg.norm(vel)),
                degrees(atan2(vel[1], vel[0])),
            ]
        return obs

    def deploy(self, action):
        action = np.asarray(action, dtype=np.float64)
        self.dstHeadings = action[:, 0]
        self.dstSpeeds = action[:, 1]

    def control(self):
        for index, parent in enumerate(self._orderedParents()):
            if not parent.isAlive():
                continue
            az = radians(float(self.dstHeadings[index]))
            dstDir = self.teamOrigin.relBtoP(np.array([cos(az), sin(az), 0.0]))
            original = MotionState(parent.observables["motion"])
            local = original.transformTo(self.getLocalCRS())
            self.commands[parent.getFullName()] = {
                "motion": {
                    "dstDir": original.dirAtoP(dstDir, local.pos(), self.getLocalCRS()),
                    "dstV": float(self.dstSpeeds[index]),
                },
                "weapon": {"launch": False, "target": Track3D().to_json()},
            }

    def _orderedParents(self):
        return [self.parents[port] for port in sorted(self.parents.keys())]
