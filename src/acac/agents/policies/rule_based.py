"""Observation から行動を決める Policy。"""

from math import atan2, cos, degrees, radians, sin

import numpy as np
from ASRCAISim1.policy import StandalonePolicy

CRUISE_SPEED = 280.0
# 戦域は中心から前後・左右とも ±150km(ユース部門の ruler.json の dOut = dLine)
FIELD_HALF_WIDTH_KM = 150.0
# 旋回半径は 280m/s で 1〜2km 程度なので、境界の 10km 手前から外向きの成分を止める
BOUNDARY_MARGIN_KM = 10.0

# FormationAgent.makeObs の列
ALIVE, POS_X, POS_Y = 0, 1, 2


def keep_in_field(x_km, y_km, heading_deg):
    """戦域の外に向かう成分を除いた方位を返す。

    陣営座標系(x: 敵陣方向、y: 横方向)で、境界の手前では外向きの成分を0にし、
    戦域の外にいるときは内向きに向ける。補正後に進む向きがなくなったら戦域中心を向く。
    """
    dx = cos(radians(heading_deg))
    dy = sin(radians(heading_deg))
    dx = _limit_outward(x_km, dx)
    dy = _limit_outward(y_km, dy)
    if dx == 0.0 and dy == 0.0:
        return degrees(atan2(-y_km, -x_km))
    return degrees(atan2(dy, dx))


def _limit_outward(pos_km, direction):
    limit = FIELD_HALF_WIDTH_KM - BOUNDARY_MARGIN_KM
    if pos_km > FIELD_HALF_WIDTH_KM:
        return -1.0
    if pos_km < -FIELD_HALF_WIDTH_KM:
        return 1.0
    if pos_km > limit:
        return min(direction, 0.0)
    if pos_km < -limit:
        return max(direction, 0.0)
    return direction


class RuleBasedPolicy(StandalonePolicy):
    def step(self, observation, reward, done, info, agentFullName, observation_space, action_space):
        action = np.zeros(action_space.shape, dtype=np.float64)
        action[:, 1] = CRUISE_SPEED
        for index, own in enumerate(observation):
            if own[ALIVE] == 0.0:
                continue
            action[index, 0] = keep_in_field(own[POS_X], own[POS_Y], 0.0)
        return action
