"""Observation から行動を決める Policy。"""

from math import atan2, cos, degrees, radians, sin

import numpy as np
from ASRCAISim1.policy import StandalonePolicy

from ..formation_agent import ACTION_COLUMNS, ENEMY_COLUMNS, OWN_COLUMNS

CRUISE_SPEED = 280.0
# dstV は機体性能の上限でクリップされるので、最大速度で逃げたいときは大きめの値を渡す
EVADE_SPEED = 500.0
# 戦域は中心から前後・左右とも ±150km(ユース部門の ruler.json の dOut = dLine)
FIELD_HALF_WIDTH_KM = 150.0
# 旋回半径は 280m/s で 1〜2km 程度なので、境界の 10km 手前から外向きの成分を止める
BOUNDARY_MARGIN_KM = 10.0
# rNorm(現在距離を RTail=0、RHead=1 で正規化した値)がこれ以下なら撃つ。
# 目標が背を向けても届く距離に近いほど当たりやすい。BenchMark の kShoot と同じ値
SHOOT_RNORM = 0.25

OWN = {name: i for i, name in enumerate(OWN_COLUMNS)}
ENEMY = {name: i for i, name in enumerate(ENEMY_COLUMNS)}
ACTION = {name: i for i, name in enumerate(ACTION_COLUMNS)}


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


def choose_target(own, enemy):
    """狙う航跡の番号を返す。護衛対象機と推定した航跡があればそれ、なければ最も近い航跡。"""
    valid = np.flatnonzero(enemy[:, ENEMY["valid"]] > 0.0)
    if valid.size == 0:
        return None
    escorts = valid[enemy[valid, ENEMY["escort"]] > 0.0]
    if escorts.size > 0:
        valid = escorts
    rel = enemy[valid][:, [ENEMY["x"], ENEMY["y"]]] - own[[OWN["x"], OWN["y"]]]
    return int(valid[np.argmin(np.linalg.norm(rel, axis=1))])


class RuleBasedPolicy(StandalonePolicy):
    def step(self, observation, reward, done, info, agentFullName, observation_space, action_space):
        own_obs = np.asarray(observation["own"])
        enemy = np.asarray(observation["enemy"])
        r_norm = np.asarray(observation["rNorm"])
        action = np.zeros(action_space.shape, dtype=np.float64)
        action[:, ACTION["speed"]] = CRUISE_SPEED
        action[:, ACTION["target"]] = -1.0
        for index, own in enumerate(own_obs):
            if own[OWN["alive"]] == 0.0:
                continue
            heading = 0.0
            target = choose_target(own, enemy)
            if target is not None:
                dx = enemy[target, ENEMY["x"]] - own[OWN["x"]]
                dy = enemy[target, ENEMY["y"]] - own[OWN["y"]]
                heading = degrees(atan2(dy, dx))
                if (
                    own[OWN["launchable"]] > 0.0
                    and own[OWN["flyingMsls"]] == 0.0
                    and r_norm[index, target] <= SHOOT_RNORM
                ):
                    action[index, ACTION["target"]] = target
            if own[OWN["mwsCount"]] > 0.0:
                # 誘導弾の来る方向に背を向けて、最大速度で逃げる
                heading = own[OWN["mwsBearing"]] + 180.0
                action[index, ACTION["speed"]] = EVADE_SPEED
            heading = (heading + 180.0) % 360.0 - 180.0
            action[index, ACTION["heading"]] = keep_in_field(own[OWN["x"]], own[OWN["y"]], heading)
        return action
