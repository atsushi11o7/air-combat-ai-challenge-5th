"""Observation から行動を決める Policy。"""

from math import atan2, cos, degrees, radians, sin

import numpy as np
from ASRCAISim1.policy import StandalonePolicy

from ..agents.formation_agent import ACTION_COLUMNS, ENEMY_COLUMNS, ESCORT_COLUMNS, OWN_COLUMNS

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
# 護衛対象機は武装がなく、回避も MWS が鳴ってからなので、戦闘機より遠くから撃つ
ESCORT_SHOOT_RNORM = 0.5
# 敵戦闘機がこの距離以内なら、護衛対象機より優先して対応する。レーダの探知距離(約80km)より内側
ENGAGE_RANGE_KM = 50.0
# 護衛対象機を撃つために残しておく弾数。敵戦闘機にはこれを超える分だけ撃つ
ESCORT_RESERVE = 2
# 撃った後に目標から逸らす角度。レーダの覆域(正面 ±90 度)に目標を残す
CRANK_ANGLE = 50.0

OWN = {name: i for i, name in enumerate(OWN_COLUMNS)}
ENEMY = {name: i for i, name in enumerate(ENEMY_COLUMNS)}
ESCORT = {name: i for i, name in enumerate(ESCORT_COLUMNS)}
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


def nearest(own, enemy, escort):
    """自機に最も近い航跡の番号と距離 [km] を返す。escort で護衛対象機かどうかを選ぶ。"""
    rows = np.flatnonzero(
        (enemy[:, ENEMY["valid"]] > 0.0) & ((enemy[:, ENEMY["escort"]] > 0.0) == escort)
    )
    if rows.size == 0:
        return None, np.inf
    rel = enemy[rows][:, [ENEMY["x"], ENEMY["y"]]] - own[[OWN["x"], OWN["y"]]]
    dist = np.linalg.norm(rel, axis=1)
    i = int(np.argmin(dist))
    return int(rows[i]), float(dist[i])


def bearing(own, x, y):
    return degrees(atan2(y - own[OWN["y"]], x - own[OWN["x"]]))


def crank_heading(target_bearing):
    """目標をレーダの視野(正面 ±90 度)に残したまま、自陣側に斜めに離れる方位。"""
    candidates = [target_bearing + CRANK_ANGLE, target_bearing - CRANK_ANGLE]
    return min(candidates, key=lambda h: cos(radians(h)))


def decide(own, enemy, escort, r_norm):
    """1機分の (方位, 速度, 狙う航跡の番号) を返す。番号が -1 なら撃たない。"""
    fighter, fighter_dist = nearest(own, enemy, escort=False)
    escort_row, _ = nearest(own, enemy, escort=True)
    can_shoot = own[OWN["launchable"]] > 0.0 and own[OWN["flyingMsls"]] == 0.0

    # 1. 回避: 誘導弾の来る方向に背を向けて、最大速度で逃げる
    if own[OWN["mwsCount"]] > 0.0:
        return own[OWN["mwsBearing"]] + 180.0, EVADE_SPEED, -1

    # 2. 誘導支援: 自弾が飛んでいる間は、目標をレーダで捉え続ける
    if own[OWN["flyingMsls"]] > 0.0:
        row = fighter if fighter is not None else escort_row
        if row is not None:
            b = bearing(own, enemy[row, ENEMY["x"]], enemy[row, ENEMY["y"]])
            return crank_heading(b), CRUISE_SPEED, -1

    # 3. 護衛対象機が射程に入っていれば撃つ
    if escort_row is not None and can_shoot and r_norm[escort_row] <= ESCORT_SHOOT_RNORM:
        b = bearing(own, enemy[escort_row, ENEMY["x"]], enemy[escort_row, ENEMY["y"]])
        return b, CRUISE_SPEED, escort_row

    # 4. 近くの敵戦闘機に対応する
    if fighter is not None and fighter_dist <= ENGAGE_RANGE_KM:
        b = bearing(own, enemy[fighter, ENEMY["x"]], enemy[fighter, ENEMY["y"]])
        shoot = (
            can_shoot and own[OWN["remMsls"]] > ESCORT_RESERVE and r_norm[fighter] <= SHOOT_RNORM
        )
        return b, CRUISE_SPEED, fighter if shoot else -1

    # 5. 護衛対象機に向かう。見えていなければ最後に見た位置へ
    if escort_row is not None:
        b = bearing(own, enemy[escort_row, ENEMY["x"]], enemy[escort_row, ENEMY["y"]])
        return b, CRUISE_SPEED, -1
    if escort[ESCORT["known"]] > 0.0:
        return bearing(own, escort[ESCORT["x"]], escort[ESCORT["y"]]), CRUISE_SPEED, -1

    # 6. 何も分からなければ敵陣へ進む
    return 0.0, CRUISE_SPEED, -1


class RuleBasedPolicy(StandalonePolicy):
    def step(self, observation, reward, done, info, agentFullName, observation_space, action_space):
        own_obs = np.asarray(observation["own"])
        enemy = np.asarray(observation["enemy"])
        escort = np.asarray(observation["escort"])
        r_norm = np.asarray(observation["rNorm"])
        action = np.zeros(action_space.shape, dtype=np.float64)
        action[:, ACTION["target"]] = -1.0
        for index, own in enumerate(own_obs):
            if own[OWN["alive"]] == 0.0:
                continue
            heading, speed, target = decide(own, enemy, escort, r_norm[index])
            heading = (heading + 180.0) % 360.0 - 180.0
            action[index, ACTION["heading"]] = keep_in_field(own[OWN["x"]], own[OWN["y"]], heading)
            action[index, ACTION["speed"]] = speed
            action[index, ACTION["target"]] = target
        return action
