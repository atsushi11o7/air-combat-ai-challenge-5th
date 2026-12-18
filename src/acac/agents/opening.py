"""開始直後だけ、4機を左右に開いてから正面へ向き直るルール。向き(yaw)と加減速(accel)だけを決める。

横位置で外側の2機と内側の2機に分け、左右に1機ずつ入れる。全機がまず正面から angle だけ外側へ向き、
内側の2機は inner_return 秒、外側の2機は outer_return 秒たったら正面へ向き直る。正面から handoff 以内に
なった機体から、ルールをやめてモデルに任せる。加減速は外側と内側で別に決める(内側が先に前へ出ないように)。
座標は陣営座標系(x が敵の方向、y が横。針路は atan2(y, x) で、正の向きが y の増える側)。
"""

from dataclasses import dataclass
from math import pi

# 針路の誤差 [rad] から正規化した yaw 指令への比。約15度のずれで旋回率の上限になる
YAW_GAIN = 4.0


def _wrap(angle: float) -> float:
    return (angle + pi) % (2 * pi) - pi


@dataclass(frozen=True)
class OpeningPlan:
    """開始直後の動き。

    Attributes:
        angle: 最初に正面から外側へ向く角度 [rad]。
        inner_return: 内側の機体が正面へ向き直す時刻 [s]。
        outer_return: 外側の機体が正面へ向き直す時刻 [s]。
        handoff: 向き直したあと、正面からこの角度以内になったらモデルに任せる [rad]。
        inner_accel: 内側の機体の accel 指令(-1〜1)。
        outer_accel: 外側の機体の accel 指令(-1〜1)。
    """

    angle: float
    inner_return: float
    outer_return: float
    handoff: float
    inner_accel: float
    outer_accel: float


def assign_roles(fighters) -> tuple[list[int], list[bool]]:
    """開始時の横位置で、機体ごとの向き(左右)と内側かどうかを決める。

    Args:
        fighters: 自陣営の戦闘機(陣営座標系の ``y`` を持つもの)。

    Returns:
        機体ごとの向き(y の小さい2機が -1、大きい2機が +1)と、内側(y が中央の2機)か。
    """
    order = sorted(range(len(fighters)), key=lambda i: fighters[i].y)
    sides = [-1 if rank < len(order) // 2 else 1 for rank in range(len(order))]
    inner = [len(order) // 4 <= rank < len(order) - len(order) // 4 for rank in range(len(order))]
    result_sides, result_inner = [0] * len(order), [False] * len(order)
    for rank, i in enumerate(order):
        result_sides[i], result_inner[i] = sides[rank], inner[rank]
    return result_sides, result_inner


def finished(plan: OpeningPlan, heading: float, inner: bool, now: float) -> bool:
    """この機体のルールが終わったか(向き直す時刻を過ぎ、正面から handoff 以内)。"""
    return now >= (plan.inner_return if inner else plan.outer_return) and (
        abs(_wrap(heading)) <= plan.handoff
    )


def command(plan: OpeningPlan, heading: float, side: int, inner: bool, now: float):
    """この時刻の (yaw, accel) 指令。

    Args:
        plan: 開始直後の動き。
        heading: 今の針路(陣営座標系)[rad]。
        side: ``assign_roles`` の向き。
        inner: 内側の機体か。
        now: 試合の経過時間 [s]。

    Returns:
        正規化した (yaw, accel)。
    """
    returning = now >= (plan.inner_return if inner else plan.outer_return)
    target = 0.0 if returning else side * plan.angle
    yaw = max(-1.0, min(1.0, YAW_GAIN * _wrap(target - heading)))
    return yaw, plan.inner_accel if inner else plan.outer_accel
