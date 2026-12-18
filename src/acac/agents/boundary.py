"""場外で失格しないためのルール。向き(yaw)と加減速(accel)だけを決める。

場外の罰は陣営の累計が上限に達すると失格になるだけなので、累計が threshold 点になるまでは何もしない。
それ以降は、戦域の端の margin 以内か外にいて外へ向かっている機体を、戦域の中心へ向ける。
座標は陣営座標系(原点は戦域中心。針路は atan2(y, x))。
"""

from dataclasses import dataclass
from math import atan2, cos, pi, sin

from . import obs_spec as spec

# 針路の誤差 [rad] から正規化した yaw 指令への比(opening.py と同じ)
YAW_GAIN = 4.0
# 端に向かう向きの成分がこれより大きければ、まだ外へ向かっているとみなす(約17度以上内向きで解除)
INWARD_COS = -0.3


@dataclass(frozen=True)
class BoundaryGuard:
    """場外のルールの設定。

    Attributes:
        threshold: ルールを使い始める、陣営の場外ペナルティの累計 [点]。
        margin: 戦域の端からこの距離以内に入ったら向きを変える [m]。
    """

    threshold: float
    margin: float

    def command(self, x: float, y: float, heading: float, penalty_total: float):
        """この機体の (yaw, accel) 指令。ルールを使わないときは None。"""
        if penalty_total < self.threshold:
            return None
        limit = spec.FIELD_HALF_WIDTH - self.margin
        outward_x = abs(x) > limit and cos(heading) * (1.0 if x > 0 else -1.0) > INWARD_COS
        outward_y = abs(y) > limit and sin(heading) * (1.0 if y > 0 else -1.0) > INWARD_COS
        if not (outward_x or outward_y):
            return None
        error = (atan2(-y, -x) - heading + pi) % (2 * pi) - pi
        return max(-1.0, min(1.0, YAW_GAIN * error)), 0.0
