"""抽出済みの値から、観測の仕様(obs_spec)どおりの token と mask を作る。

シミュレータに依存しない。入力は TokenAgent が observables から取り出した値で、位置と角度は
陣営座標系(戦域中心が原点、敵陣の方向が x)に変換済み、単位は m、m/s、rad、s とする。
"""

import math
from dataclasses import dataclass

import numpy as np

from . import obs_spec as spec

MISSILE_MODES = ("guided", "self", "memory")


@dataclass(frozen=True)
class Fighter:
    """自機の状態。撃墜された機体は alive=False で、他の値は使わない。

    Attributes:
        alive: 生存しているか。
        x: 位置 [m]。
        y: 位置 [m]。
        heading: 針路 [rad]。
        speed: 速度 [m/s]。
        missiles: 残弾。
        launchable: 今撃てるか。
        flying_missiles: 飛行中の自弾の数。
        mws_count: MWS の検出数。
    """

    alive: bool
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0
    missiles: int = 0
    launchable: bool = False
    flying_missiles: int = 0
    mws_count: int = 0


@dataclass(frozen=True)
class Escort:
    """自陣営の護衛対象機の状態。

    Attributes:
        alive: 生存しているか。
        x: 位置 [m]。
        y: 位置 [m]。
        heading: 針路 [rad]。
        speed: 速度 [m/s]。
    """

    alive: bool
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0


@dataclass(frozen=True)
class Track:
    """敵の航跡(レーダ)。

    Attributes:
        x: 位置 [m]。
        y: 位置 [m]。
        heading: 針路 [rad]。
        speed: 速度 [m/s]。
        rnorm: 自機それぞれから見た rNorm。撃墜された自機の分は None。
        in_range: 自機それぞれから見て、目標が今の速度のまま飛び続けたときの射程(Rmax)の内側か。
            撃墜された自機の分は None。空なら、どの自機からも射程内とみなす。
    """

    x: float
    y: float
    heading: float
    speed: float
    rnorm: tuple[float | None, ...]
    in_range: tuple[bool | None, ...] = ()


@dataclass(frozen=True)
class Missile:
    """飛行中の自弾。

    Attributes:
        x: 位置 [m]。
        y: 位置 [m]。
        heading: 針路 [rad]。
        speed: 速度 [m/s]。
        time_since_launch: 発射からの時間 [s]。
        mode: 誘導の状態("guided" / "self" / "memory")。
        owner: 撃った自機の番号。
        target: 目標の航跡の、order_tracks で並べた後の位置。今の航跡にない場合は None。
    """

    x: float
    y: float
    heading: float
    speed: float
    time_since_launch: float
    mode: str
    owner: int
    target: int | None


@dataclass(frozen=True)
class Bearing:
    """方位だけの観測(MWS か IRST)。

    Attributes:
        owner: 観測した自機の番号。
        origin_x: 観測した自機の位置 [m]。
        origin_y: 観測した自機の位置 [m]。
        bearing: 方位 [rad]。
        owner_heading: 観測した自機の針路 [rad]。
        rate: 方位変化率 [rad/s]。MWS では使わない。
    """

    owner: int
    origin_x: float
    origin_y: float
    bearing: float
    owner_heading: float
    rate: float = 0.0


@dataclass(frozen=True)
class Snapshot:
    """1回の観測に使う値の一式。

    Attributes:
        time: 試合の経過時間 [s]。
        fighters: 自機。機体の順(長さ NUM_FIGHTERS)。
        escort: 自陣営の護衛対象機。
        tracks: 敵の航跡。order_tracks で並べたもの。枠に入りきらない分も含める。
        missiles: 飛行中の自弾。
        mws: MWS の検出。
        irst: IRST の検出。
        penalty_total: 陣営の場外ペナルティの累計 [点]。
    """

    time: float
    fighters: tuple[Fighter, ...]
    escort: Escort
    tracks: tuple[Track, ...]
    missiles: tuple[Missile, ...]
    mws: tuple[Bearing, ...]
    irst: tuple[Bearing, ...]
    penalty_total: float


def out_distance(x: float, y: float) -> float:
    """戦域からのはみ出し距離を返す。

    Args:
        x: 位置 [m]。
        y: 位置 [m]。

    Returns:
        東西と南北のはみ出しの大きい方 [m]。戦域の中なら0。
    """
    return max(abs(x) - spec.FIELD_HALF_WIDTH, abs(y) - spec.FIELD_HALF_WIDTH, 0.0)


def penalty_increment(fighters: tuple[Fighter, ...], seconds: float) -> float:
    """経過時間の間に積算される、陣営の場外ペナルティを返す。

    Args:
        fighters: 自機。
        seconds: 前回の積算からの経過時間 [s]。

    Returns:
        積算される点数。
    """
    km = sum(out_distance(f.x, f.y) for f in fighters if f.alive) / 1000.0
    return spec.PENALTY_PER_KM_SECOND * km * seconds


def order_tracks(tracks: list[Track], fighters: tuple[Fighter, ...]) -> list[int]:
    """航跡を枠に入れる順を返す。生存している自機のどれかに近い順。

    射撃目標の番号は、この順の枠の位置を指す。

    Args:
        tracks: 敵の航跡。
        fighters: 自機。

    Returns:
        tracks の添字を並べたもの。
    """
    alive = [f for f in fighters if f.alive]

    def nearest(track: Track) -> float:
        if not alive:
            return math.hypot(track.x, track.y)
        return min(math.hypot(track.x - f.x, track.y - f.y) for f in alive)

    return sorted(range(len(tracks)), key=lambda i: nearest(tracks[i]))


def _empty(name: str) -> tuple[np.ndarray, np.ndarray]:
    s = spec.TOKEN_SPECS[name]
    return np.zeros((s.max_count, s.dim), dtype=spec.FLOAT), np.zeros(s.max_count, dtype=bool)


def _pose(x: float, y: float, heading: float) -> list[float]:
    return [
        x / spec.POSITION_SCALE,
        y / spec.POSITION_SCALE,
        math.cos(heading),
        math.sin(heading),
    ]


def _one_hot(index: int | None, size: int) -> list[float]:
    values = [0.0] * size
    if index is not None and 0 <= index < size:
        values[index] = 1.0
    return values


def _global(snap: Snapshot) -> tuple[np.ndarray, np.ndarray]:
    tokens, mask = _empty("global")
    tokens[0] = [
        snap.time / spec.TIME_SCALE,
        sum(f.alive for f in snap.fighters) / spec.NUM_FIGHTERS,
        sum(f.missiles for f in snap.fighters if f.alive) / spec.TEAM_MISSILES,
        # 枠で切り詰める前の数。入りきらない航跡があることをモデルが知れる
        len(snap.tracks) / spec.MAX_TRACKS,
        snap.penalty_total / spec.PENALTY_LIMIT,
    ]
    mask[0] = True
    return tokens, mask


def _own(snap: Snapshot) -> tuple[np.ndarray, np.ndarray]:
    tokens, mask = _empty("own")
    for i, f in enumerate(snap.fighters):
        # 撃墜された機体も枠は有効のまま、特徴量は0(alive も0)にする
        mask[i] = True
        if not f.alive:
            continue
        tokens[i] = [
            1.0,
            *_pose(f.x, f.y, f.heading),
            f.speed / spec.FIGHTER_SPEED_SCALE,
            f.missiles / spec.MISSILES_PER_FIGHTER,
            float(f.launchable),
            f.flying_missiles / spec.MISSILES_PER_FIGHTER,
            f.mws_count / spec.MAX_MWS,
            out_distance(f.x, f.y) / spec.OUT_DISTANCE_SCALE,
        ]
    return tokens, mask


def _own_escort(snap: Snapshot) -> tuple[np.ndarray, np.ndarray]:
    tokens, mask = _empty("own_escort")
    mask[0] = True
    e = snap.escort
    if e.alive:
        tokens[0] = [1.0, *_pose(e.x, e.y, e.heading), e.speed / spec.FIGHTER_SPEED_SCALE]
    return tokens, mask


def _track(snap: Snapshot) -> tuple[np.ndarray, np.ndarray]:
    tokens, mask = _empty("track")
    for i, t in enumerate(snap.tracks[: spec.MAX_TRACKS]):
        rnorm = [0.0 if r is None else min(r, spec.RNORM_MAX) for r in t.rnorm]
        tokens[i] = [*_pose(t.x, t.y, t.heading), t.speed / spec.FIGHTER_SPEED_SCALE, *rnorm]
        mask[i] = True
    return tokens, mask


def _missile(snap: Snapshot) -> tuple[np.ndarray, np.ndarray]:
    tokens, mask = _empty("missile")
    newest = sorted(snap.missiles, key=lambda m: m.time_since_launch)[: spec.MAX_MISSILES]
    for i, m in enumerate(newest):
        # 目標が枠に入っていない航跡なら、one-hot にできないので見失いと同じに扱う
        in_slot = m.target is not None and m.target < spec.MAX_TRACKS
        mode = MISSILE_MODES.index(m.mode) if m.mode in MISSILE_MODES else None
        tokens[i] = [
            *_pose(m.x, m.y, m.heading),
            m.speed / spec.MISSILE_SPEED_SCALE,
            m.time_since_launch / spec.MISSILE_TIME_SCALE,
            *_one_hot(mode, len(MISSILE_MODES)),
            *_one_hot(m.owner, spec.NUM_FIGHTERS),
            *_one_hot(m.target if in_slot else None, spec.MAX_TRACKS),
            0.0 if in_slot else 1.0,
        ]
        mask[i] = True
    return tokens, mask


def _bearings(name: str, bearings: tuple[Bearing, ...], with_rate: bool):
    tokens, mask = _empty(name)
    # 受け取った並び順は使わない(IRST の並び順の利用はルールで禁止)。自機の番号と方位で並べ直す
    ordered = sorted(bearings, key=lambda b: (b.owner, b.bearing))
    for i, b in enumerate(ordered[: spec.TOKEN_SPECS[name].max_count]):
        relative = b.bearing - b.owner_heading
        values = [
            b.origin_x / spec.POSITION_SCALE,
            b.origin_y / spec.POSITION_SCALE,
            math.cos(b.bearing),
            math.sin(b.bearing),
            math.cos(relative),
            math.sin(relative),
        ]
        if with_rate:
            values.append(b.rate * spec.BEARING_RATE_SCALE)
        tokens[i] = [*values, *_one_hot(b.owner, spec.NUM_FIGHTERS)]
        mask[i] = True
    return tokens, mask


def _validate(snap: Snapshot) -> None:
    # 長さの違いは途中の配列の書き込みで分かりにくいエラーになるので、入口で入力の不具合として止める
    if len(snap.fighters) != spec.NUM_FIGHTERS:
        raise ValueError(f"自機の数が {spec.NUM_FIGHTERS} でない: {len(snap.fighters)}")
    for i, t in enumerate(snap.tracks):
        if len(t.rnorm) != spec.NUM_FIGHTERS:
            raise ValueError(f"航跡 {i} の rNorm の数が {spec.NUM_FIGHTERS} でない: {len(t.rnorm)}")
        if t.in_range and len(t.in_range) != spec.NUM_FIGHTERS:
            raise ValueError(
                f"航跡 {i} の射程内の判定の数が {spec.NUM_FIGHTERS} でない: {len(t.in_range)}"
            )


def build_observation(snap: Snapshot) -> dict:
    """観測を作る。

    Args:
        snap: 観測に使う値の一式。

    Returns:
        obs_spec.observation_space() の形の観測。

    Raises:
        ValueError: 自機の数や、航跡の rNorm の数が NUM_FIGHTERS でない場合。
    """
    _validate(snap)
    builders = {
        "global": _global,
        "own": _own,
        "own_escort": _own_escort,
        "track": _track,
        "missile": _missile,
        "mws": lambda s: _bearings("mws", s.mws, with_rate=False),
        "irst": lambda s: _bearings("irst", s.irst, with_rate=True),
    }
    tokens, masks = {}, {}
    for name, build in builders.items():
        tokens[name], masks[name] = build(snap)

    fighter_valid = np.array([f.alive for f in snap.fighters], dtype=bool)
    legal_target = np.zeros((spec.NUM_FIGHTERS, spec.NUM_TARGETS), dtype=bool)
    legal_target[:, 0] = True
    can_fire = np.array([f.alive and f.launchable for f in snap.fighters], dtype=bool)
    legal_target[:, 1:] = can_fire[:, None] & masks["track"][None, :]
    # 射程の外(分かっているものだけ偽)。航跡の枠の並びは masks["track"] と同じ snap.tracks の順
    target_in_range = np.ones((spec.NUM_FIGHTERS, spec.NUM_TARGETS), dtype=bool)
    for j, track in enumerate(snap.tracks[: spec.MAX_TRACKS]):
        for i, inside in enumerate(track.in_range):
            if inside is False:
                target_in_range[i, j + 1] = False
    return {
        "tokens": tokens,
        "masks": masks,
        "legal_target": legal_target,
        "fighter_valid": fighter_valid,
        "target_in_range": target_in_range,
    }
