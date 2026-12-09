"""Critic に渡す特権情報(シミュレータ内部の情報)を作る。学習時だけ使い、提出物には入れない。

Agent の外側で内部の情報を使うことは認められている(運営回答 2026-11-04)。座標と尺度は観測
(agents/obs_spec)にそろえ、陣営ごとの陣営座標系で表す。
"""

import math

import numpy as np

from ...agents import obs_spec as spec

NUM_AIRCRAFT = 10  # 両陣営の戦闘機4機と護衛対象機1機
MAX_MISSILES = 50  # 両陣営の誘導弾の総数(戦闘機 6発 × 4機 + 護衛対象機 1発、× 2陣営)

AIRCRAFT_FEATURES = (
    "own",
    "escort",
    "alive",
    "x",
    "y",
    "heading_cos",
    "heading_sin",
    "speed",
    "missiles",
)
MISSILE_FEATURES = ("own", "x", "y", "heading_cos", "heading_sin", "speed", "time_since_launch")
GLOBAL_FEATURES = ("time", "own_penalty", "enemy_penalty")

PRIVILEGED_DIMS = {
    "aircraft": len(AIRCRAFT_FEATURES),
    "missile": len(MISSILE_FEATURES),
    "global": len(GLOBAL_FEATURES),
}
SLOTS = {"aircraft": NUM_AIRCRAFT, "missile": MAX_MISSILES, "global": 1}


def _is_escort(asset) -> bool:
    # 護衛対象機の名前は "<陣営>/<陣営>E"(戦闘機は "<陣営>/<陣営>F1" など)
    return asset.getFullName().endswith("E")


def _pose(team_origin, motion) -> tuple[float, float, float, float, float]:
    """陣営座標系の (x, y, cos 針路, sin 針路, 速さ)。"""
    pos = team_origin.relPtoB(np.asarray(motion.pos()))
    vel = team_origin.relPtoB(np.asarray(motion.vel()))
    heading = math.atan2(vel[1], vel[0])
    return (
        float(pos[0]),
        float(pos[1]),
        math.cos(heading),
        math.sin(heading),
        float(math.hypot(vel[0], vel[1])),
    )


def build_privileged(manager, team: str) -> dict:
    """陣営から見た特権情報を作る。

    Args:
        manager: シミュレータの SimulationManager。
        team: 価値を求める陣営。

    Returns:
        ``tokens`` と ``masks`` を持つ辞書。それぞれ種類ごとの (枠, 特徴量) の float32 と (枠,) の
        bool。
    """
    from ASRCAISim1.core import Fighter, Missile
    from BasicAgentUtility.util import TeamOrigin

    ruler = manager.getRuler()()
    crs = ruler.getLocalCRS()
    team_origin = TeamOrigin(team == ruler.eastSider, ruler.dLine)

    tokens = {
        name: np.zeros((SLOTS[name], dim), np.float32) for name, dim in PRIVILEGED_DIMS.items()
    }
    masks = {name: np.zeros(SLOTS[name], bool) for name in SLOTS}

    aircraft = [a() for a in manager.getAssets(lambda a: isinstance(a, Fighter))]
    # 自陣営を先に、陣営の中は名前の順に並べる(試合をまたいで同じ並びにする)
    aircraft.sort(key=lambda a: (a.getTeam() != team, a.getFullName()))
    for i, a in enumerate(aircraft[:NUM_AIRCRAFT]):
        alive = a.isAlive()
        row = [float(a.getTeam() == team), float(_is_escort(a)), float(alive)]
        if alive:
            x, y, c, s, speed = _pose(team_origin, a.motion.transformTo(crs))
            row += [
                x / spec.POSITION_SCALE,
                y / spec.POSITION_SCALE,
                c,
                s,
                speed / spec.FIGHTER_SPEED_SCALE,
                a.remMsls / spec.MISSILES_PER_FIGHTER,
            ]
        else:
            row += [0.0] * 6
        tokens["aircraft"][i] = row
        masks["aircraft"][i] = True

    now = manager.getTime()
    missiles = [
        m()
        for m in manager.getAssets(lambda a: isinstance(a, Missile))
        if m().isAlive() and m().hasLaunched
    ]
    for i, m in enumerate(missiles[:MAX_MISSILES]):
        x, y, c, s, speed = _pose(team_origin, m.motion.transformTo(crs))
        tokens["missile"][i] = [
            float(m.getTeam() == team),
            x / spec.POSITION_SCALE,
            y / spec.POSITION_SCALE,
            c,
            s,
            speed / spec.MISSILE_SPEED_SCALE,
            (now - m.launchedT) / spec.MISSILE_TIME_SCALE,
        ]
        masks["missile"][i] = True

    penalty = ruler.totalPenalty
    enemy = next(t for t in ruler.teams if t != team)
    tokens["global"][0] = [
        manager.getElapsedTime() / spec.TIME_SCALE,
        penalty[team] / spec.PENALTY_LIMIT,
        penalty[enemy] / spec.PENALTY_LIMIT,
    ]
    masks["global"][0] = True
    return {"tokens": tokens, "masks": masks}


def fighters_alive(manager) -> dict[str, int]:
    """陣営ごとの生存している戦闘機(護衛対象機を除く)の数。

    Args:
        manager: シミュレータの SimulationManager。

    Returns:
        陣営名から機数への対応。
    """
    from ASRCAISim1.core import Fighter

    counts: dict[str, int] = {}
    for weak in manager.getAssets(lambda a: isinstance(a, Fighter)):
        a = weak()
        counts.setdefault(a.getTeam(), 0)
        if a.isAlive() and not _is_escort(a):
            counts[a.getTeam()] += 1
    return counts
