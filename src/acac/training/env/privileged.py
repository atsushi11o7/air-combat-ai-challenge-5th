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


def _rel_to_team(east_sider: bool, x: float, y: float) -> tuple[float, float]:
    # BasicAgentUtility の TeamOrigin.relPtoB と同じ変換(符号の入れ替えだけなので値も一致する)
    return (-y, x) if east_sider else (y, -x)


def _pose(east_sider: bool, pos, vel) -> tuple[float, float, float, float, float]:
    """陣営座標系の (x, y, cos 針路, sin 針路, 速さ)。pos / vel は Ruler の座標系。"""
    x, y = _rel_to_team(east_sider, float(pos[0]), float(pos[1]))
    vx, vy = _rel_to_team(east_sider, float(vel[0]), float(vel[1]))
    heading = math.atan2(vy, vx)
    return (x, y, math.cos(heading), math.sin(heading), math.hypot(vx, vy))


class AssetIndex:
    """試合中に使うアセット(戦闘機・護衛対象機・誘導弾)の一覧。

    アセットは試合の開始時にすべて作られ(誘導弾も発射前から存在する)、試合中は増減しない。
    ``getAssets`` での絞り込みは遅いので(毎ステップ行うと特権情報の作成の半分近く。実測)、試合ごとに
    1回だけ作る。

    Attributes:
        aircraft: (陣営, full name, 護衛対象機か, 弱参照) を full name の順に並べたもの。
        missiles: 誘導弾の弱参照。``getAssets`` の順。
        crs: Ruler の座標系。
        east_sider: 東側の陣営名。
        teams: 陣営名の一覧。
    """

    def __init__(self, manager):
        from ASRCAISim1.core import Fighter, Missile

        ruler = manager.getRuler()()
        self.crs = ruler.getLocalCRS()
        self.east_sider = ruler.eastSider
        self.teams = list(ruler.teams)
        aircraft = []
        for weak in manager.getAssets(lambda a: isinstance(a, Fighter)):
            a = weak()
            aircraft.append((a.getTeam(), a.getFullName(), _is_escort(a), weak))
        self.aircraft = sorted(aircraft, key=lambda item: item[1])
        self.missiles = list(manager.getAssets(lambda a: isinstance(a, Missile)))

    def guard_kills(self, alive_before: set[str], radius: float) -> dict[str, int]:
        """前回から撃墜された敵の戦闘機のうち、自陣営の護衛対象機の近くにいたものの数。

        Args:
            alive_before: 前回の時点で生存していた戦闘機(護衛対象機を除く)の full name。
            radius: 護衛対象機からの水平距離の上限 [m]。

        Returns:
            陣営名から、その陣営が撃墜した敵の戦闘機のうち、撃墜時に自陣営の(生存している)
            護衛対象機から radius 以内にいたものの数への対応。
        """
        escorts = {}
        for team, _, escort, weak in self.aircraft:
            if escort and weak().isAlive():
                escorts[team] = weak().motion.transformTo(self.crs).pos()
        counts = {team: 0 for team in self.teams}
        for team, name, escort, weak in self.aircraft:
            if escort or name not in alive_before or weak().isAlive():
                continue
            pos = weak().motion.transformTo(self.crs).pos()
            for defender, escort_pos in escorts.items():
                if defender != team and math.hypot(*(pos[:2] - escort_pos[:2])) <= radius:
                    counts[defender] += 1
        return counts

    def fighter_names_alive(self) -> set[str]:
        """生存している戦闘機(護衛対象機を除く)の full name。"""
        return {name for _, name, escort, weak in self.aircraft if not escort and weak().isAlive()}

    def fighters_alive(self) -> dict[str, int]:
        """陣営ごとの生存している戦闘機(護衛対象機を除く)の数。

        Returns:
            陣営名から機数への対応。
        """
        counts: dict[str, int] = {}
        for team, _, escort, weak in self.aircraft:
            counts.setdefault(team, 0)
            if not escort and weak().isAlive():
                counts[team] += 1
        return counts


def build_privileged(manager, team: str, index: AssetIndex | None = None) -> dict:
    """陣営から見た特権情報を作る。

    Args:
        manager: シミュレータの SimulationManager。
        team: 価値を求める陣営。
        index: その試合の AssetIndex。省略するとその場で作る。

    Returns:
        ``tokens`` と ``masks`` を持つ辞書。それぞれ種類ごとの (枠, 特徴量) の float32 と (枠,) の
        bool。
    """
    if index is None:
        index = AssetIndex(manager)
    return build_privileged_teams(manager, index, [team])[team]


def build_privileged_teams(manager, index: AssetIndex, teams) -> dict[str, dict]:
    """複数の陣営の特権情報をまとめて作る。各機の状態はシミュレータから1回だけ読む。

    Args:
        manager: シミュレータの SimulationManager。
        index: その試合の AssetIndex。
        teams: 価値を求める陣営の一覧。

    Returns:
        陣営名から ``build_privileged`` の形の辞書への対応。
    """
    crs = index.crs
    aircraft = []
    for owner, _, escort, weak in index.aircraft:
        a = weak()
        if a.isAlive():
            motion = a.motion.transformTo(crs)
            aircraft.append((owner, escort, True, motion.pos(), motion.vel(), a.remMsls))
        else:
            aircraft.append((owner, escort, False, None, None, 0))

    now = manager.getTime()
    missiles = []
    for weak in index.missiles:
        m = weak()
        if m.isAlive() and m.hasLaunched:
            motion = m.motion.transformTo(crs)
            missiles.append((m.getTeam(), motion.pos(), motion.vel(), now - m.launchedT))
            if len(missiles) == MAX_MISSILES:
                break

    penalty = manager.getRuler()().totalPenalty
    elapsed = manager.getElapsedTime() / spec.TIME_SCALE
    result = {}
    for team in teams:
        east = team == index.east_sider
        tokens = {
            name: np.zeros((SLOTS[name], dim), np.float32) for name, dim in PRIVILEGED_DIMS.items()
        }
        masks = {name: np.zeros(SLOTS[name], bool) for name in SLOTS}

        # 自陣営を先に、陣営の中は名前の順に並べる(試合をまたいで同じ並びにする)
        ordered = [s for s in aircraft if s[0] == team] + [s for s in aircraft if s[0] != team]
        for i, (owner, escort, alive, pos, vel, rem) in enumerate(ordered[:NUM_AIRCRAFT]):
            row = [float(owner == team), float(escort), float(alive)]
            if alive:
                x, y, c, s, speed = _pose(east, pos, vel)
                row += [
                    x / spec.POSITION_SCALE,
                    y / spec.POSITION_SCALE,
                    c,
                    s,
                    speed / spec.FIGHTER_SPEED_SCALE,
                    rem / spec.MISSILES_PER_FIGHTER,
                ]
            else:
                row += [0.0] * 6
            tokens["aircraft"][i] = row
            masks["aircraft"][i] = True

        for i, (owner, pos, vel, since) in enumerate(missiles):
            x, y, c, s, speed = _pose(east, pos, vel)
            tokens["missile"][i] = [
                float(owner == team),
                x / spec.POSITION_SCALE,
                y / spec.POSITION_SCALE,
                c,
                s,
                speed / spec.MISSILE_SPEED_SCALE,
                since / spec.MISSILE_TIME_SCALE,
            ]
            masks["missile"][i] = True

        enemy = next(t for t in index.teams if t != team)
        tokens["global"][0] = [
            elapsed,
            penalty[team] / spec.PENALTY_LIMIT,
            penalty[enemy] / spec.PENALTY_LIMIT,
        ]
        masks["global"][0] = True
        result[team] = {"tokens": tokens, "masks": masks}
    return result
