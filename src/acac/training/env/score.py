"""試合の得点。src/fight.py の Fight.run と同じ式で計算する(得点は Ruler の observables に含まれない)。"""

TEAMS = ("Blue", "Red")


def winner_score(hits: int, launched: int, elapsed: float) -> float:
    """勝った陣営の得点を計算する。

    Args:
        hits: 命中弾数。
        launched: 射撃弾数。
        elapsed: 試合の経過秒数。

    Returns:
        勝者の得点。敗者の得点は 1 からこれを引いたもの。
    """
    accuracy = hits / launched if launched > 0 else 0.0
    # 900秒までは満点、1800秒で0になる
    speed = 1.0 if elapsed < 900.0 else max(0.0, 2.0 - elapsed / 900.0)
    return 0.6 + 0.3 * accuracy + 0.1 * speed


def episode_scores(
    winner: str, end_reason: str, hits: dict[str, int], launched: dict[str, int], elapsed: float
) -> dict[str, float]:
    """試合の両陣営の得点を計算する。

    Args:
        winner: "Blue" / "Red" / それ以外(引き分け)。
        end_reason: Ruler の EndReason の名前。
        hits: 陣営ごとの命中弾数。
        launched: 陣営ごとの射撃弾数。
        elapsed: 試合の経過秒数。

    Returns:
        陣営ごとの得点。
    """
    # 護衛対象機の撃破(ELIMINATION)と失格(PENALTY)は同じ式。それ以外(時間切れ)は引き分け
    if end_reason not in ("ELIMINATION", "PENALTY") or winner not in TEAMS:
        return {team: 0.5 for team in TEAMS}
    loser = TEAMS[1 - TEAMS.index(winner)]
    score = winner_score(hits[winner], launched[winner], elapsed)
    return {winner: score, loser: 1.0 - score}
