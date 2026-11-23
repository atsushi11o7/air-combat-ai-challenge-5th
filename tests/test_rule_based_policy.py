import pytest

from acac.agents.policies.rule_based import keep_in_field


@pytest.mark.parametrize(
    ("x", "y", "heading", "expected"),
    [
        (0.0, 0.0, 30.0, 30.0),  # 戦域の内側では変えない
        (145.0, 0.0, 0.0, 180.0),  # 前方の境界の手前で前に進めないなら中心へ
        (145.0, 0.0, 45.0, 90.0),  # 前向きの成分だけ除く
        (145.0, 0.0, 135.0, 135.0),  # 内向きならそのまま
        (0.0, -145.0, -90.0, 0.0),  # 横方向でも同じ(中心は真前)
        (155.0, 0.0, 90.0, 135.0),  # 戦域の外では内向きに戻す
        (-145.0, 145.0, 135.0, -45.0),  # 角では中心へ
    ],
)
def test_keep_in_field(x, y, heading, expected):
    diff = (keep_in_field(x, y, heading) - expected + 180.0) % 360.0 - 180.0
    assert diff == pytest.approx(0.0, abs=1e-9)
