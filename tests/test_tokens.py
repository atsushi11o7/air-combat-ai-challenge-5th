import math

import numpy as np
import pytest

from acac.agents import obs_spec as spec
from acac.agents.tokens import (
    Bearing,
    Escort,
    Fighter,
    Missile,
    Snapshot,
    Track,
    build_observation,
    order_tracks,
    out_distance,
    penalty_increment,
)


def _fighter(x=0.0, y=0.0, launchable=True):
    return Fighter(
        alive=True, x=x, y=y, heading=0.0, speed=270.0, missiles=6, launchable=launchable
    )


def _snapshot(**overrides):
    values = {
        "time": 0.0,
        "fighters": tuple(_fighter(y=i * 1000.0) for i in range(spec.NUM_FIGHTERS)),
        "escort": Escort(alive=True, x=-120_000.0, y=0.0, heading=math.pi / 2, speed=250.0),
        "tracks": (),
        "missiles": (),
        "mws": (),
        "irst": (),
        "penalty_total": 0.0,
    }
    values.update(overrides)
    return Snapshot(**values)


def _track(x, y=0.0):
    return Track(x=x, y=y, heading=math.pi, speed=270.0, rnorm=(0.5,) * spec.NUM_FIGHTERS)


def _feature(obs, name, row, feature):
    return obs["tokens"][name][row, spec.TOKEN_SPECS[name].index(feature)]


def test_empty_observation_is_accepted_by_space():
    obs = build_observation(_snapshot())
    assert spec.observation_space().contains(obs)
    for name in ("track", "missile", "mws", "irst"):
        assert not obs["masks"][name].any()
        assert not obs["tokens"][name].any()


def test_always_valid_slots_stay_valid_after_loss():
    fighters = (Fighter(alive=False), *(_fighter() for _ in range(3)))
    obs = build_observation(_snapshot(fighters=fighters, escort=Escort(alive=False)))
    assert obs["masks"]["global"].all()
    assert obs["masks"]["own"].all()
    assert obs["masks"]["own_escort"].all()
    # 撃墜された機体と護衛対象機は、枠は有効のまま特徴量が0
    assert not obs["tokens"]["own"][0].any()
    assert not obs["tokens"]["own_escort"][0].any()
    assert obs["fighter_valid"].tolist() == [False, True, True, True]


def test_full_observation_is_accepted_by_space():
    tracks = tuple(_track(50_000.0 + i * 10_000.0) for i in range(7))
    missiles = tuple(Missile(0.0, 0.0, 0.0, 800.0, float(t), "guided", 0, 0) for t in range(15))
    bearings = tuple(Bearing(i % 4, 0.0, 0.0, 0.1 * i, 0.0, 0.001) for i in range(25))
    obs = build_observation(
        _snapshot(tracks=tracks, missiles=missiles, mws=bearings, irst=bearings)
    )
    assert spec.observation_space().contains(obs)
    for name in ("track", "missile", "mws", "irst"):
        assert obs["masks"][name].all()
    # 航跡の数は切り詰める前の数
    assert _feature(obs, "global", 0, "track_count") == pytest.approx(7 / spec.MAX_TRACKS)
    # 発射が新しい順に残る
    assert _feature(obs, "missile", 0, "time_since_launch") == 0.0


def test_legal_target_follows_launchable_and_tracks():
    fighters = (
        _fighter(),
        _fighter(launchable=False),
        Fighter(alive=False),
        _fighter(),
    )
    obs = build_observation(_snapshot(fighters=fighters, tracks=(_track(50_000.0),) * 2))
    legal = obs["legal_target"]
    assert legal[:, 0].all()
    assert legal[0].tolist() == [True, True, True, False, False, False]
    assert legal[1].tolist() == [True, False, False, False, False, False]
    assert legal[2].tolist() == [True, False, False, False, False, False]


def test_target_in_range_marks_only_known_out_of_range_tracks():
    near = Track(0.0, 0.0, 0.0, 0.0, rnorm=(0.5,) * 4, in_range=(True, False, None, True))
    unknown = _track(50_000.0)  # in_range が空なら射程内とみなす
    far = Track(0.0, 0.0, 0.0, 0.0, rnorm=(0.5,) * 4, in_range=(False,) * 4)
    obs = build_observation(_snapshot(tracks=(near, unknown, far)))
    in_range = obs["target_in_range"]
    assert spec.observation_space().contains(obs)
    assert in_range[:, 0].all()
    assert in_range[:, 1].tolist() == [True, False, True, True]
    assert in_range[:, 2].all()
    assert not in_range[:, 3].any()
    # 航跡のない枠は真のまま(legal_target の側で選べない)
    assert in_range[:, 4:].all()


def test_target_in_range_with_wrong_length_is_rejected():
    track = Track(0.0, 0.0, 0.0, 0.0, rnorm=(0.5,) * 4, in_range=(True,))
    with pytest.raises(ValueError):
        build_observation(_snapshot(tracks=(track,)))


def test_rnorm_is_clipped_only_above():
    track = Track(0.0, 0.0, 0.0, 0.0, rnorm=(-0.4, 10.0, None, 1.0))
    obs = build_observation(_snapshot(tracks=(track,)))
    rnorm = [_feature(obs, "track", 0, f"rnorm_{i}") for i in range(4)]
    assert rnorm == pytest.approx([-0.4, spec.RNORM_MAX, 0.0, 1.0])


def test_missile_target_outside_slots_is_lost():
    tracks = tuple(_track(50_000.0) for _ in range(6))
    missiles = (
        Missile(0.0, 0.0, 0.0, 800.0, 1.0, "self", 2, 1),
        Missile(0.0, 0.0, 0.0, 800.0, 2.0, "memory", 2, 5),
        Missile(0.0, 0.0, 0.0, 800.0, 3.0, "memory", 2, None),
    )
    obs = build_observation(_snapshot(tracks=tracks, missiles=missiles))
    assert _feature(obs, "missile", 0, "target_1") == 1.0
    assert _feature(obs, "missile", 0, "target_lost") == 0.0
    assert _feature(obs, "missile", 1, "target_lost") == 1.0
    assert _feature(obs, "missile", 2, "target_lost") == 1.0


def test_bearings_ignore_received_order():
    a = Bearing(1, 0.0, 0.0, 0.3, 0.0, 0.01)
    b = Bearing(0, 0.0, 0.0, 0.2, 0.0, 0.02)
    first = build_observation(_snapshot(irst=(a, b)))
    second = build_observation(_snapshot(irst=(b, a)))
    np.testing.assert_array_equal(first["tokens"]["irst"], second["tokens"]["irst"])


def test_relative_bearing_wraps_around():
    bearing = Bearing(0, 0.0, 0.0, math.pi - 0.1, -math.pi + 0.1, 0.0)
    obs = build_observation(_snapshot(mws=(bearing,)))
    # 相対方位は -0.2rad(左に少し)。角度の差は cos と sin で表すので ±π をまたいでも連続
    assert _feature(obs, "mws", 0, "relative_cos") == pytest.approx(math.cos(-0.2))
    assert _feature(obs, "mws", 0, "relative_sin") == pytest.approx(math.sin(-0.2))


def test_out_distance_and_penalty():
    assert out_distance(100_000.0, -140_000.0) == 0.0
    assert out_distance(155_000.0, -170_000.0) == 20_000.0
    fighters = (
        _fighter(x=160_000.0),
        _fighter(x=160_000.0),
        Fighter(alive=False, x=200_000.0),
        _fighter(),
    )
    # 生存している2機が10kmずつはみ出して3秒
    assert penalty_increment(fighters, 3.0) == pytest.approx(0.01 * 20 * 3)


def test_order_tracks_by_nearest_alive_fighter():
    fighters = (Fighter(alive=False), _fighter(x=0.0), _fighter(x=0.0), _fighter(x=0.0))
    tracks = [_track(80_000.0), _track(20_000.0), _track(50_000.0)]
    assert order_tracks(tracks, fighters) == [1, 2, 0]


def _features(obs, name, row):
    s = spec.TOKEN_SPECS[name]
    return dict(zip(s.features, obs["tokens"][name][row].tolist(), strict=True))


def test_feature_values_match_names_and_scales():
    fighters = (
        Fighter(
            alive=True,
            x=150_000.0,
            y=-50_000.0,
            heading=math.pi / 2,
            speed=300.0,
            missiles=3,
            launchable=True,
            flying_missiles=2,
            mws_count=4,
        ),
        *(_fighter() for _ in range(3)),
    )
    tracks = (Track(x=20_000.0, y=0.0, heading=math.pi, speed=600.0, rnorm=(0.5, 1.0, 2.0, -0.5)),)
    missile = Missile(10_000.0, 5_000.0, 0.0, 1000.0, 75.0, "self", 3, 0)
    irst = Bearing(2, 30_000.0, -10_000.0, math.pi / 2, 0.0, 0.005)
    obs = build_observation(
        _snapshot(
            time=900.0,
            fighters=fighters,
            tracks=tracks,
            missiles=(missile,),
            irst=(irst,),
            penalty_total=2.5,
        )
    )

    expected_global = {
        "time": 0.5,
        "alive_count": 1.0,
        "team_missiles": (3 + 6 * 3) / 24,
        "track_count": 1 / 5,
        "penalty_total": 0.25,
    }
    expected_own = {
        "alive": 1.0,
        "x": 1.5,
        "y": -0.5,
        "heading_cos": 0.0,
        "heading_sin": 1.0,
        "speed": 1.0,
        "missiles": 0.5,
        "launchable": 1.0,
        "flying_missiles": 2 / 6,
        "mws_count": 0.5,
        "out_distance": 0.0,
    }
    expected_track = {
        "x": 0.2,
        "y": 0.0,
        "heading_cos": -1.0,
        "heading_sin": 0.0,
        "speed": 2.0,
        "rnorm_0": 0.5,
        "rnorm_1": 1.0,
        "rnorm_2": 2.0,
        "rnorm_3": -0.5,
    }
    expected_missile = {
        "x": 0.1,
        "y": 0.05,
        "heading_cos": 1.0,
        "heading_sin": 0.0,
        "speed": 1.0,
        "time_since_launch": 0.5,
        "mode_guided": 0.0,
        "mode_self": 1.0,
        "mode_memory": 0.0,
        **{f"owner_{i}": float(i == 3) for i in range(4)},
        **{f"target_{i}": float(i == 0) for i in range(5)},
        "target_lost": 0.0,
    }
    expected_irst = {
        "origin_x": 0.3,
        "origin_y": -0.1,
        "bearing_cos": 0.0,
        "bearing_sin": 1.0,
        "relative_cos": 0.0,
        "relative_sin": 1.0,
        "bearing_rate": 0.5,
        **{f"owner_{i}": float(i == 2) for i in range(4)},
    }
    for name, expected in [
        ("global", expected_global),
        ("own", expected_own),
        ("track", expected_track),
        ("missile", expected_missile),
        ("irst", expected_irst),
    ]:
        assert _features(obs, name, 0) == pytest.approx(expected, abs=1e-6), name

    escort = _features(obs, "own_escort", 0)
    assert escort["x"] == pytest.approx(-1.2)
    assert escort["speed"] == pytest.approx(250 / 300)


@pytest.mark.parametrize("count", [3, 5])
def test_wrong_number_of_fighters_is_rejected(count):
    with pytest.raises(ValueError):
        build_observation(_snapshot(fighters=tuple(_fighter() for _ in range(count))))


def test_wrong_rnorm_length_is_rejected():
    track = Track(0.0, 0.0, 0.0, 0.0, rnorm=(0.5,) * 3)
    with pytest.raises(ValueError):
        build_observation(_snapshot(tracks=(track,)))
