import json
import math

import numpy as np
import pytest

from acac.agents import obs_spec as spec
from acac.agents.tokens import Escort, Fighter, Snapshot, Track, build_observation
from acac.training.bc import dataset
from acac.training.bc.dataset import Sample, build_match, load_match, save_match
from acac.training.env.matchmaking import MatchMaker


def _sample(time, tracks=2):
    fighters = (
        Fighter(alive=False),
        *(Fighter(alive=True, x=0.0, y=0.0, heading=0.0, speed=270.0, missiles=6, launchable=True)
          for _ in range(3)),
    )  # fmt: skip
    obs = build_observation(
        Snapshot(
            time=time,
            fighters=fighters,
            escort=Escort(alive=True, x=-120_000.0, y=0.0, heading=math.pi / 2, speed=250.0),
            tracks=tuple(
                Track(x=50_000.0, y=0.0, heading=math.pi, speed=270.0, rnorm=(0.5,) * 4)
                for _ in range(tracks)
            ),
            missiles=(),
            mws=(),
            irst=(),
            penalty_total=0.0,
        )
    )
    valid = obs["fighter_valid"].copy()
    return Sample(
        obs=obs,
        time=time,
        label_time=time + 1.0,
        motion=np.full((4, 2), 0.25, dtype=np.float32),
        motion_valid=valid,
        target=np.array([0, 2, 0, 1]),
        target_valid=valid & np.array([True, True, False, True]),
    )


def _card():
    return {"seed": 7, "players": {"Blue": "benchmark_fixed", "Red": "benchmark_random"}}


def _check_round_trip(data, loaded):
    assert loaded.meta["match_id"] == data.meta["match_id"]
    assert set(loaded.arrays) == set(data.arrays)
    for key, array in data.arrays.items():
        assert loaded.arrays[key].dtype == array.dtype, key
        np.testing.assert_array_equal(loaded.arrays[key], array, err_msg=key)


def test_round_trip_keeps_shapes_dtypes_and_meta(tmp_path):
    samples = {"Blue": [_sample(0.0), _sample(1.0, tracks=0)], "Red": [_sample(0.0)]}
    result = {"winner": "Blue", "scores": {"Blue": 0.7, "Red": 0.3}}
    data = build_match("m1", _card(), result, samples)
    path = tmp_path / "m1.npz"
    save_match(path, data)
    loaded = load_match(path)
    _check_round_trip(data, loaded)
    assert loaded.meta["teams"] == ["Blue", "Red"]
    assert loaded.meta["seed"] == 7
    assert loaded.meta["result"] == result
    # 両陣営が同じファイル(同じ試合 ID)に入る
    assert loaded.arrays["team"].tolist() == [0, 0, 1]
    assert len(loaded) == 3
    assert loaded.arrays["tokens/track"].shape == (
        3,
        spec.MAX_TRACKS,
        spec.TOKEN_SPECS["track"].dim,
    )
    assert loaded.arrays["masks/track"][1].sum() == 0
    np.testing.assert_array_equal(loaded.arrays["target_valid"][0], samples["Blue"][0].target_valid)


def test_team_without_samples_keeps_shapes(tmp_path):
    data = build_match("m2", _card(), None, {})
    save_match(tmp_path / "m2.npz", data)
    loaded = load_match(tmp_path / "m2.npz")
    _check_round_trip(data, loaded)
    assert len(loaded) == 0
    assert loaded.arrays["motion"].shape == (0, spec.NUM_FIGHTERS, 2)


def test_interrupted_save_leaves_no_final_file(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("中断")

    monkeypatch.setattr(dataset.np, "savez_compressed", fail)
    path = tmp_path / "m3.npz"
    with pytest.raises(RuntimeError):
        save_match(path, build_match("m3", _card(), None, {"Blue": [_sample(0.0)]}))
    assert not path.exists()


def test_other_format_version_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "m4.npz"
    save_match(path, build_match("m4", _card(), None, {}))
    monkeypatch.setattr(dataset, "FORMAT_VERSION", dataset.FORMAT_VERSION + 1)
    with pytest.raises(ValueError):
        load_match(path)


def test_recorded_match_round_trip(worker, tmp_path):
    card = MatchMaker(5).make({"Blue": "benchmark_fixed", "Red": "benchmark_random"})
    output = worker.reset(card, remote=[], record=True)
    data = build_match("real", card, output.result, worker.recorder().samples)
    save_match(tmp_path / "real.npz", data)
    loaded = load_match(tmp_path / "real.npz")
    _check_round_trip(data, loaded)
    arrays = loaded.arrays
    assert loaded.meta["result"]["elapsed"] == output.result["elapsed"]
    for index in range(2):
        rows = arrays["team"] == index
        times = arrays["time"][rows]
        # 陣営ごとに、試合の最初から終わりの1秒前まで1秒ずつ並ぶ
        np.testing.assert_array_equal(times, np.arange(output.result["elapsed"]))
        np.testing.assert_array_equal(arrays["label_time"][rows] - times, 1.0)
    # ラベルが有効な機体は、観測の時点で生存している
    assert not (arrays["motion_valid"] & ~arrays["fighter_valid"]).any()
    assert not (arrays["target_valid"] & ~arrays["motion_valid"]).any()


def _resave(path, arrays, meta):
    with open(path, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrays)


def test_file_with_only_meta_is_rejected(tmp_path):
    path = tmp_path / "meta_only.npz"
    data = build_match("m5", _card(), None, {"Blue": [_sample(0.0)]})
    _resave(path, {}, {"format_version": dataset.FORMAT_VERSION, **data.meta})
    with pytest.raises(ValueError):
        load_match(path)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda a: a.update(time=a["time"][:1]),
        lambda a: a.update(motion=a["motion"].astype(np.float64)),
        lambda a: a.update(target=a["target"][:, :2]),
        lambda a: a.update(team=np.array([0, 5])),
    ],
    ids=["rows", "dtype", "shape", "team"],
)
def test_inconsistent_arrays_are_rejected(tmp_path, corrupt):
    data = build_match("m6", _card(), None, {"Blue": [_sample(0.0), _sample(1.0)]})
    arrays = dict(data.arrays)
    corrupt(arrays)
    path = tmp_path / "bad.npz"
    _resave(path, arrays, {"format_version": dataset.FORMAT_VERSION, **data.meta})
    with pytest.raises(ValueError):
        load_match(path)
