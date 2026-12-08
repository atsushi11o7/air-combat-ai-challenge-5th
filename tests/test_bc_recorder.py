import numpy as np
import pytest

from acac.agents import obs_spec as spec
from acac.training.bc.recorder import accel_label, target_label, yaw_label
from acac.training.env.matchmaking import MatchMaker

MATCH_STEPS = 60


def _direct_accel(accel, accel_min, accel_max):
    # PlanarFighter.cpp の calcDirect(accel → スロットル)
    accel = np.clip(accel, -1.0, 1.0)
    value = accel * abs(accel_max) if accel >= 0 else accel * abs(accel_min)
    return (value - accel_min) / (accel_max - accel_min)


@pytest.mark.parametrize("accel", [-1.0, -0.3, 0.0, 0.4, 1.0])
def test_accel_label_inverts_direct_mode(accel):
    p_cmd = _direct_accel(accel, -4.5, 3.8)
    assert accel_label(p_cmd, -4.5, 3.8) == pytest.approx(accel)


def test_yaw_label_is_normalized_and_clipped():
    assert yaw_label(0.03, 0.06) == pytest.approx(0.5)
    assert yaw_label(-0.1, 0.06) == -1.0


def test_target_label():
    truths = ["a", "b", "c", "d", "e", "f"]
    assert target_label(False, "", False, truths) == (0, True)
    assert target_label(True, "c", True, truths) == (3, True)
    # 撃てない状態の射撃と、枠に入っていない航跡(6番目)への射撃は無効
    assert target_label(True, "c", False, truths) == (0, False)
    assert target_label(True, "f", True, truths) == (0, False)


def _play(worker, seed):
    """TokenAgent(Blue、ランダムな合法行動)と BenchMark の試合を記録しながら進める。"""
    rng = np.random.default_rng(seed)
    card = MatchMaker(seed).make({"Blue": "token", "Red": "benchmark_fixed"})
    output = worker.reset(card, remote=["Blue"], record=True)
    recorder = worker.recorder()
    observed, actions, pending = [], [], []
    for _ in range(MATCH_STEPS):
        if output.done:
            break
        ((name, obs),) = output.obs.items()
        pending.append(recorder.pending["Blue"])
        legal = obs["legal_target"]
        action = {
            # 範囲外の値も送り、ラベルが送った値をクリップしたものになるか確かめる
            "motion": rng.uniform(-1.2, 1.2, (spec.NUM_FIGHTERS, 2)).astype(np.float32),
            "target": np.array([rng.choice(np.flatnonzero(row)) for row in legal]),
        }
        observed.append(obs)
        actions.append(action)
        output = worker.step({name: action})
    # Callback は試合をまたいで使い回され、次の reset で samples が作り直される
    return recorder.samples, observed, actions, pending


@pytest.fixture(scope="module")
def matches(worker):
    # 同じワーカーで2試合続けて回し、試合をまたいだ状態のずれも見る
    return [_play(worker, seed) for seed in (3, 4)]


def _assert_same(a, b):
    for name in spec.TOKEN_SPECS:
        np.testing.assert_array_equal(a["tokens"][name], b["tokens"][name], err_msg=name)
        np.testing.assert_array_equal(a["masks"][name], b["masks"][name], err_msg=name)
    np.testing.assert_array_equal(a["legal_target"], b["legal_target"])
    np.testing.assert_array_equal(a["fighter_valid"], b["fighter_valid"])


def test_recorded_observation_matches_token_agent(matches):
    for samples_by_team, observed, _, pending in matches:
        # 記録前の観測(その時刻の最新)と、ラベルを付けて記録した観測の両方を比べる
        for obs, waiting in zip(observed, pending, strict=True):
            _assert_same(obs, waiting.obs)
        samples = samples_by_team["Blue"]
        assert len(samples) >= len(observed) - 1
        for obs, sample in zip(observed, samples, strict=False):
            _assert_same(obs, sample.obs)


def test_labels_match_sent_actions(matches):
    fired = 0
    for samples_by_team, _, actions, _ in matches:
        for action, sample in zip(actions, samples_by_team["Blue"], strict=False):
            valid = sample.motion_valid
            expected = np.clip(action["motion"], -1.0, 1.0)
            np.testing.assert_allclose(sample.motion[valid], expected[valid], atol=1e-6)
            assert (sample.target_valid <= valid).all()
            # 合法 mask で選んだ射撃は TokenAgent が出せるので、ラベルは送った目標と一致する
            chosen = sample.target_valid
            np.testing.assert_array_equal(sample.target[chosen], action["target"][chosen])
            fired += int((sample.target[chosen] > 0).sum())
    assert fired > 0


def test_samples_are_one_second_apart_within_each_match(matches):
    for samples_by_team, observed, _, _ in matches:
        for team, samples in samples_by_team.items():
            times = np.array([s.time for s in samples])
            label_times = np.array([s.label_time for s in samples])
            # 試合の最初から1秒ずつ並び、前の試合のサンプルは混ざらない
            np.testing.assert_array_equal(times, np.arange(len(samples), dtype=float))
            np.testing.assert_array_equal(label_times - times, 1.0)
            assert len(samples) == len(observed), team


def test_benchmark_samples_are_valid(matches):
    space = spec.observation_space()
    samples = matches[0][0]["Red"]
    assert samples
    for sample in samples:
        assert space.contains(sample.obs)
        assert (sample.motion_valid <= sample.obs["fighter_valid"]).all()
        assert (np.abs(sample.motion) <= 1.0).all()
        assert ((sample.target >= 0) & (sample.target <= spec.MAX_TRACKS)).all()
