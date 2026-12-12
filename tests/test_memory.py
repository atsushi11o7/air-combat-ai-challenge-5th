"""記憶(LSTM)を持つネットワークと、その収集・系列での学習のテスト。"""

import numpy as np
import pytest
import torch
from test_network import PRIVILEGED_DIMS, _observation, _privileged

from acac.models.network import ModelConfig, PolicyNetwork, collate
from acac.policies.neural import NeuralPolicy
from acac.training.ppo.buffer import Trajectory, build_batch, make_sequences
from acac.training.ppo.losses import LossConfig
from acac.training.ppo.rollout import Learner, MatchRecorder
from acac.training.ppo.update import UpdateConfig, ppo_update

SMALL = {"d_model": 32, "num_heads": 2, "ffn_dim": 64, "encoder_layers": 1, "decoder_layers": 1}


def _model(memory_size, seed=0, **extra):
    torch.manual_seed(seed)
    config = ModelConfig(**SMALL, privileged_dims=PRIVILEGED_DIMS, memory_size=memory_size, **extra)
    return PolicyNetwork(config).eval()


def _observations(count):
    # 観測ごとに少しずつ違う(航跡の数と IRST の数を変える)
    return [_observation(tracks=1 + i % 5, irst=i % 7) for i in range(count)]


def _assert_same(a, b):
    for name in ("yaw", "accel", "target", "value"):
        torch.testing.assert_close(getattr(a, name), getattr(b, name))


def _randomize_memory_output(model):
    # 初期化では記憶の出力が0なので、記憶が効くように乱数にする
    with torch.no_grad():
        model.memory_out.weight.normal_(0.0, 0.5)
        model.memory_out.bias.normal_(0.0, 0.5)


def test_zero_initialized_memory_matches_network_without_memory():
    plain = _model(0)
    remembering = _model(16)
    missing, unexpected = remembering.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected
    assert all(name.startswith("memory_") for name in missing)
    obs = collate(_observations(6))
    privileged = _privileged(6)
    state = torch.randn(6, 2, 4, 16)
    with torch.no_grad():
        _assert_same(plain(obs, privileged), remembering(obs, privileged, state=state))


def test_sequence_forward_matches_step_by_step():
    model = _model(16)
    _randomize_memory_output(model)
    sequences, steps = 3, 5
    observations = _observations(sequences * steps)  # 系列ごとに時刻順に並べる
    privileged = _privileged(sequences * steps)
    state0 = torch.randn(sequences, 2, 4, 16)
    with torch.no_grad():
        whole = model(collate(observations), privileged, state=state0, sequence_length=steps)
        state = state0
        for t in range(steps):
            rows = [s * steps + t for s in range(sequences)]
            out = model(
                collate([observations[r] for r in rows]),
                {k: {n: v[rows] for n, v in privileged[k].items()} for k in privileged},
                state=state,
            )
            for name in ("yaw", "accel", "target", "value"):
                torch.testing.assert_close(getattr(out, name), getattr(whole, name)[rows])
            state = out.state
        torch.testing.assert_close(state, whole.state)


def test_memory_changes_output_over_time():
    model = _model(16)
    _randomize_memory_output(model)
    obs = collate(_observations(1))
    with torch.no_grad():
        first = model(obs)
        second = model(obs, state=first.state)
    assert not torch.allclose(first.yaw, second.yaw)


def test_neural_policy_keeps_memory_per_slot_and_resets_on_new_episode():
    policy = NeuralPolicy(_model(16))
    _randomize_memory_output(policy.model)
    obs = _observations(1)
    with pytest.raises(ValueError):
        policy.act(obs)
    policy.act(obs, [("a", 0)])
    after_one = policy.memories["a"][1].clone()
    policy.act(obs, [("a", 0)])
    assert not torch.allclose(policy.memories["a"][1], after_one)
    # 別の試合の観測が同じ枠に来たら記憶ゼロからやり直す
    policy.act(obs, [("a", 1)])
    torch.testing.assert_close(policy.memories["a"][1], after_one)
    # 別の枠は独立
    policy.act(obs, [("b", 0)])
    torch.testing.assert_close(policy.memories["b"][1], after_one)
    policy.reset()
    assert not policy.memories


def test_learner_returns_previous_state_and_tracks_slots():
    learner = Learner(_model(16), "cpu")
    obs, privileged = _observations(2), [_privileged_step() for _ in range(2)]
    first = learner.act(obs, privileged, [(("w", "Blue"), 0), (("w", "Red"), 0)])
    for out in first:
        np.testing.assert_array_equal(out["state"], np.zeros((2, 4, 16), dtype=np.float32))
    second = learner.act(obs, privileged, [(("w", "Blue"), 0), (("w", "Red"), 0)])
    stored = learner.memories[("w", "Blue")][1]
    assert not np.allclose(second[0]["state"], 0.0)
    assert not torch.allclose(stored, torch.as_tensor(second[0]["state"]))


def _privileged_step():
    return {
        "tokens": {
            name: np.random.randn(10, dim).astype(np.float32)
            for name, dim in PRIVILEGED_DIMS.items()
        },  # noqa: E501
        "masks": {name: np.ones(10, dtype=bool) for name in PRIVILEGED_DIMS},
    }


def test_recorder_keeps_only_states_at_sequence_heads():
    recorder = MatchRecorder(["Red"], sequence=(4, 2))
    for step in range(11):
        state = np.full((2, 4, 3), step, dtype=np.float32)
        recorder.record("Red", {}, {}, {}, 0.0, 0.0, state)
    # 系列の始め 4, 8 の burn-in 2 ステップ前
    assert sorted(recorder.trajectories["Red"].states) == [2, 6, 10]
    assert recorder.trajectories["Red"].states[6][0, 0, 0] == 6


def _trajectory(length, states):
    t = Trajectory()
    t.rewards = [0.0] * length
    t.states = states
    return t


def test_make_sequences_splits_trajectories_with_burn_in_and_padding():
    shape = (2, 4, 3)
    first = _trajectory(10, {2: np.full(shape, 2.0), 6: np.full(shape, 6.0)})
    second = _trajectory(3, {})
    seq = make_sequences([first, second], length=4, burn_in=2, memory_shape=shape)
    index = seq.index.tolist()
    mask = seq.loss_mask.tolist()
    # 1本目: [0,4) / [4,8)(burn-in 2,3) / [8,10)(burn-in 6,7、残りは最後のステップで埋める)
    assert index[0] == [0, 1, 2, 3, 3, 3]
    assert mask[0] == [True, True, True, True, False, False]
    assert index[1] == [2, 3, 4, 5, 6, 7]
    assert mask[1] == [False, False, True, True, True, True]
    assert index[2] == [6, 7, 8, 9, 9, 9]
    assert mask[2] == [False, False, True, True, False, False]
    # 2本目はステップ番号を1本目の後ろにずらす
    assert index[3] == [10, 11, 12, 12, 12, 12]
    assert mask[3] == [True, True, True, False, False, False]
    assert seq.state[0].abs().sum() == 0
    assert seq.state[1].flatten()[0] == 2.0
    assert seq.state[2].flatten()[0] == 6.0
    assert seq.state[3].abs().sum() == 0
    # 損失に入れるステップは、各ステップちょうど1回
    covered = sorted(
        i for row, m in zip(index, mask, strict=True) for i, k in zip(row, m, strict=True) if k
    )  # noqa: E501
    assert covered == list(range(13))


def test_make_sequences_rejects_missing_state():
    with pytest.raises(ValueError):
        make_sequences([_trajectory(10, {})], length=4, burn_in=2, memory_shape=(2, 4, 3))


def test_ppo_update_trains_memory_on_sequences():
    model = _model(16).train()
    learner = Learner(model, "cpu")
    recorder = MatchRecorder(["Red"], sequence=(4, 2))
    observations = _observations(11)
    for i, obs in enumerate(observations):
        privileged = _privileged_step()
        out = learner.act([obs], [privileged], [(("w", "Red"), 0)])[0]
        recorder.record(
            "Red", obs, privileged, out["action"], out["log_prob"], out["value"], out["state"]
        )
        recorder.trajectories["Red"].rewards[-1] = 0.1 * (i % 3)
    recorder.trajectories["Red"].complete = True
    batch, dropped = build_batch(
        list(recorder.trajectories.values()), 0.99, 0.95, sequence=(4, 2), memory_shape=(2, 4, 16)
    )
    assert dropped == 0 and len(batch.sequences) == 3
    before = model.memory_out.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    metrics = ppo_update(
        model, optimizer, batch, LossConfig(), UpdateConfig(epochs=2, minibatch_size=12)
    )
    assert np.isfinite(metrics["loss"])
    # 変更前の重みで集めた記録なので、最初のミニバッチでは確率の比がほぼ1
    assert metrics["approx_kl"] < 1.0
    assert not torch.allclose(model.memory_out.weight, before)
