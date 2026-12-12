import math

import numpy as np
import pytest
import torch

from acac.agents.tokens import Bearing, Escort, Fighter, Snapshot, Track, build_observation
from acac.models.network import (
    ModelConfig,
    PolicyNetwork,
    collate,
    log_prob,
    sample,
    value_parameters,
)
from acac.training.ppo.buffer import Trajectory, build_batch
from acac.training.ppo.gae import gae
from acac.training.ppo.losses import LossConfig, policy_loss, reference_penalty
from acac.training.ppo.update import UpdateConfig, ppo_update, value_warmup

PRIVILEGED_DIMS = {"aircraft": 7}
SLOTS = 10


def _model(seed=0):
    torch.manual_seed(seed)
    config = ModelConfig(
        d_model=32,
        num_heads=2,
        ffn_dim=64,
        encoder_layers=1,
        decoder_layers=1,
        critic_layers=1,
        privileged_dims=PRIVILEGED_DIMS,
    )
    return PolicyNetwork(config)


def _observation(rng):
    fighters = tuple(
        Fighter(
            alive=True,
            x=rng.uniform(-100_000, -50_000),
            y=rng.uniform(-20_000, 20_000),
            heading=rng.uniform(-math.pi, math.pi),
            speed=270.0,
            missiles=6,
            launchable=True,
        )
        for _ in range(4)
    )
    return build_observation(
        Snapshot(
            time=float(rng.uniform(0, 1200)),
            fighters=fighters,
            escort=Escort(alive=True, x=-120_000.0, y=0.0, heading=math.pi / 2, speed=250.0),
            tracks=tuple(
                Track(
                    x=rng.uniform(0, 50_000),
                    y=rng.uniform(-20_000, 20_000),
                    heading=math.pi,
                    speed=280.0,
                    rnorm=(1.0, 1.0, 1.5, 2.0),
                )
                for _ in range(2)
            ),
            missiles=(),
            mws=(),
            irst=tuple(Bearing(i, -100_000.0, 0.0, 0.1 * i, 0.0, 0.001) for i in range(4)),
            penalty_total=0.0,
        )
    )


def _privileged(rng):
    return {
        "tokens": {"aircraft": rng.standard_normal((SLOTS, 7)).astype(np.float32)},
        "masks": {"aircraft": np.ones(SLOTS, dtype=bool)},
    }


def _trajectories(model, rewards_of, lengths, seed=0, complete=True):
    """モデルで行動を選び、rewards_of(長さ) の報酬を付けた軌跡を作る。"""
    rng = np.random.default_rng(seed)
    trajectories = []
    for length in lengths:
        t = Trajectory(complete=complete)
        observations = [_observation(rng) for _ in range(length)]
        privileged = [_privileged(rng) for _ in range(length)]
        obs = collate(observations)
        priv = {
            k: {n: torch.from_numpy(np.stack([p[k][n] for p in privileged])) for n in p0}
            for k, p0 in privileged[0].items()
        }
        with torch.no_grad():
            out = model(obs, priv)
            action = sample(out)
            logp = log_prob(out, action, obs["fighter_valid"])
        for i in range(length):
            t.observations.append(observations[i])
            t.privileged.append(privileged[i])
            t.actions.append({k: v[i].numpy() for k, v in action.items()})
            t.log_probs.append(logp[i].item())
            t.values.append(out.value[i].item())
        t.rewards = list(rewards_of(length))
        trajectories.append(t)
    return trajectories


def _terminal(score):
    return lambda length: [0.0] * (length - 1) + [score]


# --- GAE ---


def test_gae_with_lambda_one_is_discounted_return_minus_value():
    rewards = np.array([0.1, -0.2, 0.0, 0.5])
    values = np.array([0.3, -0.1, 0.2, 0.4])
    gamma = 0.9
    advantages, returns = gae(rewards, values, gamma, lam=1.0)
    discounted = np.array([sum(gamma**k * r for k, r in enumerate(rewards[t:])) for t in range(4)])
    np.testing.assert_allclose(returns, discounted)
    np.testing.assert_allclose(advantages, discounted - values)


def test_gae_matches_hand_computation():
    rewards = np.array([1.0, 0.0, 2.0])
    values = np.array([0.5, 1.0, 0.5])
    gamma, lam = 0.9, 0.5
    d2 = 2.0 - 0.5
    d1 = 0.0 + gamma * 0.5 - 1.0
    d0 = 1.0 + gamma * 1.0 - 0.5
    a2 = d2
    a1 = d1 + gamma * lam * a2
    a0 = d0 + gamma * lam * a1
    advantages, returns = gae(rewards, values, gamma, lam)
    np.testing.assert_allclose(advantages, [a0, a1, a2])
    np.testing.assert_allclose(returns, advantages + values)


def test_gae_does_not_bootstrap_at_terminal_unless_given():
    rewards, values = np.array([0.0, 0.0]), np.array([0.0, 0.0])
    advantages, _ = gae(rewards, values, gamma=0.5, lam=1.0)
    np.testing.assert_allclose(advantages, [0.0, 0.0])
    advantages, _ = gae(rewards, values, gamma=0.5, lam=1.0, bootstrap_value=4.0)
    np.testing.assert_allclose(advantages, [1.0, 2.0])


def test_terminal_reward_reaches_first_step_with_lambda_one():
    # λ=1・ブートストラップなしなら、最後の報酬は γ^(T-1) だけ割り引かれて最初のステップに届く
    rewards = np.zeros(1800)
    rewards[-1] = 1.0
    advantages, _ = gae(rewards, np.zeros(1800), gamma=0.999, lam=1.0)
    assert advantages[0] == pytest.approx(0.999**1799)
    assert advantages[0] > 0.16


# --- バッチ ---


def test_build_batch_keeps_trajectories_separate():
    model = _model()
    trajectories = _trajectories(model, _terminal(1.0), [3, 5])
    trajectories[1].rewards = _terminal(-1.0)(5)
    batch, dropped = build_batch(trajectories, gamma=0.9, lam=0.95)
    assert dropped == 0
    assert len(batch) == 8
    expected = np.concatenate(
        [gae(np.array(t.rewards), np.array(t.values), 0.9, 0.95)[0] for t in trajectories]
    )
    np.testing.assert_allclose(batch.advantages.numpy(), expected, rtol=1e-5, atol=1e-6)
    assert batch.privileged["tokens"]["aircraft"].shape == (8, SLOTS, 7)
    assert batch.actions["yaw"].shape == (8, 4)


def test_build_batch_drops_incomplete_trajectories():
    model = _model()
    complete = _trajectories(model, _terminal(1.0), [3])
    crashed = _trajectories(model, lambda n: [0.0] * n, [4], seed=1, complete=False)
    batch, dropped = build_batch(complete + crashed, gamma=0.9, lam=1.0)
    assert dropped == 1
    assert len(batch) == 3
    with pytest.raises(ValueError):
        build_batch(crashed, gamma=0.9, lam=1.0)


# --- 損失 ---


def test_policy_loss_at_ratio_one_is_negative_mean_advantage():
    old = torch.tensor([-1.0, -2.0, -0.5])
    advantages = torch.tensor([1.0, -2.0, 0.5])
    loss, metrics = policy_loss(old.clone(), old, advantages, clip=0.2)
    assert loss.item() == pytest.approx(-advantages.mean().item())
    assert metrics["approx_kl"] == pytest.approx(0.0)
    assert metrics["clip_fraction"] == 0.0


@pytest.mark.parametrize(
    ("ratio", "advantage", "has_gradient"),
    [
        # 正のアドバンテージで比が上限を超えた / 負のアドバンテージで比が下限を下回った: 勾配が0
        (1.5, 1.0, False),
        (0.5, -1.0, False),
        # 逆向き(比が戻る方向に動ける)はクリップされず、勾配が残る
        (1.5, -1.0, True),
        (0.5, 1.0, True),
    ],
)
def test_policy_loss_gradient_depends_on_clip_side(ratio, advantage, has_gradient):
    old = torch.zeros(1)
    new = torch.full((1,), math.log(ratio), requires_grad=True)
    loss, metrics = policy_loss(new, old, torch.full((1,), advantage), clip=0.2)
    loss.backward()
    assert (new.grad.item() != 0.0) == has_gradient
    assert metrics["clip_fraction"] == 1.0


def test_reference_penalty_is_zero_at_reference():
    model = _model()
    reference = {n: p.detach().clone() for n, p in model.named_parameters()}
    assert reference_penalty(model, reference).item() == 0.0
    with torch.no_grad():
        model.yaw_head[0].bias.add_(1.0)
    expected = model.yaw_head[0].bias.numel()
    assert reference_penalty(model, reference).item() == pytest.approx(expected)
    # reference にないパラメータは対象外
    del reference["yaw_head.0.bias"]
    assert reference_penalty(model, reference).item() == 0.0


# --- 更新 ---


def test_update_raises_probability_of_advantaged_actions():
    model = _model()
    rng = np.random.default_rng(0)
    signs = rng.choice([-1.0, 1.0], size=16)
    trajectories = _trajectories(model, lambda n: [0.0], [1] * 16)
    for t, s in zip(trajectories, signs, strict=True):
        t.rewards = [float(s)]
    batch, _ = build_batch(trajectories, gamma=0.999, lam=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ppo_update(
        model,
        optimizer,
        batch,
        LossConfig(value_weight=0.0),
        UpdateConfig(epochs=4, minibatch_size=8),
        generator=torch.Generator().manual_seed(0),
    )
    with torch.no_grad():
        out = model(batch.obs, batch.privileged)
        change = log_prob(out, batch.actions, batch.obs["fighter_valid"]) - batch.old_log_probs
    positive = batch.advantages > 0
    assert change[positive].mean() > 0
    assert change[~positive].mean() < 0


def test_value_warmup_does_not_change_actor_output():
    model = _model()
    batch, _ = build_batch(_trajectories(model, _terminal(1.0), [4, 4]), gamma=0.999, lam=1.0)
    with torch.no_grad():
        before = model(batch.obs, batch.privileged)
    optimizer = torch.optim.AdamW(value_parameters(model), lr=1e-2, weight_decay=0.01)
    metrics = value_warmup(model, optimizer, batch, UpdateConfig(epochs=5, minibatch_size=4))
    with torch.no_grad():
        after = model(batch.obs, batch.privileged)
    torch.testing.assert_close(after.yaw, before.yaw, rtol=0, atol=0)
    torch.testing.assert_close(after.accel, before.accel, rtol=0, atol=0)
    torch.testing.assert_close(after.target, before.target, rtol=0, atol=0)
    assert not torch.equal(after.value, before.value)
    assert metrics["value_loss"] > 0
    assert all(p.grad is None for p in model.encoder.parameters())


def test_detach_value_input_stops_gradient_to_shared_encoder():
    model = _model()
    batch, _ = build_batch(_trajectories(model, _terminal(1.0), [2]), gamma=0.999, lam=1.0)
    for detach, reaches in ((False, True), (True, False)):
        model.zero_grad(set_to_none=True)
        out = model(batch.obs, batch.privileged, detach_value_input=detach)
        out.value.sum().backward()
        grads = [p.grad for p in model.encoder.parameters()]
        assert any(g is not None and g.abs().sum() > 0 for g in grads) == reaches
