import math

import numpy as np
import pytest
import torch

from acac.agents import obs_spec as spec
from acac.agents.tokens import Bearing, Escort, Fighter, Snapshot, Track, build_observation
from acac.models.network import (
    ILLEGAL_LOGIT,
    ModelConfig,
    PolicyNetwork,
    collate,
    entropy,
    log_prob,
    sample,
    yaw_index,
    yaw_values,
)

PRIVILEGED_DIMS = {"aircraft": 7, "missile": 5}


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return PolicyNetwork(ModelConfig(privileged_dims=PRIVILEGED_DIMS)).eval()


def _fighter(x, launchable=True):
    return Fighter(
        alive=True, x=x, y=0.0, heading=0.0, speed=270.0, missiles=6, launchable=launchable
    )


def _observation(fighters=None, tracks=3, irst=6):
    fighters = fighters or tuple(_fighter(-100_000.0 + i * 1000.0) for i in range(4))
    return build_observation(
        Snapshot(
            time=300.0,
            fighters=fighters,
            escort=Escort(alive=True, x=-120_000.0, y=0.0, heading=math.pi / 2, speed=250.0),
            tracks=tuple(
                Track(
                    x=20_000.0 * (i + 1),
                    y=5_000.0 * i,
                    heading=math.pi,
                    speed=280.0,
                    rnorm=(0.5 + i, 1.0, 1.5, 2.0),
                )
                for i in range(tracks)
            ),  # fmt: skip
            missiles=(),
            mws=(),
            irst=tuple(Bearing(i % 4, -100_000.0, 0.0, 0.1 * i, 0.0, 0.001) for i in range(irst)),
            penalty_total=0.0,
        )
    )


def _privileged(batch):
    return {
        "tokens": {name: torch.randn(batch, 10, dim) for name, dim in PRIVILEGED_DIMS.items()},
        "masks": {name: torch.ones(batch, 10, dtype=torch.bool) for name in PRIVILEGED_DIMS},
    }


def _permute(obs, name, order):
    permuted = {k: dict(v) if isinstance(v, dict) else v.copy() for k, v in obs.items()}
    permuted["tokens"][name] = obs["tokens"][name][order]
    permuted["masks"][name] = obs["masks"][name][order]
    return permuted


def test_output_shapes(model):
    batch = collate([_observation(), _observation(tracks=0)])
    out = model(batch, _privileged(2))
    assert out.yaw.shape == (2, spec.NUM_FIGHTERS, model.config.yaw_bins)
    assert out.accel.shape == (2, spec.NUM_FIGHTERS, 2)
    assert out.target.shape == (2, spec.NUM_FIGHTERS, spec.NUM_TARGETS)
    assert out.value.shape == (2,)
    assert (out.accel >= 1.0).all()
    assert model(batch).value is None


def test_illegal_targets_are_masked(model):
    fighters = (_fighter(0.0), _fighter(0.0, launchable=False), _fighter(0.0), _fighter(0.0))
    obs = collate([_observation(fighters=fighters, tracks=2)])
    target = model(obs).target[0]
    legal = obs["legal_target"][0]
    assert (target[~legal] == ILLEGAL_LOGIT).all()
    assert (target[legal] > ILLEGAL_LOGIT).all()
    actions = sample(model(obs))
    assert legal[torch.arange(4), actions["target"][0]].all()


def test_range_mask_is_applied_only_when_configured():
    torch.manual_seed(0)
    plain = PolicyNetwork(ModelConfig()).eval()
    masked = PolicyNetwork(ModelConfig(range_mask=True)).eval()
    masked.load_state_dict(plain.state_dict())
    obs = _observation(tracks=3)
    obs["target_in_range"][:, 2] = False
    obs["target_in_range"][1, 1] = False
    batch = collate([obs])
    legal = batch["legal_target"][0]
    assert legal[:, 1:4].all()
    # 設定のないモデルは射程を見ない
    assert (plain(batch).target[0][legal] > ILLEGAL_LOGIT).all()
    target = masked(batch).target[0]
    allowed = legal & batch["target_in_range"][0]
    assert (target[~allowed] == ILLEGAL_LOGIT).all()
    assert (target[allowed] > ILLEGAL_LOGIT).all()
    torch.testing.assert_close(target[allowed], plain(batch).target[0][allowed])
    actions = sample(masked(batch))
    assert allowed[torch.arange(4), actions["target"][0]].all()


def test_far_targets_are_folded_into_no_fire():
    torch.manual_seed(0)
    plain = PolicyNetwork(ModelConfig()).eval()
    folded = PolicyNetwork(ModelConfig(fire_rnorm_max=0.5)).eval()
    folded.load_state_dict(plain.state_dict())
    obs = _observation(tracks=3)
    rnorm = [spec.TOKEN_SPECS["track"].index(f"rnorm_{i}") for i in range(spec.NUM_FIGHTERS)]
    obs["tokens"]["track"][:3, rnorm] = 0.2
    obs["tokens"]["track"][1, rnorm[0]] = 0.5  # 自機0から見て航跡1(射撃目標2)は遠い
    obs["tokens"]["track"][2, rnorm[2]] = 2.0  # 自機2から見て航跡2(射撃目標3)は遠い
    batch = collate([obs])
    far = torch.zeros(4, spec.NUM_TARGETS, dtype=torch.bool)
    far[0, 2] = far[2, 3] = True
    p = plain(batch).target[0].softmax(-1)
    q = folded(batch).target[0].softmax(-1)
    assert (q[far] == 0).all()
    near = batch["legal_target"][0] & ~far
    near[:, 0] = False
    torch.testing.assert_close(q[near], p[near])
    torch.testing.assert_close(q[:, 0], p[:, 0] + (p * far).sum(-1))
    actions = sample(folded(batch))
    assert not far[torch.arange(4), actions["target"][0]].any()


def test_fire_rnorm_max_keeps_logits_when_no_target_is_far():
    torch.manual_seed(0)
    plain = PolicyNetwork(ModelConfig()).eval()
    folded = PolicyNetwork(ModelConfig(fire_rnorm_max=3.5)).eval()
    folded.load_state_dict(plain.state_dict())
    batch = collate([_observation(tracks=3)])
    torch.testing.assert_close(folded(batch).target, plain(batch).target)


def test_collate_treats_missing_target_in_range_as_in_range():
    obs = _observation()
    del obs["target_in_range"]
    batch = collate([obs])
    assert batch["target_in_range"].all()
    assert batch["target_in_range"].shape == batch["legal_target"].shape


def test_bearing_slot_order_does_not_change_output(model):
    obs = _observation()
    order = np.random.default_rng(0).permutation(spec.MAX_IRST)
    first = model(collate([obs]))
    second = model(collate([_permute(obs, "irst", order)]))
    torch.testing.assert_close(first.yaw, second.yaw, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(first.accel, second.accel, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(first.target, second.target, atol=1e-4, rtol=1e-5)


def test_track_slot_order_permutes_target_logits(model):
    obs = _observation(tracks=5)
    order = np.array([2, 0, 4, 1, 3])
    swapped = _permute(obs, "track", order)
    first = model(collate([obs])).target[0]
    second = model(collate([swapped])).target[0]
    # ポインタなので、航跡の枠を並べ替えると logit も同じように並べ替わる
    torch.testing.assert_close(second[:, 1:], first[:, 1:][:, order], atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(second[:, 0], first[:, 0], atol=1e-4, rtol=1e-5)


def test_dead_fighters_are_excluded_from_log_prob_and_entropy(model):
    fighters = (Fighter(alive=False), *(_fighter(0.0) for _ in range(3)))
    obs = collate([_observation(fighters=fighters)])
    out = model(obs)
    actions = sample(out)
    other = {k: v.clone() for k, v in actions.items()}
    other["motion"][0, 0] = -actions["motion"][0, 0]
    other["yaw"][0, 0] = model.config.yaw_bins - 1 - actions["yaw"][0, 0]
    valid = obs["fighter_valid"]
    # 撃墜された機体の行動を変えても log prob は変わらない
    torch.testing.assert_close(log_prob(out, actions, valid), log_prob(out, other, valid))
    # 連続分布の entropy は負にもなるので、大小ではなく除いた機体の分だけ差があることを確かめる
    all_valid = torch.ones_like(valid)
    torch.testing.assert_close(entropy(out, valid), entropy(out, all_valid) - entropy(out, ~valid))


def test_all_fighters_dead_gives_finite_output(model):
    obs = collate([_observation(fighters=tuple(Fighter(alive=False) for _ in range(4)))])
    out = model(obs, _privileged(1))
    assert torch.isfinite(out.yaw).all()
    assert torch.isfinite(out.accel).all()
    assert torch.isfinite(out.value).all()


def test_privileged_input_does_not_change_actor_output(model):
    # 提出時は特権情報がないので、Actor の出力は特権情報に依存してはいけない
    obs = collate([_observation(), _observation(tracks=5)])
    without = model(obs)
    with_privileged = model(obs, _privileged(2))
    torch.testing.assert_close(without.yaw, with_privileged.yaw, atol=0.0, rtol=0.0)
    torch.testing.assert_close(without.accel, with_privileged.accel, atol=0.0, rtol=0.0)
    torch.testing.assert_close(without.target, with_privileged.target, atol=0.0, rtol=0.0)


def test_mixed_precision_outputs_float32(model):
    obs = collate([_observation(fighters=(_fighter(0.0, launchable=False), *[_fighter(0.0)] * 3))])
    with torch.autocast("cpu", dtype=torch.float16):
        out = model(obs, _privileged(1))
    for tensor in (out.yaw, out.accel, out.target, out.value):
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
    assert (out.target[~obs["legal_target"]] == ILLEGAL_LOGIT).all()


def test_gradients_reach_all_parameters():
    torch.manual_seed(0)
    model = PolicyNetwork(ModelConfig(privileged_dims=PRIVILEGED_DIMS))
    obs = collate([_observation(), _observation(tracks=5)])
    out = model(obs, _privileged(2))
    actions = sample(out)
    loss = -log_prob(out, actions, obs["fighter_valid"]).mean() + out.value.pow(2).mean()
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing


def test_actor_size_is_about_one_million():
    model = PolicyNetwork(ModelConfig())
    count = sum(p.numel() for p in model.parameters())
    assert 0.8e6 < count < 1.5e6


def test_yaw_bins_map_to_commands():
    values = yaw_values(21)
    assert values[0] == -1.0 and values[10] == 0.0 and values[20] == 1.0
    labels = torch.tensor([-1.0, -0.96, 0.0, 0.04, 0.06, 1.0, 1.3])
    assert yaw_index(labels, 21).tolist() == [0, 0, 10, 10, 11, 20, 20]


def test_sample_returns_command_of_chosen_yaw_bin(model):
    out = model(collate([_observation(), _observation(tracks=3)]))
    for deterministic in (False, True):
        actions = sample(out, deterministic)
        expected = yaw_values(model.config.yaw_bins)[actions["yaw"]]
        torch.testing.assert_close(actions["motion"][..., 0], expected)
        assert (actions["motion"].abs() <= 1.0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU がない")
def test_packed_transfer_matches_cpu():
    from acac.models.network import to_device

    tree = {
        "a": {"x": np.arange(12, dtype=np.float32).reshape(3, 4), "m": np.array([True, False])},
        "b": np.arange(6, dtype=np.float32).reshape(2, 3) + 0.5,
        "c": np.array([[1, 2], [3, 4]], dtype=np.int64),
    }
    on_gpu = to_device(tree, "cuda")
    on_cpu = to_device(tree, "cpu")
    for path in (("a", "x"), ("a", "m"), ("b",), ("c",)):
        gpu, cpu = on_gpu, on_cpu
        for key in path:
            gpu, cpu = gpu[key], cpu[key]
        assert gpu.device.type == "cuda"
        assert gpu.dtype == cpu.dtype
        assert torch.equal(gpu.cpu(), cpu)


def test_standalone_policy_overrides_fire_rnorm_max(tmp_path):
    from acac.policies.standalone import NeuralStandalonePolicy

    model = PolicyNetwork(ModelConfig())
    path = tmp_path / "model.pt"
    torch.save({"model_config": vars(model.config), "state_dict": model.state_dict()}, path)
    assert NeuralStandalonePolicy.load(path).policy.model.config.fire_rnorm_max is None
    loaded = NeuralStandalonePolicy.load(path, fire_rnorm_max=0.5)
    assert loaded.policy.model.config.fire_rnorm_max == 0.5
    with pytest.raises(ValueError):
        NeuralStandalonePolicy.load(path, unknown=1)
