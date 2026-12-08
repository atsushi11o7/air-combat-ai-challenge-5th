import json
import math

import numpy as np
import pytest
import torch

from acac.agents import obs_spec as spec
from acac.agents.tokens import Escort, Fighter, Snapshot, Track, build_observation
from acac.models.network import ModelConfig, PolicyNetwork, PolicyOutput
from acac.training.bc import train
from acac.training.bc.data import TensorDataset, make_split
from acac.training.bc.dataset import Sample, build_match, save_match
from acac.training.bc.losses import LossConfig, bc_loss

CARD = {"seed": 0, "players": {"Blue": "benchmark_fixed", "Red": "benchmark_random"}}


def _sample(rng, time):
    fighters = tuple(
        Fighter(alive=True, x=rng.uniform(-1e5, 0), y=rng.uniform(-5e4, 5e4), heading=0.0,
                speed=270.0, missiles=6, launchable=True)
        for _ in range(spec.NUM_FIGHTERS)
    )  # fmt: skip
    tracks = tuple(
        Track(x=rng.uniform(0, 1e5), y=0.0, heading=math.pi, speed=270.0, rnorm=(0.5,) * 4)
        for _ in range(int(rng.integers(0, 3)))
    )
    obs = build_observation(
        Snapshot(
            time=time,
            fighters=fighters,
            escort=Escort(alive=True, x=-1.2e5, y=0.0, heading=0.0, speed=250.0),
            tracks=tracks,
            missiles=(),
            mws=(),
            irst=(),
            penalty_total=0.0,
        )
    )
    legal = obs["legal_target"]
    target = np.array([rng.choice(np.flatnonzero(row)) for row in legal])
    motion = np.stack([rng.choice([-1.0, 0.0, 0.5, 1.0], 4), np.ones(4)], axis=1)
    return Sample(
        obs=obs,
        time=time,
        label_time=time + 1.0,
        motion=motion.astype(np.float32),
        motion_valid=np.ones(4, dtype=bool),
        target=target,
        target_valid=np.ones(4, dtype=bool),
    )


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(10):
        samples = {team: [_sample(rng, float(t)) for t in range(6)] for team in ("Blue", "Red")}
        save_match(tmp_path / f"m{i:06d}.npz", build_match(f"m{i:06d}", CARD, None, samples))
    return tmp_path


def test_split_is_fixed_and_saved(data_dir):
    split = make_split(data_dir, 0.2, seed=1)
    assert len(split["val"]) == 2
    assert not set(split["train"]) & set(split["val"])
    assert sorted(split["train"] + split["val"]) == [f"m{i:06d}" for i in range(10)]
    # 保存した分け方を使い続け、後から足した試合はどちらにも入らない
    (data_dir / "m000099.npz").write_bytes((data_dir / "m000000.npz").read_bytes())
    assert make_split(data_dir, 0.2, seed=1) == split
    assert json.loads((data_dir / "split.json").read_text())["val"] == split["val"]
    with pytest.raises(ValueError):
        make_split(data_dir, 0.3, seed=1)


def test_batches_cover_every_sample_once(data_dir):
    data = TensorDataset.load(data_dir, [f"m{i:06d}" for i in range(3)], "cpu")
    times = torch.cat([labels["time"] for _, labels in data.batches(7, shuffle=True)])
    assert len(times) == data.size == 3 * 2 * 6
    assert sorted(times.tolist()) == sorted(data.tensors["time"].tolist())


def _output(alpha_beta_accel, logits=None, batch=2, yaw=None):
    accel = torch.empty(batch, 4, 2)
    accel[..., 0], accel[..., 1] = alpha_beta_accel
    target = logits if logits is not None else torch.zeros(batch, 4, spec.NUM_TARGETS)
    yaw = yaw if yaw is not None else torch.zeros(batch, 4, 21)
    return PolicyOutput(yaw=yaw, accel=accel, target=target)


def _labels(batch=2):
    return {
        "motion": torch.zeros(batch, 4, 2),
        "motion_valid": torch.ones(batch, 4, dtype=torch.bool),
        "target": torch.zeros(batch, 4, dtype=torch.long),
        "target_valid": torch.ones(batch, 4, dtype=torch.bool),
    }


def test_accel_kl_is_zero_at_target():
    config = LossConfig(accel_target=(3.0, 1.2))
    _, at_target = bc_loss(_output((3.0, 1.2)), _labels(), config)
    _, narrow = bc_loss(_output((30.0, 12.0)), _labels(), config)
    assert at_target["accel_kl"] == pytest.approx(0.0, abs=1e-6)
    assert narrow["accel_kl"] > 0.5


def test_invalid_labels_are_ignored():
    labels = _labels()
    _, base = bc_loss(_output((3.0, 1.2)), labels, LossConfig())
    changed = {k: v.clone() for k, v in labels.items()}
    changed["motion_valid"][0, 0] = False
    changed["target_valid"][0, 0] = False
    changed["motion"][0, 0, 0] = 0.9
    changed["target"][0, 0] = 3
    _, after = bc_loss(_output((3.0, 1.2)), changed, LossConfig())
    assert after["yaw_nll"] == pytest.approx(base["yaw_nll"])
    assert after["target_ce"] == pytest.approx(base["target_ce"])


def test_yaw_loss_uses_nearest_bin():
    labels = _labels()
    labels["motion"][..., 0] = 0.96  # 最も近い選択肢は +1(番号 20)
    yaw = torch.zeros(2, 4, 21)
    yaw[..., 20] = 10.0
    _, right = bc_loss(_output((3.0, 1.2), yaw=yaw), labels, LossConfig())
    yaw = torch.zeros(2, 4, 21)
    yaw[..., 19] = 10.0
    _, wrong = bc_loss(_output((3.0, 1.2), yaw=yaw), labels, LossConfig())
    assert right["yaw_nll"] < 1e-3 < wrong["yaw_nll"]


def test_fire_weight_emphasizes_fired_samples():
    labels = _labels()
    labels["target"][0, 0] = 1
    logits = torch.zeros(2, 4, spec.NUM_TARGETS)
    logits[..., 0] = 3.0  # 「撃たない」に寄った出力
    _, plain = bc_loss(_output((3.0, 1.2), logits), labels, LossConfig(fire_weight=1.0))
    _, weighted = bc_loss(_output((3.0, 1.2), logits), labels, LossConfig(fire_weight=10.0))
    assert weighted["target_ce"] > plain["target_ce"]


def test_run_trains_and_saves_checkpoints(data_dir, tmp_path):
    config = {
        "name": "test",
        "data": "unused",
        "val_fraction": 0.2,
        "split_seed": 0,
        "seed": 0,
        "device": "cpu",
        "epochs": 2,
        "batch_size": 16,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "warmup_steps": 2,
        "grad_clip": 1.0,
        "model": {"d_model": 32, "num_heads": 2, "ffn_dim": 64, "encoder_layers": 1,
                  "decoder_layers": 1},
        "loss": {"accel_target": [3.0, 1.2], "accel_weight": 1.0, "target_weight": 1.0,
                 "fire_weight": 1.0},
    }  # fmt: skip
    out = tmp_path / "out"
    result = train.run(config, out, data_dir=data_dir, log=lambda _: None)
    assert result["epoch"] == 2
    assert all(math.isfinite(v) for v in result.values())
    lines = (out / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2
    checkpoint = torch.load(out / "best.pt", weights_only=False)
    model = PolicyNetwork(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    assert checkpoint["split"]["val"] == make_split(data_dir, 0.2, 0)["val"]
