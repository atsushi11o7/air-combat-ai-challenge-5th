import numpy as np
import pytest
import torch
from test_ppo import _model, _observation, _privileged

from acac.models.network import collate
from acac.training.ppo.buffer import stack_tree
from acac.training.ppo.graphed import BUCKETS, GraphedForward

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU がない")


def _eager(model, observations, privileged):
    with torch.no_grad():
        return model(collate(observations, "cuda"), stack_tree(privileged, "cuda"))


def _assert_same(graphed, eager):
    for name in ("yaw", "accel", "target", "value"):
        torch.testing.assert_close(getattr(graphed, name), getattr(eager, name))


def test_graphed_forward_matches_eager_for_each_bucket():
    model = _model().cuda().eval()
    graphed = GraphedForward(model, "cuda")
    rng = np.random.default_rng(0)
    for n in (1, 7, 8, 9, 30, BUCKETS[-1], BUCKETS[-1] + 3):
        observations = [_observation(rng) for _ in range(n)]
        privileged = [_privileged(rng) for _ in range(n)]
        obs, out = graphed(observations, privileged)
        assert out.value.shape == (n,)
        assert obs["fighter_valid"].shape[0] == n
        _assert_same(out, _eager(model, observations, privileged))
    assert set(graphed.graphs) == {8, 16, 32, 64}


def test_graphed_forward_follows_in_place_weight_updates():
    model = _model().cuda().eval()
    graphed = GraphedForward(model, "cuda")
    rng = np.random.default_rng(1)
    observations = [_observation(rng) for _ in range(5)]
    privileged = [_privileged(rng) for _ in range(5)]
    graphed(observations, privileged)
    # optimizer.step と同じく in-place で重みを変える
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    _, out = graphed(observations, privileged)
    _assert_same(out, _eager(model, observations, privileged))


def test_graphed_outputs_are_not_overwritten_by_the_next_call():
    model = _model().cuda().eval()
    graphed = GraphedForward(model, "cuda")
    rng = np.random.default_rng(2)
    first = ([_observation(rng) for _ in range(4)], [_privileged(rng) for _ in range(4)])
    _, out = graphed(*first)
    kept = out.value.clone()
    graphed([_observation(rng) for _ in range(4)], [_privileged(rng) for _ in range(4)])
    torch.testing.assert_close(out.value, kept)


def test_graphed_forward_matches_eager_when_switching_buckets():
    model = _model().cuda().eval()
    graphed = GraphedForward(model, "cuda")
    rng = np.random.default_rng(3)
    returned = []
    for n in (5, 30, 3, 12, 25, 8, 31):  # 区分 8 → 32 → 8 → 16 → 32 → 8 → 32
        observations = [_observation(rng) for _ in range(n)]
        privileged = [_privileged(rng) for _ in range(n)]
        _, out = graphed(observations, privileged)
        _assert_same(out, _eager(model, observations, privileged))
        returned.append((out, out.value.clone()))
    # 先に返した出力は、その後の別の区分の再生で壊れない
    for out, kept in returned:
        torch.testing.assert_close(out.value, kept)


def test_capture_failure_falls_back_to_eager(monkeypatch):
    model = _model().cuda().eval()
    graphed = GraphedForward(model, "cuda")

    def fail(*_):
        raise RuntimeError("capture failed")

    monkeypatch.setattr(graphed, "_capture", fail)
    rng = np.random.default_rng(4)
    for n in (4, 20):
        observations = [_observation(rng) for _ in range(n)]
        privileged = [_privileged(rng) for _ in range(n)]
        _, out = graphed(observations, privileged)
        _assert_same(out, _eager(model, observations, privileged))
    assert not graphed.enabled
