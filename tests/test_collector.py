import threading

import numpy as np
import pytest
import torch
from test_ppo import _model, _observation, _privileged

from acac.models.network import collate
from acac.training.ppo import collector as collector_module
from acac.training.ppo.buffer import stack_tree
from acac.training.ppo.collector import BackgroundCollector
from acac.training.ppo.rollout import Collected


def _inputs(seed, n):
    rng = np.random.default_rng(seed)
    return [_observation(rng) for _ in range(n)], [_privileged(rng) for _ in range(n)]


def _values(model, observations, privileged, device):
    with torch.no_grad():
        out = model(collate(observations, device), stack_tree(privileged, device))
    return out.value.cpu().numpy()


def test_actor_keeps_its_weights_until_sync():
    model = _model()
    collector = BackgroundCollector(model, "cpu")
    observations, privileged = _inputs(0, 3)
    before = _values(collector.actor, observations, privileged, "cpu")
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    np.testing.assert_allclose(_values(collector.actor, observations, privileged, "cpu"), before)
    collector.sync(model)
    np.testing.assert_allclose(
        _values(collector.actor, observations, privileged, "cpu"),
        _values(model, observations, privileged, "cpu"),
    )
    assert not any(p.requires_grad for p in collector.actor.parameters())
    assert all(p.requires_grad for p in model.parameters())


def test_result_returns_collection_and_raises_its_errors(monkeypatch):
    collector = BackgroundCollector(_model(), "cpu")
    calls = []

    def fake_collect(**kwargs):
        calls.append(kwargs)
        if kwargs["seed"] == 2:
            raise ValueError("落ちた")
        return Collected(failures=kwargs["seed"])

    monkeypatch.setattr(collector_module, "collect", fake_collect)
    collector.start(seed=1)
    assert collector.running
    with pytest.raises(RuntimeError):
        collector.start(seed=1)
    assert collector.result().failures == 1
    assert not collector.running
    assert calls[0]["learner"] is collector.learner
    collector.start(seed=2)
    with pytest.raises(ValueError):
        collector.result()
    with pytest.raises(RuntimeError):
        collector.result()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU がない")
def test_graphed_inference_in_thread_survives_training_and_syncs_in_main_thread():
    model = _model().cuda()
    collector = BackgroundCollector(model, "cuda", cuda_graphs=True)
    sizes = [5, 12, 30, 60, 3, 20]
    inputs = [_inputs(10 + i, n) for i, n in enumerate(sizes)]
    stop = threading.Event()
    errors = []

    def act_loop():
        stream = torch.cuda.Stream()
        try:
            with torch.cuda.stream(stream):
                while not stop.is_set():
                    # 区分ごとの記録も、メインスレッドが学習している最中に起きる
                    for observations, privileged in inputs:
                        collector.learner.act(observations, privileged)
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    thread = threading.Thread(target=act_loop)
    thread.start()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    observations, privileged = _inputs(99, 256)
    obs, priv = collate(observations, "cuda"), stack_tree(privileged, "cuda")
    try:
        for _ in range(20):
            loss = model(obs, priv).value.pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            collector.sync(model)
    finally:
        stop.set()
        thread.join()
    assert not errors
    graphed = collector.learner.graphed
    assert graphed.enabled and set(graphed.graphs) == {8, 16, 32, 64}
    model.eval()
    for observations, privileged in inputs:
        values = [r["value"] for r in collector.learner.act(observations, privileged)]
        np.testing.assert_allclose(
            values, _values(model, observations, privileged, "cuda"), rtol=1e-4, atol=1e-5
        )
