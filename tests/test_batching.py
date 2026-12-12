import pytest
import torch

from acac.evaluation.arena import Entrant, make_entrant, run_matches, summarize
from acac.models.network import ModelConfig, PolicyNetwork
from acac.policies.neural import NeuralPolicy
from acac.training.env.batching import Request, respond


class EchoPolicy:
    """観測をそのまま行動として返し、呼ばれた回数を数える。"""

    def __init__(self, tag):
        self.tag = tag
        self.calls = 0

    def act(self, observations, keys=None):
        self.calls += 1
        return [(self.tag, obs) for obs in observations]


def _request(worker, agent, team="Blue", episode=0, step=0):
    return Request(worker, episode, step, agent, team, obs=f"{worker}/{agent}")


def test_respond_routes_actions_to_their_workers_in_any_order():
    policy = EchoPolicy("p")
    requests = [_request(2, "b"), _request(0, "a"), _request(2, "a"), _request(1, "a", step=5)]
    responses = respond(lambda r: policy, requests)
    assert policy.calls == 1
    assert responses[0] == (0, 0, {"a": ("p", "0/a")})
    assert responses[1] == (0, 5, {"a": ("p", "1/a")})
    assert responses[2] == (0, 0, {"a": ("p", "2/a"), "b": ("p", "2/b")})
    # 届いた順を逆にしても、同じ対応になる
    assert respond(lambda r: policy, list(reversed(requests))) == responses


def test_respond_batches_per_policy():
    blue, red = EchoPolicy("blue"), EchoPolicy("red")
    requests = [_request(0, "x", "Blue"), _request(1, "y", "Red"), _request(2, "z", "Blue")]
    responses = respond(lambda r: blue if r.team == "Blue" else red, requests)
    assert (blue.calls, red.calls) == (1, 1)
    assert responses[1][2] == {"y": ("red", "1/y")}
    assert responses[2][2] == {"z": ("blue", "2/z")}


def test_respond_rejects_mixed_steps_of_one_worker():
    policy = EchoPolicy("p")
    with pytest.raises(ValueError):
        respond(lambda r: policy, [_request(0, "a", step=1), _request(0, "b", step=2)])


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    config = ModelConfig(d_model=32, num_heads=2, ffn_dim=64, encoder_layers=1, decoder_layers=1)
    model = PolicyNetwork(config)
    path = tmp_path / "run" / "20260101-000000" / "best.pt"
    path.parent.mkdir(parents=True)
    from dataclasses import asdict

    torch.save({"model_config": asdict(config), "state_dict": model.state_dict()}, path)
    return path


def test_checkpoint_player_finishes_matches(checkpoint):
    player = make_entrant(f"ckpt:{checkpoint}")
    assert player.player == "token"
    assert player.label == "run-20260101-000000-best-sample"
    results = run_matches(player, "benchmark_fixed", 2, 2, seed=0, log=lambda _: None)
    assert sorted(r["side"] for r in results) == ["Blue", "Red"]
    assert summarize(results)["matches"] == 2


def test_two_checkpoint_players_share_batches(checkpoint):
    policy = NeuralPolicy.load(checkpoint, deterministic=True)
    calls = []
    original = policy.act

    def act(observations, keys=None):
        calls.append(len(observations))
        return original(observations, keys)

    policy.act = act
    entrant = Entrant("token", "a", policy)
    results = run_matches(entrant, Entrant("token", "b", policy), 1, 1, seed=0, log=lambda _: None)
    assert len(results) == 1
    # 両陣営とも同じ Policy なので、1回の推論に両陣営の観測が入る
    assert max(calls) == 2
