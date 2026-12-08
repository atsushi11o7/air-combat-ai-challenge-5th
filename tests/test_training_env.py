import numpy as np
import pytest

from acac.training.env.matchmaking import MatchMaker
from acac.training.env.score import episode_scores, winner_score

HITS = {"Blue": 2, "Red": 1}
LAUNCHED = {"Blue": 4, "Red": 10}


def test_winner_score_before_900s():
    assert winner_score(2, 4, 600.0) == pytest.approx(0.6 + 0.3 * 0.5 + 0.1)


def test_winner_score_decays_after_900s():
    assert winner_score(0, 0, 1350.0) == pytest.approx(0.6 + 0.1 * 0.5)


@pytest.mark.parametrize("end_reason", ["ELIMINATION", "PENALTY"])
def test_episode_scores_with_winner(end_reason):
    scores = episode_scores("Blue", end_reason, HITS, LAUNCHED, 600.0)
    assert scores["Blue"] == pytest.approx(0.85)
    assert scores["Red"] == pytest.approx(0.15)


@pytest.mark.parametrize(("winner", "end_reason"), [("Draw", "ELIMINATION"), ("Red", "TIMEUP")])
def test_episode_scores_draw(winner, end_reason):
    assert episode_scores(winner, end_reason, HITS, LAUNCHED, 1800.0) == {"Blue": 0.5, "Red": 0.5}


def test_match_maker_is_reproducible_and_keeps_global_random_state():
    import numpy as np

    np.random.seed(123)
    expected = np.random.rand()
    np.random.seed(123)
    first = MatchMaker(seed=7).make({"Red": "benchmark_random", "Blue": "benchmark_fixed"})
    assert np.random.rand() == expected
    second = MatchMaker(seed=7).make({"Red": "benchmark_random", "Blue": "benchmark_fixed"})
    assert first == second
    assert first["players"] == {"Red": "benchmark_random", "Blue": "benchmark_fixed"}
    assert len(first["teams"]["Red"]["InitialState"]) == 5
    assert first["teams"]["Blue"]["Agent"]["elements"][0]["name"] == "Blue_bmfixed_1"


def test_worker_returns_only_remote_observations(worker):
    card = MatchMaker(seed=0).make({"Red": "benchmark_random", "Blue": "benchmark_fixed"})
    output = worker.reset(card, remote=["Blue"])
    # BenchMark は S方式なので、1機に1つの Agent
    assert sorted(output.obs) == [
        f"Blue_bmfixed_{i}:Agent_bmfixed:Policy_bmfixed" for i in range(1, 5)
    ]
    assert set(output.spaces) == set(output.obs)
    for _ in range(3):
        # BenchMark は行動を参照しない(配布物の DummyPolicy と同じく None を渡す)
        output = worker.step({k: None for k in output.obs})
        assert not output.done
    assert worker.steps == 3
    with pytest.raises(KeyError):
        worker.step({})


def _agent_random(worker):
    # Agent の乱数は、試合の開始時にシミュレータ内部の乱数から作られる
    agent = next(a() for a in worker.env.manager.getAgents() if "bmrandom" in a().getFullName())
    return agent.randomGen()


def test_internal_random_follows_card_seed(worker):
    first = MatchMaker(0).make({"Blue": "benchmark_random", "Red": "token"})
    # 初期配置などは同じにして、seed だけを変える
    second = dict(first, seed=first["seed"] + 1)
    values = []
    for card in (first, second, first):
        worker.reset(card, remote=["Red"])
        values.append(_agent_random(worker))
    # seed が違えば違う乱数になり、同じ seed なら同じ乱数になる
    assert values[0] != values[1]
    assert values[0] == values[2]


def _step_once(worker, output):
    action = {"motion": np.zeros((4, 2), dtype=np.float32), "target": np.zeros(4, dtype=int)}
    return worker.step({name: action for name in output.obs})


def test_recording_can_be_switched_on_same_worker(worker):
    card = MatchMaker(1).make({"Blue": "benchmark_fixed", "Red": "token"})
    recorded = []
    for record in (True, False, True):
        output = worker.reset(card, remote=["Red"], record=record)
        _step_once(worker, output)
        assert (worker.recorder() is not None) == record
        # 記録しない試合でも Logger は残り、何も記録しない
        logger = worker.env.manager.getLogger("BCRecorder")()
        recorded.append(sum(len(v) for v in logger.samples.values()))
    assert recorded[0] > 0
    assert recorded[1] == 0
    assert recorded[2] > 0
