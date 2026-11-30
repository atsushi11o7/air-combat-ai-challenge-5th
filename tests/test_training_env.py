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
    first = MatchMaker(seed=7).make({"Red": "rule_based", "Blue": "benchmark_fixed"})
    assert np.random.rand() == expected
    second = MatchMaker(seed=7).make({"Red": "rule_based", "Blue": "benchmark_fixed"})
    assert first == second
    assert first["players"] == {"Red": "rule_based", "Blue": "benchmark_fixed"}
    assert len(first["teams"]["Red"]["InitialState"]) == 5
    assert first["teams"]["Blue"]["Agent"]["elements"][0]["name"] == "Blue_bmfixed_1"


def test_worker_returns_only_remote_observations():
    from acac.policies.rule_based import RuleBasedPolicy
    from acac.training.env.worker import Worker

    worker = Worker()
    card = MatchMaker(seed=0).make({"Red": "rule_based", "Blue": "benchmark_fixed"})
    output = worker.reset(card, remote=["Red"])
    assert list(output.obs) == ["Red_rulebased:Agent_rulebased:Policy_rulebased"]
    assert set(output.spaces) == set(output.obs)
    spaces = output.spaces
    policy = RuleBasedPolicy()
    policy.reset()
    for _ in range(3):
        actions = {
            k: policy.step(o, 0.0, False, None, k, *spaces[k]) for k, o in output.obs.items()
        }
        output = worker.step(actions)
        assert not output.done
    assert worker.steps == 3
    with pytest.raises(KeyError):
        worker.step({})
