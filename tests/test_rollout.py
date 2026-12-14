import numpy as np
import pytest
import torch

from acac.evaluation.arena import Entrant
from acac.models.network import ModelConfig, PolicyNetwork, log_prob
from acac.policies.neural import NeuralPolicy
from acac.training.env.privileged import PRIVILEGED_DIMS
from acac.training.env.vec_env import VecEnv
from acac.training.env.worker import StepOutput
from acac.training.ppo.buffer import build_batch
from acac.training.ppo.gae import gae
from acac.training.ppo.rollout import EventRewards, Learner, MatchRecorder, collect, make_cards

SMALL = dict(d_model=32, num_heads=2, ffn_dim=64, encoder_layers=1, decoder_layers=1)


def _output(rewards=None, events=None, done=False):
    rewards = rewards or {}
    events = events or {t: {"kills": 0, "losses": 0, "shaping": 0.0} for t in rewards}
    return StepOutput(obs={}, agent_done={}, done=done, rewards=rewards, events=events)


def _record(recorder, team, n=1):
    for _ in range(n):
        recorder.record(team, {}, {}, {}, 0.0, 0.0)


# --- MatchRecorder(合成の出力の列) ---


def test_terminal_reward_of_team_that_lost_observations_goes_to_its_last_step():
    recorder = MatchRecorder(["Blue", "Red"])
    recorder.receive(_output({"Blue": 0.0, "Red": 0.0}))
    _record(recorder, "Blue")
    _record(recorder, "Red")
    recorder.receive(_output({"Blue": 0.0, "Red": 0.0}))
    _record(recorder, "Blue")
    _record(recorder, "Red")
    # Red は全機が撃墜されて観測がなくなり、Blue だけ2ステップ進む
    for _ in range(2):
        recorder.receive(_output({"Blue": 0.0}))
        _record(recorder, "Blue")
    recorder.receive(_output({"Blue": 0.3, "Red": -0.3}, done=True))
    blue, red = recorder.trajectories["Blue"], recorder.trajectories["Red"]
    assert blue.rewards == [0.0, 0.0, 0.0, 0.3]
    assert red.rewards == [0.0, -0.3]
    assert blue.complete and red.complete


def test_terminal_reward_goes_to_last_step_of_each_team():
    recorder = MatchRecorder(["Blue", "Red"])
    recorder.receive(_output({"Blue": 0.0, "Red": 0.0}))
    for _ in range(3):
        _record(recorder, "Blue")
        _record(recorder, "Red")
        recorder.receive(_output({"Blue": 0.0, "Red": 0.0}))
    _record(recorder, "Blue")
    _record(recorder, "Red")
    recorder.receive(_output({"Blue": -0.25, "Red": 0.25}, done=True))
    assert recorder.trajectories["Blue"].rewards == [0.0, 0.0, 0.0, -0.25]
    assert recorder.trajectories["Red"].rewards == [0.0, 0.0, 0.0, 0.25]


def test_shaping_reward_goes_to_previous_step():
    recorder = MatchRecorder(["Red"], shaping_weight=0.1)
    recorder.receive(_output({"Red": 0.0}))
    _record(recorder, "Red")
    terms = {"SeminarShaping01": 1.5, "SeminarShaping02": -0.5}
    events = {"Red": {"kills": 2, "losses": 1, "shaping": 1.0, "shaping_terms": terms}}
    recorder.receive(_output({"Red": 0.0}, events))
    _record(recorder, "Red")
    recorder.receive(_output({"Red": 0.0}))
    _record(recorder, "Red")
    events = {"Red": {"kills": 0, "losses": 1, "shaping": -1.0}}
    recorder.receive(_output({"Red": 0.4}, events, done=True))
    trajectory = recorder.trajectories["Red"]
    assert trajectory.rewards == pytest.approx([0.1, 0.0, 0.3])
    assert (trajectory.kills, trajectory.losses) == (2, 2)
    assert trajectory.shaping == pytest.approx(0.0)
    assert trajectory.shaping_terms == terms
    # 報酬を付けたステップで GAE を計算した値になる
    advantages, _ = gae(np.array(trajectory.rewards), np.zeros(3), gamma=0.9, lam=1.0)
    np.testing.assert_allclose(advantages, [0.1 + 0.81 * 0.3, 0.9 * 0.3, 0.3])


def _final(rewards, end_reason, winner):
    output = _output(rewards, done=True)
    output.result = {"end_reason": end_reason, "winner": winner}
    return output


@pytest.mark.parametrize(
    ("end_reason", "winner", "expected"),
    [
        # 失格した側(Red)にだけ追加の罰が付く
        ("PENALTY", "Blue", {"Blue": 0.2, "Red": -0.2 - 0.5}),
        # 双方失格の引き分けは両方に付く
        ("PENALTY", "Draw", {"Blue": 0.0 - 0.5, "Red": 0.0 - 0.5}),
        # 撃破による負けと時間切れには付かない
        ("ELIMINATION", "Blue", {"Blue": 0.2, "Red": -0.2}),
        ("TIMEUP", "Draw", {"Blue": 0.0, "Red": 0.0}),
    ],
)
def test_penalty_loss_reward_goes_only_to_disqualified_team(end_reason, winner, expected):
    recorder = MatchRecorder(["Blue", "Red"], penalty_loss_reward=-0.5)
    _record(recorder, "Blue", 2)
    _record(recorder, "Red", 2)
    base = {"Blue": 0.2, "Red": -0.2} if winner == "Blue" else {"Blue": 0.0, "Red": 0.0}
    recorder.receive(_final(base, end_reason, winner))
    for team, value in expected.items():
        assert recorder.trajectories[team].rewards == pytest.approx([0.0, value])
        assert recorder.trajectories[team].penalty_loss == pytest.approx(value - base[team])


def test_penalty_loss_reward_defaults_to_zero():
    recorder = MatchRecorder(["Red"])
    _record(recorder, "Red")
    recorder.receive(_final({"Red": -0.2}, "PENALTY", "Blue"))
    assert recorder.trajectories["Red"].rewards == pytest.approx([-0.2])


def test_event_rewards_are_added_to_the_step_before_the_events():
    recorder = MatchRecorder(
        ["Red"], event_rewards=EventRewards(kill=0.05, loss=-0.05, guard_kill=0.05)
    )
    _record(recorder, "Red", 2)
    events = {"Red": {"kills": 2, "losses": 1, "guard_kills": 1, "shaping": 0.0}}
    recorder.receive(_output({"Red": 0.0}, events))
    _record(recorder, "Red")
    recorder.receive(_final({"Red": 0.1}, "ELIMINATION", "Red"))
    trajectory = recorder.trajectories["Red"]
    # 撃墜 2 × 0.05 + 護衛 1 × 0.05 − 被撃墜 1 × 0.05
    assert trajectory.rewards == pytest.approx([0.0, 0.1, 0.1])
    assert trajectory.guard_kills == 1
    assert trajectory.event_reward == pytest.approx(0.1)


def test_event_rewards_default_to_zero():
    recorder = MatchRecorder(["Red"])
    _record(recorder, "Red")
    recorder.receive(_output({"Red": 0.0}, {"Red": {"kills": 2, "losses": 1, "shaping": 0.0}}))
    assert recorder.trajectories["Red"].rewards == pytest.approx([0.0])


def test_reward_before_first_action_is_rejected():
    recorder = MatchRecorder(["Red"])
    with pytest.raises(ValueError):
        recorder.receive(_output({"Red": 0.5}))


def test_unfinished_match_stays_incomplete():
    recorder = MatchRecorder(["Red"])
    recorder.receive(_output({"Red": 0.0}))
    _record(recorder, "Red", 3)
    assert not recorder.trajectories["Red"].complete


def test_make_cards_alternates_sides_and_marks_learner_teams():
    cards = make_cards(["self", Entrant("benchmark_fixed", "benchmark_fixed")], seed=0)
    assert cards[0]["learner_teams"] == ["Blue", "Red"]
    assert cards[1]["learner_teams"] == [cards[1]["side"]]
    assert cards[0]["side"] != cards[1]["side"]
    assert cards[1]["players"][cards[1]["side"]] == "token"


# --- collect(シミュレータあり) ---


@pytest.mark.parametrize(
    "device, cuda_graphs",
    [
        ("cpu", False),
        pytest.param(
            "cuda",
            True,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU がない"),
        ),
    ],
)
def test_collect_records_complete_matches_consistent_with_training_path(device, cuda_graphs):
    torch.manual_seed(0)
    model = PolicyNetwork(ModelConfig(**SMALL, privileged_dims=PRIVILEGED_DIMS)).to(device)
    frozen = NeuralPolicy(PolicyNetwork(ModelConfig(**SMALL)), "cpu")
    opponents = [
        "self",
        Entrant("benchmark_fixed", "benchmark_fixed"),
        Entrant("token", "frozen", frozen),
    ]
    with VecEnv(3) as env:
        learner = Learner(model, device, cuda_graphs=cuda_graphs)
        collected = collect(env, learner, opponents, seed=0, log=lambda _: None)
    assert collected.failures == 0
    assert len(collected.results) == 3
    # 自己対戦は両陣営、それ以外は学習中のモデルの陣営だけ
    assert len(collected.trajectories) == 4
    assert all(t.complete and len(t) > 0 for t in collected.trajectories)

    total_reward = sum(sum(t.rewards) for t in collected.trajectories)
    expected = sum(
        r["scores"][team] - 0.5 for r in collected.results for team in r["learner_teams"]
    )
    assert total_reward == pytest.approx(expected)
    for t in collected.trajectories:
        assert all(r == 0.0 for r in t.rewards[:-1])

    # 学習時の経路で計算し直した log prob と価値が、集めたときの値と一致する
    batch, dropped = build_batch(collected.trajectories, gamma=0.999, lam=1.0, device=device)
    assert dropped == 0
    model.eval()
    with torch.no_grad():
        out = model(batch.obs, batch.privileged)
        logp = log_prob(out, batch.actions, batch.obs["fighter_valid"])
    torch.testing.assert_close(logp, batch.old_log_probs, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out.value, batch.old_values, rtol=1e-4, atol=1e-4)
