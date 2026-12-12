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


def test_worker_returns_rewards_events_and_privileged(worker):
    from acac.training.env.privileged import MAX_MISSILES, NUM_AIRCRAFT, PRIVILEGED_DIMS

    card = MatchMaker(2).make({"Blue": "benchmark_fixed", "Red": "token"})
    output = worker.reset(card, remote=["Red"], privileged=True)
    action = {"motion": np.zeros((4, 2), dtype=np.float32), "target": np.zeros(4, dtype=int)}
    total = {"reward": 0.0, "kills": 0, "losses": 0}
    observed = 0
    while True:
        assert set(output.rewards) == set(output.events) == {"Red"}
        total["reward"] += output.rewards["Red"]
        total["kills"] += output.events["Red"]["kills"]
        total["losses"] += output.events["Red"]["losses"]
        if output.done:
            break
        assert output.rewards["Red"] == 0.0
        privileged = output.privileged["Red"]
        tokens, masks = privileged["tokens"], privileged["masks"]
        for name, dim in PRIVILEGED_DIMS.items():
            assert tokens[name].shape[1] == dim
            assert tokens[name].dtype == np.float32
        assert tokens["aircraft"].shape[0] == NUM_AIRCRAFT
        assert tokens["missile"].shape[0] == MAX_MISSILES
        assert masks["aircraft"].all()
        # 特権情報の自陣営の戦闘機(自陣営・戦闘機・生存)の位置は、観測の own の位置と一致する
        aircraft = tokens["aircraft"]
        own = aircraft[(aircraft[:, 0] == 1) & (aircraft[:, 1] == 0) & (aircraft[:, 2] == 1)]
        obs = next(iter(output.obs.values()))
        alive = obs["masks"]["own"] & (obs["tokens"]["own"][:, 0] == 1)
        expected = obs["tokens"]["own"][alive][:, 1:3]
        np.testing.assert_allclose(
            np.sort(own[:, 3:5], axis=0), np.sort(expected, axis=0), atol=1e-4
        )
        observed += 1
        output = worker.step({name: action for name in output.obs})
    assert output.privileged is None
    result = output.result
    assert observed > 0
    assert total["reward"] == pytest.approx(result["scores"]["Red"] - 0.5)
    assert total["losses"] == 4 - result["alive"]["Red"]
    assert total["kills"] == 4 - result["alive"]["Blue"]


def _play_out(worker, card, **kwargs):
    output = worker.reset(card, remote=["Red"], **kwargs)
    action = {"motion": np.zeros((4, 2), dtype=np.float32), "target": np.zeros(4, dtype=int)}
    shaping = 0.0
    while True:
        events = output.events["Red"]
        shaping += events["shaping"]
        # 内訳の合計は途中の報酬に一致する
        assert sum(events["shaping_terms"].values()) == pytest.approx(events["shaping"])
        if output.done:
            return shaping
        output = worker.step({name: action for name in output.obs})


def test_worker_sums_shaping_rewards_per_team(worker):
    from ASRCAISim1.core import TeamReward

    card = MatchMaker(2).make({"Blue": "benchmark_fixed", "Red": "token"})
    shaping = _play_out(worker, card, shaping=True)
    # 試合を通した合計は、報酬ごとの累計(陣営単位は陣営のキー、機体単位は Red の Agent のキー)と一致する
    expected = 0.0
    generators = [w() for w in worker.env.manager.getRewardGenerators()]
    assert sorted(g.getFactoryModelName() for g in generators) == [
        "SeminarShaping01",
        "SeminarShaping02",
    ]
    for generator in generators:
        totals = dict(generator.totalReward)
        if isinstance(generator, TeamReward):
            expected += totals["Red"]
        else:
            expected += sum(v for k, v in totals.items() if k.startswith("Red_"))
    assert shaping != 0.0
    assert shaping == pytest.approx(expected)

    # 次の試合で計算をやめると、報酬は置かれず0になる
    assert _play_out(worker, card) == 0.0
    assert not list(worker.env.manager.getRewardGenerators())


def test_worker_omits_privileged_by_default(worker):
    card = MatchMaker(3).make({"Blue": "benchmark_fixed", "Red": "token"})
    output = worker.reset(card, remote=["Red"])
    assert output.privileged is None
    assert output.rewards == {"Red": 0.0}


class _FakeReward:
    def __init__(self, model):
        self.model = model
        self.reward = {}
        self.totalReward = {}

    def getFactoryModelName(self):
        return self.model


class _FakeManager:
    def __init__(self, generators):
        self.generators = generators

    def getRewardGenerators(self):
        return [lambda g=g: g for g in self.generators]


def test_shaping_counts_stale_agent_reward_once():
    from acac.training.env.shaping import shaping_delta, shaping_totals

    agent = "Red_token:Agent_token:Policy_token"
    generator = _FakeReward("SeminarShaping02")
    manager = _FakeManager([generator])
    previous = shaping_totals(manager, ["Red"])
    # 全機が撃墜されたステップに命中の +0.1。その後は reward がリセットされずに残るが、累計は増えない
    generator.reward = {agent: 0.1}
    generator.totalReward = {agent: 0.1}
    counted = 0.0
    for _ in range(100):
        current = shaping_totals(manager, ["Red"])
        counted += sum(shaping_delta(previous, current)["Red"].values())
        previous = current
    assert counted == pytest.approx(0.1)
