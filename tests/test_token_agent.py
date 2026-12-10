import numpy as np
import pytest

from acac.agents import obs_spec as spec
from acac.training.env.matchmaking import MatchMaker


def _start(worker, seed, side="Blue"):
    other = "Red" if side == "Blue" else "Blue"
    card = MatchMaker(seed).make({side: "token", other: "benchmark_fixed"})
    return worker.reset(card, remote=[side])


def _zero_action():
    return {
        "motion": np.zeros((spec.NUM_FIGHTERS, 2), dtype=np.float32),
        "target": np.zeros(spec.NUM_FIGHTERS, dtype=int),
    }


def _penalty_total(obs):
    index = spec.TOKEN_SPECS["global"].index("penalty_total")
    return obs["tokens"]["global"][0, index] * spec.PENALTY_LIMIT


@pytest.mark.parametrize("side", ["Blue", "Red"])
def test_observation_matches_space_with_random_actions(worker, side):
    rng = np.random.default_rng(0)
    space = spec.observation_space()
    output = _start(worker, seed=0, side=side)
    # M方式なので、4機で1つの Agent
    assert len(output.obs) == 1
    # どちらの陣営でも、陣営座標系では自陣が x の負側で、開始時は敵陣(+x)を向いている
    own = spec.TOKEN_SPECS["own"]
    (first,) = output.obs.values()
    assert (first["tokens"]["own"][:, own.index("x")] < -0.9).all()
    assert (first["tokens"]["own"][:, own.index("heading_cos")] > 0.7).all()
    assert first["tokens"]["own_escort"][0, spec.TOKEN_SPECS["own_escort"].index("x")] < -1.0
    for _ in range(30):
        actions = {}
        for name, obs in output.obs.items():
            assert space.contains(obs)
            assert obs["fighter_valid"].all()
            legal = obs["legal_target"]
            target = [rng.choice(np.flatnonzero(legal[i])) for i in range(spec.NUM_FIGHTERS)]
            actions[name] = {
                "motion": rng.uniform(-1, 1, (spec.NUM_FIGHTERS, 2)).astype(np.float32),
                "target": np.array(target),
            }
        output = worker.step(actions)


def test_penalty_total_matches_ruler(worker):
    """4機を南北方向に飛ばして場外に出し、観測の累計を Ruler 内部の値と比べる(内部の値は検証にだけ使う)。"""
    output = _start(worker, seed=1)
    ruler = worker.env.manager.getRuler()()
    own = spec.TOKEN_SPECS["own"]
    compared = 0
    while not output.done:
        actions = {}
        for name, obs in output.obs.items():
            tokens = obs["tokens"]["own"]
            heading = np.arctan2(
                tokens[:, own.index("heading_sin")], tokens[:, own.index("heading_cos")]
            )
            error = (np.pi / 2 - heading + np.pi) % (2 * np.pi) - np.pi
            motion = np.stack([np.clip(error * 3, -1, 1), np.ones(spec.NUM_FIGHTERS)], axis=1)
            actions[name] = {
                "motion": motion.astype(np.float32),
                "target": np.zeros(spec.NUM_FIGHTERS, dtype=int),
            }
            observed = _penalty_total(obs)
            assert observed == pytest.approx(ruler.totalPenalty["Blue"], abs=1e-4)
            compared += observed > 0
        output = worker.step(actions)
    assert compared > 0
    assert output.result["end_reason"] == "PENALTY"

    # ワーカーは試合をまたいで使い回すので、次の試合で累計が0から始まるか確かめる
    output = _start(worker, seed=2)
    (obs,) = output.obs.values()
    assert _penalty_total(obs) == 0.0


def test_observation_reads_each_fighter_observables_once(worker, monkeypatch):
    # Agent の parents(Accessor)の observables は読むたびに全体をコピーするので(1回 約0.25ms)、
    # 観測を1回作る間に生存機ごとに1回だけ読む
    output = _start(worker, seed=1)
    for _ in range(5):
        output = worker.step({name: _zero_action() for name in output.obs})
    agent = next(a() for a in worker.env.manager.getAgents() if "token" in a().getFullName())
    parents = agent._ordered_parents()
    accessor = type(parents[0])
    original = accessor.observables
    reads = []

    def counted(self):
        reads.append(self.getFullName())
        return original.__get__(self)

    monkeypatch.setattr(accessor, "observables", property(counted))
    agent.makeObs()
    alive = sorted(p.getFullName() for p in parents if p.isAlive())
    assert alive
    assert sorted(reads) == alive
