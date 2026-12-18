import json
from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest
import torch

from acac.models.network import ModelConfig, PolicyNetwork
from acac.policies.neural import NeuralPolicy
from acac.training.ppo import train
from acac.training.ppo.buffer import Trajectory
from acac.training.ppo.league import League, LeagueConfig, _counts
from acac.training.ppo.rollout import SELF_PLAY, Collected, make_cards
from acac.training.ppo.train import load_initial_model, run, shaping_weight

SMALL = dict(d_model=32, num_heads=2, ffn_dim=64, encoder_layers=1, decoder_layers=1)


# --- 相手の選び方 ---


def test_counts_follow_ratios_and_sum_to_total():
    assert _counts(64, [0.5, 0.3, 0.2]) == [32, 19, 13]
    assert sum(_counts(7, [0.5, 0.3, 0.2])) == 7


def _league(pool_size=20):
    return League(LeagueConfig(pool_size=pool_size), "anchor", lambda path: f"loaded:{path}")


def test_opponents_follow_ratios():
    league = _league()
    league.add("a.pt")
    league.add("b.pt")
    opponents = league.opponents(64, np.random.default_rng(0))
    kinds = Counter(o if o in (SELF_PLAY, "anchor") else "pool" for o in opponents)
    assert kinds == {SELF_PLAY: 32, "pool": 19, "anchor": 13}
    assert set(o for o in opponents if o.startswith("loaded:")) <= {"loaded:a.pt", "loaded:b.pt"}


def test_opponents_include_benchmarks_run_in_workers():
    config = LeagueConfig(
        self_play=0.6,
        pool=0.0,
        anchor=0.0,
        benchmark=0.4,
        benchmark_players=["benchmark_fixed", "benchmark_random"],
    )
    league = League(config, "anchor", lambda path: f"loaded:{path}")
    opponents = league.opponents(64, np.random.default_rng(0))
    benchmarks = [o for o in opponents if o != SELF_PLAY]
    assert len(benchmarks) == 26 and opponents.count(SELF_PLAY) == 38
    # ワーカーの中で動くので学習側の推論を持たず、label は player 名
    assert all(o.policy is None and o.label == o.player for o in benchmarks)
    assert {o.player for o in benchmarks} == {"benchmark_fixed", "benchmark_random"}
    # BenchMark との試合では、学習の記録は学習中のモデルの陣営の分だけ
    cards = make_cards(opponents, seed=0)
    for card, opponent in zip(cards, opponents, strict=True):
        assert len(card["learner_teams"]) == (2 if opponent == SELF_PLAY else 1)


def test_league_config_rejects_invalid_benchmark_players():
    with pytest.raises(ValueError, match="benchmark_players が空"):
        LeagueConfig(benchmark=0.3, benchmark_players=[])
    with pytest.raises(ValueError, match="benchmark_fixd"):
        LeagueConfig(benchmark=0.3, benchmark_players=["benchmark_fixd"])
    # 学習中のモデルの player は BenchMark の代わりにならない
    with pytest.raises(ValueError, match="token"):
        LeagueConfig(benchmark=0.3, benchmark_players=["token"])
    # BenchMark を使わないなら一覧が空でもよい
    LeagueConfig(benchmark=0.0, benchmark_players=[])


def test_empty_pool_falls_back_to_self_play():
    opponents = _league().opponents(10, np.random.default_rng(0))
    assert Counter(opponents) == {SELF_PLAY: 8, "anchor": 2}


def test_pool_uses_newest_checkpoints():
    league = _league(pool_size=2)
    for name in ("a.pt", "b.pt", "c.pt"):
        league.add(name)
    assert league.candidates() == ["b.pt", "c.pt"]
    restored = _league(pool_size=2)
    restored.load_state_dict(league.state_dict())
    assert restored.pool == ["a.pt", "b.pt", "c.pt"]


def test_shaping_weight_is_constant_without_decay():
    assert shaping_weight(0.25, None, 0) == 0.25
    assert shaping_weight(0.25, None, 10_000) == 0.25


def test_shaping_weight_decays_to_zero():
    assert shaping_weight(0.1, 10, 0) == pytest.approx(0.1)
    assert shaping_weight(0.1, 10, 5) == pytest.approx(0.05)
    assert shaping_weight(0.1, 10, 10) == 0.0
    assert shaping_weight(0.1, 10, 20) == 0.0
    assert shaping_weight(0.1, 0, 0) == 0.0


def test_collect_metrics_counts_decided_matches_and_matches_with_kills():
    def result(winner, alive, end_reason="TIMEUP"):
        return {
            "winner": winner,
            "alive": alive,
            "end_reason": end_reason,
            "elapsed": 1800.0,
            "side": "Blue",
            "opponent": SELF_PLAY,
            "scores": {"Blue": 0.5, "Red": 0.5},
        }

    collected = Collected(
        trajectories=[Trajectory(), Trajectory(penalty_loss=-0.5)],
        results=[
            result("Draw", {"Blue": 4, "Red": 4}),
            result("Draw", {"Blue": 4, "Red": 3}),
            result("Blue", {"Blue": 2, "Red": 1}, "ELIMINATION"),
            result("Red", {"Blue": 4, "Red": 4}, "PENALTY"),
        ],
    )
    collected.results[0]["opponent"] = "benchmark_fixed"
    collected.results[2]["opponent"] = "benchmark_fixed"
    collected.results[3]["opponent"] = "benchmark_fixed"
    metrics = train._collect_metrics(collected)
    # BenchMark との成績(学習中のモデルは Blue): 引き分け、勝ち、負け
    assert metrics["matches_benchmark_fixed"] == 3
    assert metrics["record_benchmark_fixed"] == [1, 1, 1]
    assert "(1勝1分1敗)" in train._record(metrics["record_benchmark_fixed"])
    assert metrics["decided_rate"] == 0.5
    assert metrics["kill_match_rate"] == 0.5
    assert metrics["end_elimination_rate"] == 0.25
    assert metrics["end_penalty_rate"] == 0.25
    assert metrics["end_timeup_rate"] == 0.5
    assert metrics["penalty_loss_per_match"] == -0.25


# --- 学習ループ ---


def _bc_checkpoint(path):
    torch.manual_seed(0)
    model = PolicyNetwork(ModelConfig(**SMALL))
    torch.save({"model_config": asdict(model.config), "state_dict": model.state_dict()}, path)
    return model


def _config(init, updates):
    return {
        "resume": None,
        "init": str(init),
        "seed": 0,
        "device": "cpu",
        "num_workers": 2,
        "updates": updates,
        "matches_per_update": 2,
        "gamma": 0.999,
        "lam": 1.0,
        "lr": 1e-3,
        "update": {"epochs": 1, "minibatch_size": 256, "grad_clip": 1.0},
        "loss": {
            "clip": 0.2,
            "value_weight": 0.5,
            "entropy_weight": 0.0,
            "reference_weight": 1e-3,
            "normalize_advantage": True,
        },
        "warmup": {"updates": 1, "lr": 1e-3, "update": {}},
        "shaping": {"weight": 0.05, "decay_updates": 2},
        "league": {"self_play": 0.5, "pool": 0.5, "anchor": 0.0, "pool_size": 20},
        "snapshot_every": 1,
        "eval": {
            "every": 3,
            "matches": 2,
            "seed": 1,
            "promote_vs_best": 0.55,
            "promote_vs_anchor": 0.6,
            "benchmarks": [],
        },
    }


def test_load_initial_model_adds_critic_and_keeps_actor(tmp_path):
    bc = _bc_checkpoint(tmp_path / "bc.pt")
    model, reference = load_initial_model(tmp_path / "bc.pt", torch.device("cpu"))
    assert model.privileged_embedding is not None
    assert set(reference) == {n for n, _ in bc.named_parameters()}
    for name, param in bc.named_parameters():
        torch.testing.assert_close(model.get_parameter(name), param)


class _NoEnv:
    """ワーカーを立ち上げない VecEnv の代わり(更新0回の run で、準備の部分だけを確かめる)。"""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize("separate_anchor", [False, True])
def test_anchor_checkpoint_is_separate_from_init(tmp_path, monkeypatch, separate_anchor):
    init_model = _bc_checkpoint(tmp_path / "init.pt")
    torch.manual_seed(1)
    other = PolicyNetwork(ModelConfig(**SMALL))
    torch.save(
        {"model_config": asdict(other.config), "state_dict": other.state_dict()},
        tmp_path / "anchor.pt",
    )
    initial = {}
    real_load_initial_model = train.load_initial_model

    def recording_load_initial_model(path, device, *args, **kwargs):
        initial["path"] = path
        initial["model"], initial["reference"] = real_load_initial_model(
            path, device, *args, **kwargs
        )
        return initial["model"], initial["reference"]

    leagues = []

    def recording_league(config, anchor, factory):
        leagues.append(anchor)
        return League(config, anchor, factory)

    monkeypatch.setattr(train, "VecEnv", _NoEnv)
    monkeypatch.setattr(train, "load_initial_model", recording_load_initial_model)
    monkeypatch.setattr(train, "League", recording_league)
    config = _config(tmp_path / "init.pt", updates=0)
    config["anchor"] = str(tmp_path / "anchor.pt") if separate_anchor else None
    run(config, tmp_path / "out", log=lambda *_: None)

    # 初期の重みと L2 の罰の基準は、anchor を分けても init のまま
    assert initial["path"] == tmp_path / "init.pt"
    for name, param in init_model.named_parameters():
        assert torch.equal(initial["reference"][name].cpu(), param.detach())
    # anchor(相手の割合と、昇格の条件の比較相手)は anchor を指定したときだけそのチェックポイント
    expected = other if separate_anchor else init_model
    anchor_state = leagues[0].policy.model.state_dict()
    for name, value in expected.state_dict().items():
        assert torch.equal(anchor_state[name].cpu(), value)


@pytest.mark.parametrize("async_collect", [False, True])
def test_training_loop_warms_up_resumes_and_evaluates(tmp_path, async_collect):
    bc = _bc_checkpoint(tmp_path / "bc.pt")
    out_dir = tmp_path / "run"

    def config(updates, resume=True):
        c = _config(tmp_path / "bc.pt", updates)
        # 昇格の経路を通すため、評価のたびに必ず昇格させる
        c["eval"].update(every=2, promote_vs_best=0.0, promote_vs_anchor=0.0)
        c["async_collect"] = async_collect
        c["range_mask"] = True
        c["fire_rnorm_max"] = 0.5
        return dict(c, resume=str(out_dir)) if resume else c

    run(config(1, resume=False), out_dir, log=lambda _: None)

    # 1回目はウォームアップなので、Actor は BC のまま
    state = torch.load(out_dir / "last.pt", weights_only=False)
    # 射程の mask の設定は、BC のチェックポイントになくてもスナップショットに残る
    assert state["model_config"]["range_mask"] is True
    assert state["model_config"]["fire_rnorm_max"] == 0.5
    assert state["update"] == 1
    for name, param in bc.state_dict().items():
        torch.testing.assert_close(state["state_dict"][name], param)
    assert len(state["league"]["pool"]) == 1
    assert state["best"]["update"] is None

    # 2回目の評価の相手は anchor(best はまだ BC)。昇格して best.pt ができる
    result = run(config(2), tmp_path / "unused", log=lambda _: None)
    assert set(result["eval"]) == {"anchor"}
    assert result["promoted"]
    state = torch.load(out_dir / "last.pt", weights_only=False)
    assert state["best"] == {"path": str(out_dir / "best-u00002.pt"), "update": 2}
    best = NeuralPolicy.load(out_dir / "best.pt", "cpu")
    for name, param in state["state_dict"].items():
        torch.testing.assert_close(best.model.state_dict()[name], param)

    # best.pt から次の学習を始めると、Critic ごと読み、L2 の罰の基準は Actor だけになる
    model, reference = load_initial_model(out_dir / "best.pt", torch.device("cpu"))
    for name, param in state["state_dict"].items():
        torch.testing.assert_close(model.state_dict()[name], param)
    assert set(reference) == {n for n, _ in bc.named_parameters()}

    # 再開すると、評価の相手に best.pt が加わる
    result = run(config(4), tmp_path / "unused", log=lambda _: None)
    assert set(result["eval"]) == {"best", "anchor"}
    # 再開のたびに、そのときの設定を再開した更新の番号付きで残す
    assert json.loads((out_dir / "config_u00001.json").read_text())["updates"] == 2
    assert json.loads((out_dir / "config_u00002.json").read_text())["updates"] == 4

    lines = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["update"] for r in lines] == [1, 2, 3, 4]
    assert [r["phase"] for r in lines] == ["warmup", "ppo", "ppo", "ppo"]
    assert lines[0]["shaping_weight"] == pytest.approx(0.05)
    assert lines[2]["shaping_weight"] == 0.0
    assert all("return_std" in r and "value_rmse" in r for r in lines)
    # 途中の報酬の外れ値を追うための記録
    first = lines[0]
    assert first["shaping_min"] <= first["shaping_per_match"] <= first["shaping_max"]
    assert first["shaping_SeminarShaping01"] + first["shaping_SeminarShaping02"] == pytest.approx(
        first["shaping_per_match"]
    )
    assert len(first["shaping_extremes"]) > 0
    state = torch.load(out_dir / "last.pt", weights_only=False)
    assert state["update"] == 4
    assert len(state["league"]["pool"]) == 4
    assert any(
        not torch.equal(state["state_dict"][name], param) for name, param in bc.state_dict().items()
    )
    assert len((out_dir / "commit.txt").read_text().splitlines()) == 3


_EVAL = {"promote_vs_best": 0.55, "promote_vs_anchor": 0.6, "seed": 1, "confirm_matches": 64}


def _fake_evaluate(monkeypatch, scores):
    calls = []

    def evaluate(env, model, opponents, num_matches, seed, device, *args):
        calls.append((sorted(opponents), num_matches, seed))
        return {name: {"mean_score": scores[name]} for name in opponents}

    monkeypatch.setattr(train, "evaluate", evaluate)
    return calls


def _decide(scores, eval_config=_EVAL, targets=("anchor", "benchmark_fixed")):
    return train._decide_promotion(
        None, None, dict.fromkeys(targets), scores, eval_config, "cpu", lambda _: None, 10
    )


def test_promotion_is_not_confirmed_when_quick_eval_fails(monkeypatch):
    calls = _fake_evaluate(monkeypatch, {})
    assert _decide({"anchor": 0.59, "benchmark_fixed": 0.9}) == (False, None)
    assert calls == []


def test_promotion_is_confirmed_against_best_and_anchor_with_other_cards(monkeypatch):
    calls = _fake_evaluate(monkeypatch, {"best": 0.56, "anchor": 0.61})
    promoted, confirm = _decide(
        {"best": 0.7, "anchor": 0.7, "benchmark_fixed": 0.5},
        targets=("best", "anchor", "benchmark_fixed"),
    )
    assert promoted
    assert set(confirm) == {"best", "anchor"}
    assert calls == [(["anchor", "best"], 64, 2)]


def test_promotion_is_rejected_when_confirmation_fails(monkeypatch):
    _fake_evaluate(monkeypatch, {"anchor": 0.58})
    promoted, confirm = _decide({"anchor": 0.65, "benchmark_fixed": 0.5})
    assert not promoted
    assert confirm["anchor"]["mean_score"] == 0.58


def test_promotion_without_confirmation(monkeypatch):
    calls = _fake_evaluate(monkeypatch, {})
    eval_config = dict(_EVAL, confirm_matches=None)
    assert _decide({"anchor": 0.6, "benchmark_fixed": 0.5}, eval_config) == (True, None)
    assert calls == []


def test_training_loop_with_memory_trains_on_sequences_and_evaluates(tmp_path):
    bc = _bc_checkpoint(tmp_path / "bc.pt")
    out_dir = tmp_path / "run"
    c = _config(tmp_path / "bc.pt", 2)
    c["eval"].update(every=2, promote_vs_best=0.0, promote_vs_anchor=0.0)
    c["memory"] = {"size": 32, "action": True, "sequence_length": 4, "burn_in": 2}
    # BenchMark(ワーカーの中で動く相手)との試合も、記憶を持つモデルで集める
    c["league"] = {
        "self_play": 0.5,
        "pool": 0.0,
        "anchor": 0.0,
        "pool_size": 20,
        "benchmark": 0.5,
        "benchmark_players": ["benchmark_random"],
    }
    # 記憶を持つネットワークは CUDA Graphs を使わずに推論する(指定しても無視される)
    c["cuda_graphs"] = True
    run(c, out_dir, log=lambda _: None)
    # 再開では、設定に記憶の次元がなくても(既定の null に戻っても)スナップショットの構造で続ける
    c = dict(c, updates=3, resume=str(out_dir))
    c["memory"] = {"size": None, "action": None, "sequence_length": 4, "burn_in": 2}
    run(c, tmp_path / "unused", log=lambda _: None)

    lines = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in lines] == ["warmup", "ppo", "ppo"]
    assert all(r["matches_benchmark_random"] == 1 for r in lines)
    assert all(sum(r["record_benchmark_random"]) == 1 for r in lines)
    assert all(np.isfinite(r["approx_kl"]) for r in lines[1:])
    # 評価では、記憶を持つ今のモデルを NeuralPolicy として戦わせる
    assert set(lines[1]["eval"]) == {"anchor"} and lines[1]["promoted"]
    state = torch.load(out_dir / "last.pt", weights_only=False)
    assert state["model_config"]["memory_size"] == 32
    assert state["model_config"]["memory_action"] is True
    assert "memory_cell.weight_ih" in state["state_dict"]
    # BC の重みは記憶を持たないので、記憶の出力は0から始まり、PPO の更新で動く
    assert state["state_dict"]["memory_out.weight"].abs().sum() > 0
    # 前の行動(23)を query(32)につなげて LSTM に入れる
    assert state["state_dict"]["memory_cell.weight_ih"].shape[1] == 32 + 23
    best = NeuralPolicy.load(out_dir / "best.pt", "cpu")
    assert best.model.memory_cell is not None
    del bc


def test_memory_checkpoint_cannot_be_loaded_without_memory(tmp_path):
    model = PolicyNetwork(ModelConfig(**SMALL, memory_size=8))
    torch.save(
        {"model_config": asdict(model.config), "state_dict": model.state_dict()},
        tmp_path / "memory.pt",
    )
    with pytest.raises(ValueError, match="記憶"):
        load_initial_model(tmp_path / "memory.pt", torch.device("cpu"), memory_size=0)
