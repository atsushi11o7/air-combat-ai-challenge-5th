"""PPO の学習ループ。BC のモデルから始め、試合を集めて更新することを繰り返す。

    python -m acac.training.ppo.train name=<名前> [key=value ...]
    python -m acac.training.ppo.train name=<名前> resume=<実行ディレクトリ>

構成は docs/rl-design.md の「PPO」。設定は conf/ppo.yaml。
"""

import copy
import gc
import json
import logging
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...evaluation.arena import NUM_FIGHTERS, Entrant, run_matches, summarize
from ...models.network import ModelConfig, PolicyNetwork, value_parameters
from ...policies.neural import NeuralPolicy
from ..checkpoint import save_checkpoint
from ..env.privileged import PRIVILEGED_DIMS
from ..env.score import TEAMS
from ..env.vec_env import VecEnv
from ..paths import INTERIM_DIR, REPO_ROOT
from .buffer import Batch, build_batch
from .collector import BackgroundCollector
from .league import League, LeagueConfig
from .losses import LossConfig
from .rollout import SELF_PLAY, EventRewards
from .update import UpdateConfig, ppo_update, value_warmup

ANCHOR = "anchor"
POOL = "pool"


def shaping_weight(weight: float, decay_updates: int | None, update: int) -> float:
    """途中の報酬の重み。

    Args:
        weight: 最初の重み。
        decay_updates: None なら重みを weight のまま変えない。指定すると weight から
            decay_updates 回の更新で直線的に0にする(0以下なら最初から0)。
        update: これまでの更新の回数。

    Returns:
        重み。
    """
    if decay_updates is None:
        return weight
    if decay_updates <= 0:
        return 0.0
    return weight * max(0.0, 1.0 - update / decay_updates)


def explained_variance(batch: Batch) -> float:
    """価値の推定が収益の分散をどれだけ説明しているか(1 が完全、0 以下は平均値以下)。"""
    var = batch.returns.var()
    if var <= 0:
        return float("nan")
    return float(1.0 - (batch.returns - batch.old_values).var() / var)


def _git_commit() -> str:
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD")
    return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def load_initial_model(
    path: Path,
    device: torch.device,
    memory_size: int | None = None,
    memory_action: bool | None = None,
) -> tuple[PolicyNetwork, dict]:
    """BC か PPO のチェックポイントから、Critic を持つネットワークを作る。

    BC のチェックポイントには Critic がないので、Critic は初期値のまま足す。PPO のチェックポイント
    (best.pt など)なら Critic も読む。途中の報酬ありの学習の結果から、途中の報酬なしの学習を
    始めるときに使う。

    Args:
        path: BC か PPO のチェックポイント。
        device: 置くデバイス。
        memory_size: 記憶(LSTM)の次元。None ならチェックポイントの設定のまま。記憶を持たない
            チェックポイントに記憶を足すときは、記憶の部分は初期値のまま(出力に足す線形層が0なので、
            読み込んだ直後の出力は元のネットワークと一致する)。
        memory_action: 前の行動を記憶(LSTM)の入力につなげるか。None ならチェックポイントの設定のまま。
            LSTM の入力の次元が変わるので、記憶を持つチェックポイントでは変えられない(記憶を
            持たないチェックポイントに、前の行動つきの記憶を足すことはできる)。

    Returns:
        ネットワークと、読み込んだ Actor の重み(L2 の罰の基準。Critic のパラメータは含まない)。

    Raises:
        ValueError: チェックポイントに Actor の一部が欠けている場合と、記憶を持つチェックポイントを
            記憶なし(``memory_size=0``)で読もうとした場合。
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    overrides = {"privileged_dims": PRIVILEGED_DIMS}
    if memory_size is not None:
        overrides["memory_size"] = memory_size
    if memory_action is not None:
        overrides["memory_action"] = memory_action
    config = ModelConfig(**{**checkpoint["model_config"], **overrides})
    if config.memory_size == 0:
        # 前の行動は記憶の入力なので、記憶を持たないネットワークには足さない
        config.memory_action = False
    saved = checkpoint["model_config"]
    if (
        saved.get("memory_size", 0) > 0
        and config.memory_size > 0
        and config.memory_action != saved.get("memory_action", False)
    ):
        raise ValueError(
            "記憶を持つチェックポイントの、前の行動の有無(memory.action)は変えられない"
            f"(LSTM の入力の次元が変わるため): {path}"
        )
    model = PolicyNetwork(config)
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    critic = {
        n for n, p in model.named_parameters() if any(p is q for q in value_parameters(model))
    }
    # 記憶の部分も、記憶を持たないチェックポイントにはないので初期値のまま足す
    memory = {n for n, _ in model.named_parameters() if n.startswith("memory_")}
    if any(n.startswith("memory_") for n in unexpected):
        raise ValueError(
            "記憶(LSTM)を持つチェックポイントは、記憶なし(memory.size: 0)では読み込めない"
            f"(学習した記憶を捨てることになるため): {path}"
        )
    if unexpected or set(missing) - critic - memory:
        raise ValueError(f"BC の重みが合わない: 欠け {missing}、余り {unexpected}")
    model.to(device)
    reference = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if n in checkpoint["state_dict"] and n not in critic
    }
    return model, reference


def _snapshot(model: PolicyNetwork, update: int, **extra) -> dict[str, Any]:
    # NeuralPolicy.load と build_submission --model がそのまま読める形
    return {
        "model_config": asdict(model.config),
        "state_dict": model.state_dict(),
        "update": update,
        **extra,
    }


def _frozen(
    model: PolicyNetwork, label: str, device, player: str, deterministic: bool = False
) -> Entrant:
    return Entrant(player, label, NeuralPolicy(copy.deepcopy(model), device, deterministic))


def _opponent_kind(label: str) -> str:
    if label in (SELF_PLAY, ANCHOR):
        return label
    # BenchMark の相手の label は player 名(league.py)
    return label if label.startswith("benchmark") else POOL


def _rss_gb() -> float:
    """このプロセスの今の RSS(GB)。読めなければ NaN。"""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    return float("nan")


def _collect_metrics(collected) -> dict[str, Any]:
    """試合の結果を、相手の種類ごとの得点と、撃墜・被撃墜の数にまとめる。"""
    metrics: dict[str, Any] = {}
    by_kind = defaultdict(list)
    for result in collected.results:
        by_kind[_opponent_kind(result["opponent"])].append(result)
    for kind, results in by_kind.items():
        metrics[f"matches_{kind}"] = len(results)
        if kind != SELF_PLAY:
            metrics[f"score_{kind}"] = float(np.mean([r["scores"][r["side"]] for r in results]))
            # 学習中の BenchMark などとの成績を、評価を待たずに追えるよう勝敗も残す
            metrics[f"record_{kind}"] = [
                sum(r["winner"] == r["side"] for r in results),
                sum(r["winner"] not in TEAMS for r in results),
                sum(r["winner"] in TEAMS and r["winner"] != r["side"] for r in results),
            ]
    trajectories = collected.trajectories
    # *_per_match は学習中のモデルの1陣営・1試合あたり(軌跡あたり)。自己対戦の1試合からは両陣営の
    # 2本、BenchMark などとの試合からは1本を数える
    metrics["kills_per_match"] = float(np.mean([t.kills for t in trajectories]))
    metrics["losses_per_match"] = float(np.mean([t.losses for t in trajectories]))
    metrics["guard_kills_per_match"] = float(np.mean([t.guard_kills for t in trajectories]))
    metrics["event_reward_per_match"] = float(np.mean([t.event_reward for t in trajectories]))
    # 重みを掛ける前の途中の報酬(重みが0の更新では計算しないので0)。外れ値を追えるよう、
    # 軌跡ごとの最小・最大、報酬のモデルごとの平均、大きさの上位の軌跡の内訳も残す
    shaping = np.array([t.shaping for t in trajectories])
    metrics["shaping_per_match"] = float(shaping.mean())
    # 失格への追加の報酬(学習の陣営1つあたり)。公式の得点には入らない
    metrics["penalty_loss_per_match"] = float(np.mean([t.penalty_loss for t in trajectories]))
    metrics["shaping_min"] = float(shaping.min())
    metrics["shaping_max"] = float(shaping.max())
    models = sorted({m for t in trajectories for m in t.shaping_terms})
    for model in models:
        metrics[f"shaping_{model}"] = float(
            np.mean([t.shaping_terms.get(model, 0.0) for t in trajectories])
        )
    extremes = sorted(trajectories, key=lambda t: abs(t.shaping), reverse=True)[:3]
    metrics["shaping_extremes"] = [
        {
            "shaping": t.shaping,
            "terms": t.shaping_terms,
            "steps": len(t),
            "kills": t.kills,
            "losses": t.losses,
        }
        for t in extremes
    ]
    metrics["steps_per_match"] = float(np.mean([len(t) for t in trajectories]))
    metrics["elapsed_per_match"] = float(np.mean([r["elapsed"] for r in collected.results]))
    # 撃墜の平均件数だけでは、一部の試合に偏っているか分からないので、試合の割合も残す
    results = collected.results
    metrics["decided_rate"] = float(np.mean([r["winner"] in TEAMS for r in results]))
    metrics["kill_match_rate"] = float(
        np.mean([any(r["alive"][t] < NUM_FIGHTERS for t in TEAMS) for r in results])
    )
    # 学習の試合の終わり方。場外の失格(PENALTY)が減っているかを見る
    for reason in ("ELIMINATION", "PENALTY", "TIMEUP"):
        metrics[f"end_{reason.lower()}_rate"] = float(
            np.mean([r["end_reason"] == reason for r in results])
        )
    metrics["failures"] = collected.failures
    return metrics


def evaluate(
    env: VecEnv,
    model: PolicyNetwork,
    opponents: dict[str, Entrant | str],
    num_matches: int,
    seed: int,
    device,
    learner_player: str = "token",
    deterministic: bool = False,
) -> dict[str, dict[str, Any]]:
    """今のモデルを相手ごとに戦わせて集計する。カードは毎回同じ seed で作る(評価どうしを比べるため)。

    Args:
        env: ワーカー。
        model: 今のモデル。
        opponents: 名前ごとの相手。
        num_matches: 相手ごとの試合数。
        seed: 対戦カードの seed。
        device: 推論のデバイス。
        learner_player: 今のモデルが使う player 名。
        deterministic: 今のモデルの行動を代表値にするか。相手の選び方は変えない。

    Returns:
        相手の名前ごとの集計(arena.summarize の形)。
    """
    player = _frozen(model, "current", device, learner_player, deterministic)
    return {
        name: summarize(
            run_matches(player, opponent, num_matches, env.num_workers, seed, log=_quiet, env=env)
        )
        for name, opponent in opponents.items()
    }


def _passes_promotion(scores: dict[str, float], eval_config: dict[str, Any]) -> bool:
    """評価の平均得点が昇格の条件を満たすか。best がまだないときは anchor を best とみなす。"""
    vs_best = scores.get("best", scores[ANCHOR])
    return (
        vs_best >= eval_config["promote_vs_best"]
        and scores[ANCHOR] >= eval_config["promote_vs_anchor"]
    )


def _decide_promotion(
    env: VecEnv,
    model: PolicyNetwork,
    targets: dict[str, Entrant | str],
    scores: dict[str, float],
    eval_config: dict[str, Any],
    device,
    log,
    update: int,
    learner_player: str = "token",
) -> tuple[bool, dict[str, dict[str, Any]] | None]:
    """昇格させるかを決める。

    評価の試合数が少ないと平均得点のぶれが大きく、実力が届かなくても条件を超えることがある。
    ``confirm_matches`` を指定したときは、評価で条件を満たしたら、best と anchor を相手に別のカード
    (seed + 1)のその試合数で確かめ直し、その結果で決める。

    Args:
        env: ワーカー。
        model: 今のモデル。
        targets: 評価の相手。
        scores: 評価の相手ごとの平均得点。
        eval_config: 設定の ``eval``。
        device: 推論のデバイス。
        log: 途中経過を出す関数。
        update: 何回目の更新か(ログ用)。

    Returns:
        昇格させるかと、確かめ直したときはその集計(``evaluate`` の形。しなければ None)。
    """
    if not _passes_promotion(scores, eval_config):
        return False, None
    confirm_matches = eval_config.get("confirm_matches")
    if not confirm_matches:
        return True, None
    rivals = {k: v for k, v in targets.items() if k in ("best", ANCHOR)}
    confirm = evaluate(
        env,
        model,
        rivals,
        confirm_matches,
        eval_config["seed"] + 1,
        device,
        learner_player,
        eval_config.get("deterministic", False),
    )
    confirm_scores = {name: s["mean_score"] for name, s in confirm.items()}
    log(f"[確認 {update}] " + " ".join(f"{n} {s:.3f}" for n, s in confirm_scores.items()))
    return _passes_promotion(confirm_scores, eval_config), confirm


def _quiet(_message: str):
    pass


def run(config: dict[str, Any], out_dir: Path, log=print) -> dict[str, Any]:
    """PPO の学習を行う。

    Args:
        config: ``conf/ppo.yaml`` と同じ形の設定(hydra の部分を除く)。
        out_dir: 出力先。``config["resume"]`` を指定したときは、そのディレクトリに続きを書く。
        log: 途中経過を出す関数。

    Returns:
        最後の更新の指標。
    """
    resume = config.get("resume")
    out_dir = Path(resume) if resume else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pool").mkdir(exist_ok=True)
    device = torch.device(config["device"])
    torch.manual_seed(config["seed"])

    init = Path(config["init"])
    memory_config = config.get("memory") or {}
    memory_size = memory_config.get("size")
    memory_action = memory_config.get("action")
    range_mask = config.get("range_mask")
    fire_rnorm_max = config.get("fire_rnorm_max")
    state = None
    if resume:
        state = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
        # 構造は再開先のスナップショットに合わせる。設定の memory.size や range_mask を書き忘れても、
        # 書き換えても、途中までの学習と同じネットワークで続ける
        memory_size = state["model_config"].get("memory_size", 0)
        memory_action = state["model_config"].get("memory_action", False)
        range_mask = state["model_config"].get("range_mask")
        fire_rnorm_max = state["model_config"].get("fire_rnorm_max")
    model, reference = load_initial_model(init, device, memory_size, memory_action)
    # 記憶を持つネットワークは、軌跡を系列に区切って学習する
    sequence = (
        (memory_config["sequence_length"], memory_config["burn_in"])
        if model.memory_cell is not None
        else None
    )
    if range_mask is not None:
        # 初期値のチェックポイントの設定を上書きする。スナップショットにも残り、提出物も同じ mask になる
        model.config.range_mask = bool(range_mask)
    if fire_rnorm_max is not None:
        model.config.fire_rnorm_max = float(fire_rnorm_max)
    event_rewards = EventRewards(**(config.get("event_rewards") or {}))
    # 学習中のモデル(と、その過去の重み)が使う player。token_open は開始直後のルールを使う
    learner_player = config.get("learner_player", "token")
    loss_config = LossConfig(**config["loss"])
    update_config = UpdateConfig(**config["update"])
    critic_update_config = UpdateConfig(**{**config["update"], **config["warmup"]["update"]})
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    critic_optimizer = torch.optim.Adam(value_parameters(model), lr=config["warmup"]["lr"])
    # anchor は既定では初期値と同じ。別のチェックポイントを指定すると、初期値(と L2 の罰の基準)とは
    # 別のモデルを、相手の割合と昇格の条件の anchor にする
    anchor_path = Path(config["anchor"]) if config.get("anchor") else init
    anchor = Entrant("token", ANCHOR, NeuralPolicy.load(anchor_path, device))
    league = League(
        LeagueConfig(**config["league"]),
        anchor,
        lambda path: Entrant(
            learner_player, f"{POOL}:{Path(path).stem}", NeuralPolicy.load(path, device)
        ),
    )
    rng = np.random.default_rng(config["seed"])
    update = 0
    best = {"path": str(init), "update": None}

    generator = torch.Generator().manual_seed(config["seed"])
    if state is not None:
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        league.load_state_dict(state["league"])
        rng.bit_generator.state = state["rng"]
        if "minibatch_rng" in state:
            generator.set_state(state["minibatch_rng"])
        update, best = state["update"], state["best"]
        log(f"再開: 更新 {update} 回目から、best は {best['path']}")
        # 再開時に変えられる設定(報酬の重み、lr、相手の割合など)が、どの更新から効いたか追えるよう残す
        (out_dir / f"config_u{update:05d}.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False)
        )
    else:
        (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    with open(out_dir / "commit.txt", "a") as f:
        f.write(f"update {update}: {_git_commit()}\n")
    best_entrant = (
        anchor
        if best["update"] is None
        else Entrant(learner_player, "best", NeuralPolicy.load(Path(best["path"]), device))
    )

    collector = BackgroundCollector(model, device, cuda_graphs=config.get("cuda_graphs", False))
    async_collect = config.get("async_collect", False)
    if state is not None:
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    shaping = config["shaping"]
    result: dict[str, Any] = {}
    with VecEnv(config["num_workers"], config.get("worker_max_matches", 20)) as env:

        def start_collect(index: int) -> float:
            """index 回目の更新に使う試合の収集を始め、途中の報酬の重みを返す。"""
            weight = shaping_weight(shaping["weight"], shaping.get("decay_updates"), index)
            collector.start(
                env=env,
                opponents=league.opponents(config["matches_per_update"], rng),
                seed=config["seed"] * 1_000_003 + index,
                shaping_weight=weight,
                penalty_loss_reward=config.get("penalty_loss_reward", 0.0),
                sequence=sequence,
                event_rewards=event_rewards,
                log=_quiet,
                learner_player=learner_player,
            )
            return weight

        weight = None
        while update < config["updates"]:
            start = time.perf_counter()
            if not collector.running:
                weight = start_collect(update)
            collected = collector.result()
            collect_end = time.perf_counter()
            collect_wall = collector.seconds
            this_weight = weight
            # 次の更新の収集を、この更新の間に回す。評価の前は回さない(評価も同じワーカーを使う)
            following = update + 1
            if (
                async_collect
                and following < config["updates"]
                and following % config["eval"]["every"] != 0
            ):
                weight = start_collect(following)
            collect_metrics = _collect_metrics(collected)
            batch, dropped = build_batch(
                collected.trajectories,
                config["gamma"],
                config["lam"],
                device,
                sequence=sequence,
                memory_shape=(None if sequence is None else tuple(model.initial_state(1)[0].shape)),
            )
            rss_gb = _rss_gb()
            # 次の収集の記録と同時に持たないよう、すぐに手放す(メインプロセスのメモリの上限のため)
            del collected
            gc.collect()
            batch_end = time.perf_counter()
            warming = update < config["warmup"]["updates"]
            if warming:
                metrics = value_warmup(
                    model, critic_optimizer, batch, critic_update_config, generator
                )
            else:
                metrics = ppo_update(
                    model, optimizer, batch, loss_config, update_config, reference, generator
                )
            collector.sync(model)
            update_end = time.perf_counter()
            update += 1
            result = {
                "update": update,
                "phase": "warmup" if warming else "ppo",
                "shaping_weight": this_weight,
                "samples": len(batch),
                "dropped": dropped,
                "explained_variance": explained_variance(batch),
                # EV は目標の分散が小さいと振れやすいので、目標の広がりと予測誤差も残す
                "return_std": float(batch.returns.std()),
                "value_rmse": float((batch.returns - batch.old_values).pow(2).mean().sqrt()),
                **collect_metrics,
                **metrics,
                # 非同期のときは、更新の間に終わらなかった分だけ待つ。収集そのものの時間は collect_wall
                "collect_seconds": collect_end - start,
                "collect_wall_seconds": collect_wall,
                "batch_seconds": batch_end - collect_end,
                "update_seconds": update_end - batch_end,
                # 記録を手放す前のメインプロセスの RSS(GB)
                "rss_gb": rss_gb,
            }
            # 次の収集・評価の間に前回の記録を持ち越さない(持ち越すとピークのメモリが約2倍になり、
            # RAM 15GB の環境でメインプロセスが強制終了された)
            del batch
            gc.collect()

            save_start = time.perf_counter()
            if update % config["snapshot_every"] == 0:
                path = out_dir / "pool" / f"u{update:05d}.pt"
                save_checkpoint(_snapshot(model, update), path)
                league.add(str(path))

            save_seconds = time.perf_counter() - save_start
            eval_start = time.perf_counter()
            promoted_snapshot = None
            if update % config["eval"]["every"] == 0:
                targets = {"best": best_entrant, ANCHOR: anchor}
                if best_entrant is anchor:
                    targets.pop("best")
                for name in config["eval"]["benchmarks"]:
                    targets[name] = name
                summaries = evaluate(
                    env,
                    model,
                    targets,
                    config["eval"]["matches"],
                    config["eval"]["seed"],
                    device,
                    learner_player,
                    config["eval"].get("deterministic", False),
                )
                scores = {name: s["mean_score"] for name, s in summaries.items()}
                promoted, confirm = _decide_promotion(
                    env, model, targets, scores, config["eval"], device, log, update, learner_player
                )
                if confirm is not None:
                    result["confirm"] = confirm
                if promoted:
                    promoted_snapshot = _snapshot(model, update, eval=summaries, confirm=confirm)
                    path = out_dir / f"best-u{update:05d}.pt"
                    best = {"path": str(path), "update": update}
                    best_entrant = _frozen(model, "best", device, learner_player)
                result["eval"] = {name: s for name, s in summaries.items()}
                result["promoted"] = promoted
                log(
                    f"[評価 {update}] "
                    + " ".join(
                        f"{n} {s['mean_score']:.3f}({s['win']}勝{s['draw']}分{s['loss']}敗)"
                        for n, s in summaries.items()
                    )
                    + (" → best に昇格" if promoted else "")
                )

            save_start = time.perf_counter()
            result["eval_seconds"] = save_start - eval_start if "eval" in result else 0.0
            if promoted_snapshot is not None:
                save_checkpoint(promoted_snapshot, Path(best["path"]))
            save_checkpoint(
                _snapshot(
                    model,
                    update,
                    optimizer=optimizer.state_dict(),
                    critic_optimizer=critic_optimizer.state_dict(),
                    league=league.state_dict(),
                    rng=rng.bit_generator.state,
                    minibatch_rng=generator.get_state(),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    best=best,
                    config=config,
                ),
                out_dir / "last.pt",
            )
            if promoted_snapshot is not None:
                save_checkpoint(promoted_snapshot, out_dir / "best.pt")
            end = time.perf_counter()
            result["save_seconds"] = save_seconds + end - save_start
            result["total_seconds"] = end - start
            with open(out_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            log(_format(result))
    return result


def _record(record: list[int] | None) -> str:
    return "" if record is None else f"({record[0]}勝{record[1]}分{record[2]}敗)"


def _format(r: dict[str, Any]) -> str:
    scores = " ".join(
        f"{k[len('score_') :]} {v:.3f}" + _record(r.get(f"record_{k[len('score_') :]}"))
        for k, v in r.items()
        if k.startswith("score_")
    )
    text = (
        f"[{r['update']}] {r['phase']} {r['samples']} 件 {scores} "
        f"撃墜 {r['kills_per_match']:.2f}(護衛 {r.get('guard_kills_per_match', 0.0):.2f}) "
        f"被撃墜 {r['losses_per_match']:.2f} 撃墜の報酬 {r.get('event_reward_per_match', 0.0):.3f} "
        f"決着 {r['decided_rate']:.0%} 撃墜あり {r['kill_match_rate']:.0%} "
        f"失格 {r.get('end_penalty_rate', 0.0):.0%}(罰 {r.get('penalty_loss_per_match', 0.0):.3f}) "
        f"途中の報酬 {r['shaping_per_match']:.2f}×{r['shaping_weight']:g} "
        f"価値 {r['value_loss']:.4f} EV {r['explained_variance']:.2f}"
    )
    if r["phase"] == "ppo":
        text += f" KL {r['approx_kl']:.4f} clip {r['clip_fraction']:.2f} ent {r['entropy']:.2f}"
    return (
        text + f"(収集 {r.get('collect_wall_seconds', r['collect_seconds']):.0f}秒 "
        f"待ち {r['collect_seconds']:.0f}秒 バッチ {r['batch_seconds']:.0f}秒 "
        f"更新 {r['update_seconds']:.0f}秒 評価 {r['eval_seconds']:.0f}秒 "
        f"保存 {r['save_seconds']:.0f}秒 合計 {r['total_seconds']:.0f}秒)"
    )


def main():
    import hydra
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("acac_interim", lambda: str(INTERIM_DIR), replace=True)

    @hydra.main(config_path="../conf", config_name="ppo", version_base="1.3")
    def _main(cfg):
        from hydra.core.hydra_config import HydraConfig

        config = OmegaConf.to_container(cfg, resolve=True)
        run(
            config, Path(HydraConfig.get().runtime.output_dir), log=logging.getLogger(__name__).info
        )

    _main()


if __name__ == "__main__":
    main()
