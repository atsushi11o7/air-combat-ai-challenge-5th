"""PPO の記録を集める。試合を最後まで回し、学習中のモデルの陣営ごとに Trajectory を作る。

推論は評価(arena)と同じく、ワーカーから届いた観測をまとめて行う。学習中のモデルの観測は Learner で、
固定の相手(BC のモデル、過去のチェックポイント)の観測は NeuralPolicy で推論する。
"""

import contextlib
from dataclasses import dataclass, field
from typing import Any

import torch

from ...evaluation.arena import Entrant
from ...models.network import PolicyNetwork, apply_forced, collate, log_prob, sample
from ..env.batching import gather, requests_of, respond, send_responses
from ..env.matchmaking import MatchMaker
from ..env.score import TEAMS
from ..env.vec_env import VecEnv
from ..env.worker import StepOutput, team_of
from .buffer import Trajectory, stack_tree
from .graphed import GraphedForward

SELF_PLAY = "self"
LEARNER_PLAYER = "token"


@dataclass
class EventRewards:
    """撃墜・被撃墜に与える途中の報酬。試合の得点(勝敗)の差より十分小さくする。

    撃墜の判定はシミュレータの内部の情報(学習時の Agent の外側)を使う。

    Attributes:
        kill: 敵の戦闘機を1機撃墜するごと。
        loss: 自陣営の戦闘機が1機撃墜されるごと(負の値で罰)。
        guard_kill: 撃墜した敵が、自陣営の護衛対象機の近く(worker.GUARD_RADIUS 以内)にいた場合に
            ``kill`` に足す分。
        outcome: 指定すると、試合の終わりの報酬をコンペの得点の代わりに、勝ち ``+outcome``、
            負け ``-outcome``、引き分け 0 にする。None なら得点のまま。
    """

    kill: float = 0.0
    loss: float = 0.0
    guard_kill: float = 0.0
    outcome: float | None = None

    def terminal(self, winner: str, team: str, score_reward: float) -> float:
        """試合の終わりの報酬。``score_reward`` はコンペの得点から作った報酬。"""
        if self.outcome is None:
            return score_reward
        if winner not in TEAMS:
            return 0.0
        return self.outcome if winner == team else -self.outcome

    def of(self, events: dict[str, Any]) -> float:
        """ワーカーの出来事(``StepOutput.events`` の1陣営分)に対する報酬。"""
        return (
            self.kill * events["kills"]
            + self.loss * events["losses"]
            + self.guard_kill * events.get("guard_kills", 0)
        )


def disqualified(result: dict[str, Any], team: str) -> bool:
    """場外ペナルティの累積で失格したか。双方失格(引き分け)なら両陣営とも失格とみなす。

    Args:
        result: ワーカーの試合の結果(``end_reason`` と ``winner``)。
        team: 陣営。

    Returns:
        失格したなら True。
    """
    return result["end_reason"] == "PENALTY" and result["winner"] != team


class MatchRecorder:
    """1試合分の、学習中のモデルの陣営ごとの記録係。

    ワーカーの出力の報酬と出来事は「前回その陣営に返してから今回まで」の分なので、その陣営が直前に
    行動を選んだステップに足す。観測が先に途切れた陣営(全機が撃墜された陣営)の最後の報酬も、
    試合の終わりの出力で、最後に行動を選んだステップに付く。

    Args:
        teams: 学習中のモデルが動かす陣営。
        shaping_weight: 途中の報酬(ワーカーの出力の events の ``shaping``)に掛ける重み。
        penalty_loss_reward: 場外ペナルティの累積で失格した陣営に、試合の得点に加えて与える報酬
            (負の値で罰)。双方失格の引き分けでは両陣営に与える。
        sequence: 記憶を持つネットワークの学習の系列の (長さ, burn-in)。系列の頭(burn-in を含む)に
            なるステップの記憶だけを残す(全ステップの記憶を残すとメモリが足りない)。None なら残さない。
        event_rewards: 撃墜・被撃墜への途中の報酬。None なら与えない。

    Attributes:
        trajectories: 陣営ごとの記録。
    """

    def __init__(
        self,
        teams: list[str],
        shaping_weight: float = 0.0,
        penalty_loss_reward: float = 0.0,
        sequence: tuple[int, int] | None = None,
        event_rewards: EventRewards | None = None,
    ):
        self.teams = list(teams)
        self.event_rewards = event_rewards or EventRewards()
        self.shaping_weight = shaping_weight
        self.penalty_loss_reward = penalty_loss_reward
        self.sequence = sequence
        self.trajectories = {team: Trajectory() for team in self.teams}

    def receive(self, output: StepOutput):
        """ワーカーの出力の報酬と出来事を、各陣営の直前のステップに足す。

        Args:
            output: ワーカーの出力。

        Raises:
            ValueError: まだ行動を選んでいない陣営に、0でない報酬が届いた場合。
        """
        for team in self.teams:
            if team not in output.rewards:
                continue
            events = output.events[team]
            trajectory = self.trajectories[team]
            trajectory.kills += events["kills"]
            trajectory.losses += events["losses"]
            trajectory.guard_kills += events.get("guard_kills", 0)
            trajectory.shaping += events["shaping"]
            for model, value in events.get("shaping_terms", {}).items():
                trajectory.shaping_terms[model] = trajectory.shaping_terms.get(model, 0.0) + value
            event_reward = self.event_rewards.of(events)
            trajectory.event_reward += event_reward
            base = output.rewards[team]
            if output.done and output.result is not None:
                base = self.event_rewards.terminal(output.result["winner"], team, base)
            reward = base + self.shaping_weight * events["shaping"] + event_reward
            if output.done and output.result is not None and disqualified(output.result, team):
                reward += self.penalty_loss_reward
                trajectory.penalty_loss += self.penalty_loss_reward
            if trajectory.rewards:
                trajectory.rewards[-1] += reward
            elif reward != 0.0:
                raise ValueError(f"{team} は行動を選ぶ前に報酬を受け取った: {reward}")
        if output.done:
            for trajectory in self.trajectories.values():
                trajectory.complete = True

    def record(
        self,
        team: str,
        obs: dict,
        privileged: dict,
        action: dict,
        log_prob: float,
        value: float,
        state=None,
    ):
        """学習中のモデルが行動を選んだステップを足す。報酬は次の出力で付く。

        Args:
            team: 陣営。
            obs: 観測。
            privileged: 特権情報。
            action: 行動(``motion``、``yaw``、``target``)。
            log_prob: 行動の log prob。
            value: 価値。
            state: このステップの観測の前の記憶 (2, 機体, memory_size)。記憶を持つときだけ渡す。
        """
        trajectory = self.trajectories[team]
        if state is not None and self.sequence is not None:
            length, burn_in = self.sequence
            if (len(trajectory) + burn_in) % length == 0:
                trajectory.states[len(trajectory)] = state
        trajectory.observations.append(obs)
        trajectory.privileged.append(privileged)
        trajectory.actions.append(action)
        trajectory.log_probs.append(log_prob)
        trajectory.values.append(value)
        trajectory.rewards.append(0.0)


class Learner:
    """学習中のモデルの推論。行動と、学習に使う log prob と価値を返す。

    Args:
        model: Critic を持つネットワーク。
        device: 推論に使うデバイス。
        cuda_graphs: forward を CUDA Graphs で記録して再生するか(graphed.py)。CUDA のときだけ効く。
        lock: 推論の間ずっと持つロック。別のスレッドが重みを書き換えるとき、推論の途中で重みが
            変わらないようにする(collector.py)。
    """

    def __init__(
        self,
        model: PolicyNetwork,
        device: torch.device | str,
        cuda_graphs: bool = False,
        lock: contextlib.AbstractContextManager | None = None,
    ):
        # train / eval は推論のたびには切り替えない(全モジュールを辿るので遅い)。collect の最初に
        # eval にし、ppo_update / value_warmup が train に戻す。このネットワークには dropout も
        # BatchNorm もないので出力はどちらでも同じだが、Transformer は eval のときだけ速い経路を使う
        self.model = model
        self.device = torch.device(device)
        self.lock = lock if lock is not None else contextlib.nullcontext()
        # 記憶を持つネットワークは、記憶の入出力をグラフに載せていないので通常の推論にする
        self.graphed = (
            GraphedForward(model, self.device)
            if cuda_graphs and self.device.type == "cuda" and model.memory_cell is None
            else None
        )
        # (ワーカー, 陣営) ごとの (試合, 記憶)。記憶を持つネットワークのときだけ使う
        self.memories: dict[Any, tuple[Any, torch.Tensor]] = {}

    @torch.no_grad()
    def act(
        self, observations: list[dict], privileged: list[dict], keys: list[tuple] | None = None
    ) -> list[dict[str, Any]]:
        """観測ごとに行動を選ぶ。

        Args:
            observations: TokenAgent の観測のリスト。
            privileged: 観測と同じ順の特権情報のリスト。
            keys: 観測と同じ順の ``(枠, 試合)``(``NeuralPolicy.act`` と同じ)。記憶を持つ
                ネットワークでは必須。

        Returns:
            観測と同じ順の辞書のリスト。``command``(ワーカーに送る行動)、``action``(記録する行動)、
            ``log_prob``、``value`` を持つ。記憶を持つネットワークでは、この観測の前の記憶
            ``state`` (2, 機体, memory_size) も持つ(学習の系列の始めの記憶に使う)。

        Raises:
            ValueError: 記憶を持つネットワークで keys を渡さなかった場合。
        """
        if not observations:
            return []
        with self.lock:
            return self._act(observations, privileged, keys)

    def _states(self, keys, count: int) -> torch.Tensor | None:
        if self.model.memory_cell is None:
            return None
        if keys is None or len(keys) != count:
            raise ValueError("記憶を持つネットワークには観測ごとの key が要る")
        zero = self.model.initial_state(1, self.device)[0]
        states = []
        for slot, episode in keys:
            stored = self.memories.get(slot)
            states.append(stored[1] if stored is not None and stored[0] == episode else zero)
        return torch.stack(states)

    def _act(self, observations, privileged, keys) -> list[dict[str, Any]]:
        state = self._states(keys, len(observations))
        if self.graphed is not None:
            obs, out = self.graphed(observations, privileged)
        else:
            obs = collate(observations, self.device)
            out = self.model(obs, stack_tree(privileged, self.device), state=state)
        action = apply_forced(sample(out), obs.get("forced"), out.yaw.shape[-1])
        states_in = None
        if out.state is not None:
            # 前の行動を持つネットワークでは、選んだ行動も次の時刻に持ち越す
            new_state = self.model.with_action(out.state, action)
            for (slot, episode), memory in zip(keys, new_state, strict=True):
                self.memories[slot] = (episode, memory)
            states_in = state.cpu().numpy()
        logp = log_prob(out, action, obs["fighter_valid"], obs.get("forced")).cpu().numpy()
        value = out.value.cpu().numpy()
        action = {k: v.cpu().numpy() for k, v in action.items()}
        return [
            {
                "command": {"motion": action["motion"][i], "target": action["target"][i]},
                "action": {k: v[i] for k, v in action.items()},
                "log_prob": float(logp[i]),
                "value": float(value[i]),
                **({"state": states_in[i]} if states_in is not None else {}),
            }
            for i in range(len(observations))
        ]


@dataclass
class Collected:
    """collect の結果。

    Attributes:
        trajectories: 最後まで終わった試合の、学習中のモデルの陣営ごとの記録。
        results: 試合ごとの結果。``side``(学習中のモデルの陣営)、``opponent``(相手の名前)、
            ``learner_teams`` を足したもの。
        failures: ワーカーが落ちてやり直した試合の数。
    """

    trajectories: list[Trajectory] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    failures: int = 0


def make_cards(
    opponents: list[Entrant | str], seed: int, learner_player: str = LEARNER_PLAYER
) -> list[dict[str, Any]]:
    """試合ごとの相手の指定から対戦カードを作る。学習中のモデルの陣営は試合ごとに入れ替える。

    Args:
        opponents: 試合ごとの相手。``"self"`` は自己対戦(両陣営とも学習中のモデル)。
        seed: 対戦カードの seed。
        learner_player: 学習中のモデルが使う player 名。

    Returns:
        対戦カードのリスト。``side``、``opponent``、``learner_teams`` を足したもの。
    """
    maker = MatchMaker(seed)
    cards = []
    for i, opponent in enumerate(opponents):
        side, other = TEAMS[i % 2], TEAMS[1 - i % 2]
        self_play = opponent == SELF_PLAY
        player = learner_player if self_play else opponent.player
        card = maker.make({side: learner_player, other: player})
        card["side"] = side
        card["opponent"] = SELF_PLAY if self_play else opponent.label
        card["learner_teams"] = sorted([side, other]) if self_play else [side]
        cards.append(card)
    return cards


def collect(
    env: VecEnv,
    learner: Learner,
    opponents: list[Entrant | str],
    seed: int,
    shaping_weight: float = 0.0,
    penalty_loss_reward: float = 0.0,
    sequence: tuple[int, int] | None = None,
    event_rewards: EventRewards | None = None,
    max_wait: float = 0.005,
    log=print,
    learner_player: str = LEARNER_PLAYER,
) -> Collected:
    """試合を最後まで回して、学習中のモデルの記録を集める。

    ワーカーが落ちた試合は、その試合の記録を捨てて同じカードでやり直す。

    Args:
        env: ワーカー。
        learner: 学習中のモデルの推論。
        opponents: 試合ごとの相手(``make_cards`` を参照)。
        seed: 対戦カードの seed。
        shaping_weight: 途中の報酬の重み。0のときはワーカーで途中の報酬を計算しない。
        penalty_loss_reward: 失格した陣営への追加の報酬(``MatchRecorder`` を参照)。
        sequence: 学習の系列の (長さ, burn-in)(``MatchRecorder`` を参照)。
        event_rewards: 撃墜・被撃墜への途中の報酬(``MatchRecorder`` を参照)。
        max_wait: 観測をまとめるとき、最初の1件が届いてから待つ秒数の上限。
        log: 途中経過を出す関数。
        learner_player: 学習中のモデルが使う player 名。

    Returns:
        集めた記録と試合の結果。

    Raises:
        RuntimeError: ワーカーの失敗が試合数を超えた場合。
    """
    entrants = {
        e.label: e for e in opponents if e != SELF_PLAY and getattr(e, "policy", None) is not None
    }
    learner.model.eval()
    # 記憶は (ワーカー, 陣営) と試合の番号で引く。試合の番号はこの関数の中で数え直すので、前の
    # 呼び出しの記憶を消しておく
    learner.memories.clear()
    for entrant in entrants.values():
        if hasattr(entrant.policy, "reset"):
            entrant.policy.reset()
    collected = Collected()
    pending = list(reversed(make_cards(opponents, seed, learner_player)))
    total = len(pending)
    running: dict[int, dict[str, Any]] = {}
    recorders: dict[int, MatchRecorder] = {}
    episodes: dict[int, int] = {}
    steps: dict[int, int] = {}

    def remote_of(card):
        teams = list(card["learner_teams"])
        if card["opponent"] in entrants:
            teams.append(TEAMS[1 - TEAMS.index(card["side"])])
        return sorted(teams)

    def start(index):
        card = pending.pop()
        running[index] = card
        recorders[index] = MatchRecorder(
            card["learner_teams"], shaping_weight, penalty_loss_reward, sequence, event_rewards
        )
        episodes[index] = episodes.get(index, -1) + 1
        steps[index] = 0
        env.reset(
            index, card, remote=remote_of(card), privileged=True, shaping=shaping_weight != 0.0
        )

    for index in range(min(env.num_workers, total)):
        start(index)
    while running:
        learner_requests, other_requests, privileged = [], [], {}
        for received in gather(env, env.num_workers, max_wait):
            index = received.index
            card = running[index]
            output = received.output
            if output is None:
                running.pop(index)
                collected.failures += 1
                log(f"ワーカー {index} が失敗した。やり直す:\n{received.error}")
                if collected.failures > total:
                    raise RuntimeError("失敗が多すぎる")
                pending.append(card)
            else:
                recorders[index].receive(output)
                if not output.done:
                    for request in requests_of(received, episodes[index], steps[index], team_of):
                        if request.team in card["learner_teams"]:
                            learner_requests.append(request)
                            privileged[(index, request.agent)] = output.privileged[request.team]
                        else:
                            other_requests.append(request)
                    continue
                running.pop(index)
                collected.trajectories += recorders.pop(index).trajectories.values()
                collected.results.append(
                    dict(
                        output.result,
                        side=card["side"],
                        opponent=card["opponent"],
                        learner_teams=card["learner_teams"],
                    )
                )
                log(_format(collected.results[-1], len(collected.results), total))
            if pending:
                start(index)

        responses = respond(
            lambda r: entrants[running[r.worker]["opponent"]].policy, other_requests
        )
        outputs = learner.act(
            [r.obs for r in learner_requests],
            [privileged[(r.worker, r.agent)] for r in learner_requests],
            [((r.worker, r.team), episodes[r.worker]) for r in learner_requests],
        )
        for request, out in zip(learner_requests, outputs, strict=True):
            recorders[request.worker].record(
                request.team,
                request.obs,
                privileged[(request.worker, request.agent)],
                out["action"],
                out["log_prob"],
                out["value"],
                out.get("state"),
            )
            episode, step, actions = responses.setdefault(
                request.worker, (request.episode, request.step, {})
            )
            if (episode, step) != (request.episode, request.step):
                raise RuntimeError(
                    f"ワーカー {request.worker} の観測が別の試合・ステップに分かれた"
                )
            actions[request.agent] = out["command"]
        send_responses(env, responses, episodes, steps)
    return collected


def _format(result: dict[str, Any], done: int, total: int) -> str:
    side = result["side"]
    return (
        f"[{done}/{total}] vs {result['opponent']} {side}: {result['scores'][side]:.3f} "
        f"{result['end_reason']} {result['elapsed']:.0f}s"
    )
