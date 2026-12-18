"""ワーカーから届いた観測をまとめて推論し、行動を送り返す。

評価(arena)と PPO の rollout で共有する。推論そのものは ``act(observations) -> actions`` を持つ
Policy に任せ、ここでは「どの観測がどのワーカーのどの試合・ステップのものか」を保持する。
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .vec_env import Received, VecEnv


@dataclass(frozen=True)
class Request:
    """推論を待っている観測1つ。

    Attributes:
        worker: ワーカーの番号。
        episode: そのワーカーで何試合目か(ワーカーごとに数える)。
        step: その試合で何回目の観測か(reset の直後が0)。
        agent: Agent の名前。
        team: Agent の陣営。
        obs: 観測。
    """

    worker: int
    episode: int
    step: int
    agent: str
    team: str
    obs: Any


def gather(env: VecEnv, max_batch: int, max_wait: float) -> list[Received]:
    """届いた結果を集める。

    最初の1件は届くまで待ち、そこから ``max_wait`` 秒の間に届いた分を足す。件数が ``max_batch``
    に達したら待たずに返す。全ワーカーが揃うのは待たない(試合の終了や reset が重なったときに、
    準備のできたワーカーまで止まるため)。

    Args:
        env: ワーカー。
        max_batch: 集める件数(ワーカー数)の上限。
        max_wait: 最初の1件が届いてから待つ秒数の上限。

    Returns:
        届いた結果。何も待っていなければ空。
    """
    received = env.receive()
    deadline = time.monotonic() + max_wait
    while received and len(received) < max_batch:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        more = env.receive(timeout=remaining)
        if not more:
            break
        received.extend(more)
    return received


def respond(
    policy_of: Callable[[Request], Any], requests: list[Request]
) -> dict[int, tuple[int, int, dict[str, Any]]]:
    """観測をまとめて推論し、ワーカーごとの行動にする。

    同じ Policy の観測は1回の推論にまとめる。

    Args:
        policy_of: Request を動かす Policy(``act`` を持つもの)を返す関数。
        requests: 推論を待っている観測。

    Returns:
        ワーカーの番号ごとの (試合, ステップ, Agent ごとの行動)。送る前に、ワーカーの今の試合・
        ステップと一致するか呼び出し側で確かめる。

    Raises:
        ValueError: 1つのワーカーの観測が、違う試合やステップに分かれている場合。
    """
    groups: dict[int, tuple[Any, list[Request]]] = {}
    for request in requests:
        policy = policy_of(request)
        groups.setdefault(id(policy), (policy, []))[1].append(request)
    responses: dict[int, tuple[int, int, dict[str, Any]]] = {}
    for policy, group in groups.values():
        # 記憶を持つ Policy は、ワーカーと Agent ごとに試合の中で記憶を持ち回る
        actions = policy.act(
            [r.obs for r in group], [((r.worker, r.agent), r.episode) for r in group]
        )
        for request, action in zip(group, actions, strict=True):
            episode, step, agents = responses.setdefault(
                request.worker, (request.episode, request.step, {})
            )
            if (episode, step) != (request.episode, request.step):
                raise ValueError(
                    f"ワーカー {request.worker} の観測が別の試合・ステップに分かれている: "
                    f"{(episode, step)} と {(request.episode, request.step)}"
                )
            agents[request.agent] = action
    return responses


def requests_of(
    received: Received, episode: int, step: int, team_of: Callable[[str], str]
) -> list[Request]:
    """届いた結果の観測を Request にする。

    Args:
        received: ワーカーから届いた結果(成功したもの)。
        episode: そのワーカーの今の試合。
        step: その試合での観測の回数。
        team_of: Agent の名前から陣営を返す関数。

    Returns:
        Agent ごとの Request。
    """
    return [
        Request(received.index, episode, step, agent, team_of(agent), obs)
        for agent, obs in received.output.obs.items()
    ]


def send_responses(
    env: VecEnv,
    responses: dict[int, tuple[int, int, dict[str, Any]]],
    episodes: dict[int, int],
    steps: dict[int, int],
) -> None:
    """応答の試合とステップを照合してから送信する。"""
    for index, (episode, step, actions) in responses.items():
        if (episode, step) != (episodes[index], steps[index]):
            raise RuntimeError(f"ワーカー {index} に古い行動を送ろうとした")
        env.step(index, actions)
        steps[index] += 1
