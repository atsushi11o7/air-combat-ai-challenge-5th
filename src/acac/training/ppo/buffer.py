"""rollout の記録と、学習用のバッチへのまとめ方。"""

from dataclasses import dataclass, field

import numpy as np
import torch

from ...models.network import collate, to_device
from .gae import gae


@dataclass
class Trajectory:
    """1試合・1陣営の記録。1ステップは陣営の1回の判断。

    Attributes:
        observations: 各ステップの観測(TokenAgent.makeObs の形)。
        privileged: 各ステップの特権情報。``tokens`` と ``masks`` を持ち、それぞれ種類ごとの
            (枠, 特徴量) と (枠,) の配列。
        actions: 各ステップの行動。``motion`` (機体, 2)、``yaw`` (機体,)、``target`` (機体,)。
        log_probs: 各ステップの、行動を選んだときの log prob。
        values: 各ステップの、行動を選んだときの価値。
        rewards: 各ステップの行動から次の観測までの報酬。
        complete: 試合が最後まで終わったか。ワーカーが落ちた試合などは False のまま。
        kills: 試合を通して撃墜した敵の戦闘機の数(ログ用)。
        losses: 試合を通して撃墜された自陣営の戦闘機の数(ログ用)。
        guard_kills: ``kills`` のうち、自陣営の護衛対象機の近くでの撃墜の数(ログ用)。
        event_reward: 試合を通した撃墜・被撃墜への途中の報酬の合計(ログ用)。
        shaping: 試合を通した途中の報酬の合計(重みを掛ける前。ログ用)。
        shaping_terms: ``shaping`` の報酬のモデルごとの内訳(ログ用)。
        penalty_loss: 失格への追加の報酬(ログ用)。これがあると両陣営の報酬の和が0でなくなるので、
            公式の得点とは別に残す。
        states: ステップの番号から、そのステップの観測の前の記憶 (2, 機体, memory_size) への対応。
            記憶を持つネットワークで、学習の系列の頭になるステップだけ残す。
    """

    observations: list[dict] = field(default_factory=list)
    privileged: list[dict] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    complete: bool = False
    kills: int = 0
    losses: int = 0
    guard_kills: int = 0
    event_reward: float = 0.0
    shaping: float = 0.0
    shaping_terms: dict[str, float] = field(default_factory=dict)
    penalty_loss: float = 0.0
    states: dict[int, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.rewards)


@dataclass
class Batch:
    """学習用にまとめた記録。各テンソルの先頭の次元がステップ。

    Attributes:
        obs: collate した観測。
        privileged: 特権情報(``tokens`` と ``masks``)。
        actions: 行動(``motion``、``yaw``、``target``)。
        old_log_probs: (N,) の、行動を選んだときの log prob。
        old_values: (N,) の、行動を選んだときの価値。
        advantages: (N,) のアドバンテージ。
        returns: (N,) の価値の目標。
        sequences: 記憶を持つネットワークの学習の系列。None なら各ステップを独立に扱う。
    """

    obs: dict
    privileged: dict
    actions: dict
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    sequences: "Sequences | None" = None

    def __len__(self) -> int:
        return len(self.returns)

    def index(self, indices: torch.Tensor) -> "Batch":
        """一部のステップを取り出す。

        Args:
            indices: (M,) の番号。

        Returns:
            取り出したステップの Batch。
        """
        return Batch(
            obs=_map(self.obs, lambda x: x[indices]),
            privileged=_map(self.privileged, lambda x: x[indices]),
            actions=_map(self.actions, lambda x: x[indices]),
            old_log_probs=self.old_log_probs[indices],
            old_values=self.old_values[indices],
            advantages=self.advantages[indices],
            returns=self.returns[indices],
        )


@dataclass
class Sequences:
    """記憶を持つネットワークの学習に使う、軌跡を区切った系列。

    軌跡を ``length`` ステップずつに区切り、各系列の前に burn-in のステップを足す。burn-in は
    記憶を作り直すためだけに流し、損失には入れない。系列の頭の記憶は収集のときのもの。

    Attributes:
        index: (系列, 幅) の、Batch のステップの番号。幅は burn-in + length。足りない分は
            その系列の最後のステップで埋める。
        loss_mask: (系列, 幅) の bool。損失に入れるステップ(burn-in と埋めた分は False)。
        state: (系列, 2, 機体, memory_size)。系列の頭(burn-in の始め)の記憶。
    """

    index: torch.Tensor
    loss_mask: torch.Tensor
    state: torch.Tensor

    def __len__(self) -> int:
        return len(self.index)


def make_sequences(
    trajectories: list[Trajectory],
    length: int,
    burn_in: int,
    memory_shape: tuple[int, ...],
    device: torch.device | str = "cpu",
) -> Sequences:
    """軌跡を系列に区切る。軌跡は Batch と同じ順に、ステップを連続して並べたものとする。

    Args:
        trajectories: Batch に入れた軌跡(この順にステップが並ぶ)。
        length: 系列で損失に入れるステップ数。
        burn_in: 系列の前に足すステップ数。
        memory_shape: 記憶の形 (2, 機体, memory_size)。軌跡の始めはゼロ。
        device: テンソルを置くデバイス。

    Returns:
        系列。

    Raises:
        ValueError: 系列の頭の記憶が軌跡に残っていない場合。
    """
    width = burn_in + length
    indices, masks, states = [], [], []
    offset = 0
    zero = np.zeros(memory_shape, dtype=np.float32)
    for t in trajectories:
        n = len(t)
        for start in range(0, n, length):
            end = min(start + length, n)
            head = max(0, start - burn_in)
            if head == 0:
                state = zero
            elif head in t.states:
                state = t.states[head]
            else:
                raise ValueError(f"ステップ {head} の記憶が残っていない")
            steps = np.arange(head, end)
            mask = steps >= start
            pad = width - len(steps)
            steps = np.concatenate([steps, np.full(pad, end - 1)])
            mask = np.concatenate([mask, np.zeros(pad, dtype=bool)])
            indices.append(steps + offset)
            masks.append(mask)
            states.append(state)
        offset += n
    return Sequences(
        index=torch.as_tensor(np.stack(indices), dtype=torch.long, device=device),
        loss_mask=torch.as_tensor(np.stack(masks), device=device),
        state=torch.as_tensor(np.stack(states), dtype=torch.float32, device=device),
    )


def _map(tree, fn):
    if isinstance(tree, dict):
        return {k: _map(v, fn) for k, v in tree.items()}
    return fn(tree)


def stack_tree(items: list, device="cpu") -> dict | torch.Tensor:
    """同じ構造の辞書(葉は numpy 配列)のリストを、先頭にバッチの次元を付けたテンソルの辞書にする。"""

    def stack(nodes):
        if isinstance(nodes[0], dict):
            return {k: stack([n[k] for n in nodes]) for k in nodes[0]}
        return np.stack(nodes)

    return to_device(stack(items), device)


def build_batch(
    trajectories: list[Trajectory],
    gamma: float,
    lam: float,
    device: torch.device | str = "cpu",
    sequence: tuple[int, int] | None = None,
    memory_shape: tuple[int, ...] | None = None,
) -> tuple[Batch, int]:
    """最後まで終わった軌跡だけを、アドバンテージを付けて1つのバッチにまとめる。

    途中で終わった軌跡(ワーカーが落ちた試合)は、最後の報酬(試合の得点)がないので捨てる。

    Args:
        trajectories: 軌跡のリスト。
        gamma: 割引率。
        lam: GAE の λ。
        device: テンソルを置くデバイス。
        sequence: 記憶を持つネットワークの学習の系列の (長さ, burn-in)。None なら系列を作らない。
        memory_shape: 記憶の形 (2, 機体, memory_size)。sequence を指定するときに要る。

    Returns:
        バッチと、捨てた軌跡の数。

    Raises:
        ValueError: 使える軌跡が1本もない場合。
    """
    kept = [t for t in trajectories if t.complete and len(t) > 0]
    if not kept:
        raise ValueError("最後まで終わった軌跡がない")
    advantages, returns = [], []
    for t in kept:
        a, r = gae(np.array(t.rewards), np.array(t.values), gamma, lam)
        advantages.append(a)
        returns.append(r)

    def flat(name):
        return [x for t in kept for x in getattr(t, name)]

    def vector(arrays):
        return torch.as_tensor(np.concatenate(arrays), dtype=torch.float32, device=device)

    batch = Batch(
        obs=collate(flat("observations"), device),
        privileged=stack_tree(flat("privileged"), device),
        actions=stack_tree(flat("actions"), device),
        old_log_probs=vector([np.array(t.log_probs) for t in kept]),
        old_values=vector([np.array(t.values) for t in kept]),
        advantages=vector(advantages),
        returns=vector(returns),
    )
    if sequence is not None:
        batch.sequences = make_sequences(kept, *sequence, memory_shape, device)
    return batch, len(trajectories) - len(kept)
