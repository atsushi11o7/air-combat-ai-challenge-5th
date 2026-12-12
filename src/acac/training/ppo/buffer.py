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
        shaping: 試合を通した途中の報酬の合計(重みを掛ける前。ログ用)。
        shaping_terms: ``shaping`` の報酬のモデルごとの内訳(ログ用)。
        penalty_loss: 失格への追加の報酬(ログ用)。これがあると両陣営の報酬の和が0でなくなるので、
            公式の得点とは別に残す。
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
    shaping: float = 0.0
    shaping_terms: dict[str, float] = field(default_factory=dict)
    penalty_loss: float = 0.0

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
    """

    obs: dict
    privileged: dict
    actions: dict
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor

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
) -> tuple[Batch, int]:
    """最後まで終わった軌跡だけを、アドバンテージを付けて1つのバッチにまとめる。

    途中で終わった軌跡(ワーカーが落ちた試合)は、最後の報酬(試合の得点)がないので捨てる。

    Args:
        trajectories: 軌跡のリスト。
        gamma: 割引率。
        lam: GAE の λ。
        device: テンソルを置くデバイス。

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
    return batch, len(trajectories) - len(kept)
