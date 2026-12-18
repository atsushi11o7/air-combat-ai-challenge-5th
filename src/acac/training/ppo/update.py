"""PPO の更新と、価値関数のウォームアップ。"""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn

from .buffer import Batch
from .losses import LossConfig, ppo_loss


@dataclass
class UpdateConfig:
    """1回の更新の進め方。

    Attributes:
        epochs: 同じバッチを使い回す回数。
        minibatch_size: ミニバッチの大きさ。
        grad_clip: 勾配のノルムの上限。
    """

    epochs: int = 4
    minibatch_size: int = 1024
    grad_clip: float = 1.0


def _minibatches(size: int, minibatch_size: int, generator: torch.Generator | None, device):
    order = torch.randperm(size, generator=generator).to(device)
    return order.split(minibatch_size)


def _ppo_minibatches(batch: Batch, minibatch_size: int, generator: torch.Generator | None):
    """ミニバッチと、ppo_loss に渡す系列の引数を順に返す。

    記憶を持つネットワークの系列があれば系列ごとに混ぜ、1つのミニバッチのステップ数(burn-in と
    埋めた分を含む)を minibatch_size 程度に揃える。
    """
    device = batch.returns.device
    sequences = batch.sequences
    if sequences is None:
        for indices in _minibatches(len(batch), minibatch_size, generator, device):
            yield batch.index(indices), {}
        return
    width = sequences.index.shape[1]
    for chosen in _minibatches(len(sequences), max(1, minibatch_size // width), generator, device):
        yield (
            batch.index(sequences.index[chosen].reshape(-1)),
            {
                "state": sequences.state[chosen],
                "sequence_length": width,
                "mask": sequences.loss_mask[chosen].reshape(-1),
            },
        )


def _mean(history: dict[str, list[float]]) -> dict[str, float]:
    return {k: sum(v) / len(v) for k, v in history.items()}


def ppo_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Batch,
    loss_config: LossConfig,
    update_config: UpdateConfig,
    reference: dict[str, torch.Tensor] | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """バッチを数エポック × ミニバッチで使って、方策と価値を更新する。

    Args:
        model: 学習中のネットワーク。
        optimizer: model の全パラメータの optimizer。
        batch: 1回の rollout をまとめたバッチ。
        loss_config: 損失の係数。
        update_config: 更新の進め方。
        reference: 初期パラメータ。None なら罰を付けない。
        generator: ミニバッチの並びの乱数。

    Returns:
        指標のミニバッチ平均。
    """
    model.train()
    history = defaultdict(list)
    for _ in range(update_config.epochs):
        for mini, extra in _ppo_minibatches(batch, update_config.minibatch_size, generator):
            loss, metrics = ppo_loss(model, mini, loss_config, reference, **extra)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            metrics["grad_norm"] = nn.utils.clip_grad_norm_(
                model.parameters(), update_config.grad_clip
            ).item()
            optimizer.step()
            for k, v in metrics.items():
                history[k].append(v)
    return _mean(history)


def value_warmup(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Batch,
    update_config: UpdateConfig,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """方策を変えずに、価値だけを学習する。

    BC の直後は Critic が初期値のままで、アドバンテージが意味を持たない。価値の損失の勾配が
    Actor と共有の State Encoder に流れないよう、価値の側の入力を切り離す。optimizer は
    network.value_parameters で作ったもの(Critic だけ)を渡す。

    Args:
        model: 学習中のネットワーク。
        optimizer: Critic のパラメータだけの optimizer。
        batch: 1回の rollout をまとめたバッチ。
        update_config: 更新の進め方。
        generator: ミニバッチの並びの乱数。

    Returns:
        指標(``value_loss``)のミニバッチ平均。
    """
    model.train()
    history = defaultdict(list)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    device = batch.returns.device
    for _ in range(update_config.epochs):
        for indices in _minibatches(len(batch), update_config.minibatch_size, generator, device):
            mini = batch.index(indices)
            out = model(mini.obs, mini.privileged, detach_value_input=True)
            loss = (out.value - mini.returns).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            # Actor 側のパラメータの勾配は使わないが、次の ppo_update に残さないよう消しておく
            model.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, update_config.grad_clip)
            optimizer.step()
            history["value_loss"].append(loss.item())
    return _mean(history)
