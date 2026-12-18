"""PPO の損失。"""

from dataclasses import dataclass

import torch
from torch import nn

from ...models.network import PolicyOutput, entropy, log_prob
from .buffer import Batch


@dataclass
class LossConfig:
    """損失の係数。

    Attributes:
        clip: 確率の比をクリップする幅。
        value_weight: 価値の損失の係数。
        entropy_weight: entropy の係数(大きいほど探索を残す)。
        reference_weight: 初期パラメータ(BC の後)からの距離の2乗の係数。
        normalize_advantage: ミニバッチの中でアドバンテージを正規化するか。
    """

    clip: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.0
    reference_weight: float = 0.0
    normalize_advantage: bool = True


def policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """クリップした方策の損失。

    Args:
        new_log_probs: (N,) の今のパラメータでの log prob。
        old_log_probs: (N,) の行動を選んだときの log prob。
        advantages: (N,) のアドバンテージ。
        clip: 確率の比をクリップする幅。

    Returns:
        損失と、指標(``approx_kl``、``clip_fraction``)。
    """
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip, 1.0 + clip) * advantages
    loss = -torch.min(unclipped, clipped).mean()
    with torch.no_grad():
        # (ratio - 1) - log ratio は KL(old || new) の非負の推定量
        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
        clip_fraction = ((ratio - 1.0).abs() > clip).float().mean().item()
    return loss, {"approx_kl": approx_kl, "clip_fraction": clip_fraction}


def reference_penalty(model: nn.Module, reference: dict[str, torch.Tensor]) -> torch.Tensor:
    """初期パラメータからの距離の2乗の和。

    Args:
        model: 学習中のネットワーク。
        reference: パラメータ名ごとの初期値。ここにないパラメータ(Critic など)は対象外。

    Returns:
        スカラーの罰。
    """
    terms = [
        (param - reference[name]).pow(2).sum()
        for name, param in model.named_parameters()
        if name in reference
    ]
    if not terms:
        return torch.zeros((), device=next(model.parameters()).device)
    return torch.stack(terms).sum()


def ppo_loss(
    model: nn.Module,
    batch: Batch,
    config: LossConfig,
    reference: dict[str, torch.Tensor] | None = None,
    state: torch.Tensor | None = None,
    sequence_length: int | None = None,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """ミニバッチの PPO の損失(方策 + 価値 + entropy + 初期パラメータへの罰)。

    Args:
        model: 学習中のネットワーク(Critic を持つこと)。
        batch: ミニバッチ。
        config: 損失の係数。
        reference: 初期パラメータ。None なら罰を付けない。
        state: 系列の頭の記憶(記憶を持つネットワークを系列で学習するとき)。
        sequence_length: 系列の長さ。None なら各ステップを独立に扱う。
        mask: (N,) の bool。損失に入れるステップ(系列の burn-in と埋めた分を除く)。None なら全部。

    Returns:
        損失と指標。
    """
    out = model(
        batch.obs,
        batch.privileged,
        state=state,
        sequence_length=sequence_length,
        actions=batch.actions,
    )
    if mask is not None:
        # 損失に入れるステップだけを残す(burn-in は記憶を作り直すためだけに流した)
        keep = mask.nonzero(as_tuple=True)[0]
        out = PolicyOutput(
            yaw=out.yaw[keep], accel=out.accel[keep], target=out.target[keep], value=out.value[keep]
        )
        batch = batch.index(keep)
    fighter_valid = batch.obs["fighter_valid"]
    advantages = batch.advantages
    if config.normalize_advantage and len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    forced = batch.obs.get("forced")
    new_log_probs = log_prob(out, batch.actions, fighter_valid, forced)
    loss_pi, metrics = policy_loss(new_log_probs, batch.old_log_probs, advantages, config.clip)
    loss_v = (out.value - batch.returns).pow(2).mean()
    ent = entropy(out, fighter_valid, forced).mean()
    loss = loss_pi + config.value_weight * loss_v - config.entropy_weight * ent
    penalty = torch.zeros((), device=loss.device)
    if reference is not None and config.reference_weight > 0:
        penalty = reference_penalty(model, reference)
        loss = loss + config.reference_weight * penalty
    metrics.update(
        loss=loss.item(),
        policy_loss=loss_pi.item(),
        value_loss=loss_v.item(),
        entropy=ent.item(),
        reference_penalty=penalty.item(),
    )
    return loss, metrics
