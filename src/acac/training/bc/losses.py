"""BC の損失と指標。

- 旋回率: ラベルを最も近い選択肢に丸め、交差エントロピーを取る
- 加減速: 教師(BenchMark)は常に最大スロットルで、ラベルに情報がない。ラベルの代わりに、
  こちらで決めた目標の Beta 分布との KL(目標 || 出力)を取る。出力が目標より狭くなるのを強く罰する向き
- 射撃目標: 合法 mask をかけた logit の交差エントロピー。撃った場面には ``fire_weight`` を掛けられる

撃墜された機体や、TokenAgent では出せない射撃は、ラベルの有効 mask で除く。
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Beta, kl_divergence

from ...models.network import PolicyOutput, yaw_index, yaw_values


@dataclass
class LossConfig:
    """損失の設定。

    Attributes:
        accel_target: 加減速の目標の Beta 分布の (α, β)(0〜1 の値で)。
        accel_weight: 加減速の KL の重み。
        target_weight: 射撃目標の交差エントロピーの重み。
        fire_weight: 撃った場面(ラベルが「撃たない」以外)の重み。
    """

    accel_target: tuple[float, float] = (3.0, 1.2)
    accel_weight: float = 1.0
    target_weight: float = 1.0
    fire_weight: float = 1.0


def _masked_mean(values: torch.Tensor, mask: torch.Tensor, weight=None) -> torch.Tensor:
    mask = mask.to(values.dtype)
    if weight is not None:
        mask = mask * weight
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def bc_loss(out: PolicyOutput, labels: dict, config: LossConfig) -> tuple[torch.Tensor, dict]:
    """BC の損失を求める。

    Args:
        out: ネットワークの出力。
        labels: ``motion`` (B, 機体, 2)、``motion_valid`` (B, 機体)、``target`` (B, 機体)、
            ``target_valid`` (B, 機体)。
        config: 損失の設定。

    Returns:
        (損失, 項ごとの値)。項ごとの値は記録用で、勾配を持たない。
    """
    motion_valid = labels["motion_valid"]
    yaw = yaw_index(labels["motion"][..., 0], out.yaw.shape[-1])
    yaw_log_probs = torch.log_softmax(out.yaw, dim=-1)
    yaw_nll = _masked_mean(-yaw_log_probs.gather(-1, yaw.unsqueeze(-1)).squeeze(-1), motion_valid)

    accel_dist = Beta(out.accel[..., 0], out.accel[..., 1])
    a, b = config.accel_target
    target_dist = Beta(
        torch.full_like(accel_dist.concentration1, a), torch.full_like(accel_dist.concentration0, b)
    )
    accel_kl = _masked_mean(kl_divergence(target_dist, accel_dist), motion_valid)

    target_valid = labels["target_valid"]
    log_probs = torch.log_softmax(out.target, dim=-1)
    nll = -log_probs.gather(-1, labels["target"].unsqueeze(-1)).squeeze(-1)
    fired = labels["target"] > 0
    weight = torch.where(fired, config.fire_weight, 1.0).to(nll.dtype)
    target_ce = _masked_mean(nll, target_valid, weight)

    loss = yaw_nll + config.accel_weight * accel_kl + config.target_weight * target_ce
    terms = {"yaw_nll": yaw_nll, "accel_kl": accel_kl, "target_ce": target_ce, "loss": loss}
    return loss, {k: float(v.detach()) for k, v in terms.items()}


class Metrics:
    """検証用データの指標を、バッチをまたいで集計する。

    Args:
        config: 損失の設定(加減速の目標の分布を使う)。
    """

    def __init__(self, config: LossConfig):
        self.config = config
        self.sums: dict[str, float] = {}
        self.counts: dict[str, float] = {}
        self.accel_kl: list[torch.Tensor] = []
        self.fire = {"tp": 0, "fp": 0, "fn": 0, "correct": 0, "choices": 0}

    def _add(self, name: str, values: torch.Tensor, mask: torch.Tensor):
        self.sums[name] = self.sums.get(name, 0.0) + float((values * mask).sum())
        self.counts[name] = self.counts.get(name, 0.0) + float(mask.sum())

    @torch.no_grad()
    def update(self, out: PolicyOutput, labels: dict, legal_target: torch.Tensor):
        """1バッチ分を足す。

        Args:
            out: ネットワークの出力。
            labels: ``bc_loss`` と同じラベル。
            legal_target: (B, 機体, 射撃目標) の合法 mask。
        """
        valid = labels["motion_valid"].float()
        bins = out.yaw.shape[-1]
        values = yaw_values(bins, out.yaw.device)
        label = labels["motion"][..., 0]
        truth = yaw_index(label, bins)
        best = out.yaw.argmax(-1)
        # 丸める前の元のラベルとの誤差と、選択肢が一致した割合
        self._add("yaw_mae", (values[best] - label).abs(), valid)
        self._add("yaw_accuracy", (best == truth).float(), valid)
        # 分布の形を教師と比べる: 抽選した旋回率が「左右いっぱい」「まっすぐ」になる割合
        drawn = torch.distributions.Categorical(logits=out.yaw).sample()
        center = (bins - 1) // 2
        self._add("yaw_edge", ((drawn == 0) | (drawn == bins - 1)).float(), valid)
        self._add("yaw_center", (drawn == center).float(), valid)
        self._add("yaw_edge_label", ((truth == 0) | (truth == bins - 1)).float(), valid)
        self._add("yaw_center_label", (truth == center).float(), valid)

        accel = Beta(out.accel[..., 0], out.accel[..., 1])
        a, b = self.config.accel_target
        target = Beta(
            torch.full_like(accel.concentration1, a), torch.full_like(accel.concentration0, b)
        )
        self._add("accel_mean", accel.mean * 2.0 - 1.0, valid)
        # 指令が負(減速)になる確率。Beta の累積分布は torch にないので、標本で見積もる
        samples = accel.sample((32,))
        self._add("accel_negative", (samples < 0.5).float().mean(0), valid)
        self._add("accel_concentration", accel.concentration1 + accel.concentration0, valid)
        self.accel_kl.append(kl_divergence(target, accel)[labels["motion_valid"]].cpu())

        target_valid = labels["target_valid"]
        prediction = out.target.argmax(-1)
        # 撃てた場面(選択肢が2つ以上)だけで見る。撃てない場面は「撃たない」しか選べない
        choice = target_valid & (legal_target.sum(-1) > 1)
        truth = labels["target"]
        self.fire["choices"] += int(choice.sum())
        self.fire["correct"] += int((choice & (prediction == truth)).sum())
        self.fire["tp"] += int((choice & (prediction > 0) & (truth > 0)).sum())
        self.fire["fp"] += int((choice & (prediction > 0) & (truth == 0)).sum())
        self.fire["fn"] += int((choice & (prediction == 0) & (truth > 0)).sum())

    def result(self) -> dict[str, float]:
        """集計した指標を返す。

        Returns:
            指標の名前と値。
        """
        result = {k: self.sums[k] / max(self.counts[k], 1.0) for k in self.sums}
        if self.accel_kl:
            kl = torch.cat(self.accel_kl).numpy()
            # 平均が範囲内でも、入力によって分布が極端に狭いことがあるので、分位点も見る
            result["accel_kl_median"] = float(np.median(kl))
            result["accel_kl_p95"] = float(np.quantile(kl, 0.95))
        f = self.fire
        result["target_accuracy"] = f["correct"] / max(f["choices"], 1)
        result["fire_precision"] = f["tp"] / max(f["tp"] + f["fp"], 1)
        result["fire_recall"] = f["tp"] / max(f["tp"] + f["fn"], 1)
        return result
