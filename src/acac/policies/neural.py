"""学習したネットワークで、TokenAgent の観測から行動を決める。

観測のリストを受け取って行動のリストを返すだけで、試合の割り当てや集計は呼び出し側が持つ。
"""

from pathlib import Path

import torch

from ..models.network import ModelConfig, PolicyNetwork, collate, sample


class NeuralPolicy:
    """ネットワークの推論。

    Args:
        model: ネットワーク。
        device: 推論に使うデバイス。
        deterministic: True なら代表値(旋回率・加減速は分布の平均、射撃目標は最大の logit)、
            False なら分布からサンプルする。

    Attributes:
        mode: 行動の選び方。``"deterministic"`` か ``"sample"``。
    """

    def __init__(self, model: PolicyNetwork, device="cpu", deterministic: bool = False):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.deterministic = deterministic
        self.mode = "deterministic" if deterministic else "sample"

    @classmethod
    def load(cls, path: Path, device="cpu", deterministic: bool = False) -> "NeuralPolicy":
        """チェックポイント(``training.bc.train`` の形式)から作る。

        Args:
            path: チェックポイントのパス。
            device: 推論に使うデバイス。
            deterministic: 行動の選び方。

        Returns:
            読み込んだ推論。
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = PolicyNetwork(ModelConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["state_dict"])
        return cls(model, device, deterministic)

    @torch.no_grad()
    def act(self, observations: list[dict]) -> list[dict]:
        """観測ごとに行動を決める。

        Args:
            observations: TokenAgent の観測のリスト。

        Returns:
            観測と同じ順の行動のリスト。行動は ``motion`` (機体, 2) と ``target`` (機体,)。
        """
        if not observations:
            return []
        out = self.model(collate(observations, self.device))
        action = sample(out, self.deterministic)
        motion = action["motion"].float().cpu().numpy()
        target = action["target"].cpu().numpy()
        return [{"motion": motion[i], "target": target[i]} for i in range(len(observations))]
