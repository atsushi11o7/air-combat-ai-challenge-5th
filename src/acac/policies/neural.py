"""学習したネットワークで、TokenAgent の観測から行動を決める。

観測のリストを受け取って行動のリストを返すだけで、試合の割り当てや集計は呼び出し側が持つ。
記憶を持つネットワークでは、観測ごとの key ``(枠, 試合)`` ごとに記憶を持ち回る。枠は記憶を置く場所
(ワーカーと Agent など)で、同じ枠に別の試合の観測が来たら記憶ゼロからやり直す(古い試合の記憶が
たまり続けないように、記憶は枠ごとに1つだけ持つ)。
"""

from collections.abc import Hashable
from pathlib import Path

import torch

from ..models.network import ModelConfig, PolicyNetwork, apply_forced, collate, sample


class NeuralPolicy:
    """ネットワークの推論。

    Args:
        model: ネットワーク。
        device: 推論に使うデバイス。
        deterministic: True なら代表値(旋回率・加減速は分布の平均、射撃目標は最大の logit)、
            False なら分布からサンプルする。

    Attributes:
        mode: 行動の選び方。``"deterministic"`` か ``"sample"``。
        memories: 枠ごとの (試合, 記憶 (2, 機体, memory_size))。記憶を持つネットワークのときだけ使う。
    """

    def __init__(self, model: PolicyNetwork, device="cpu", deterministic: bool = False):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.deterministic = deterministic
        self.mode = "deterministic" if deterministic else "sample"
        self.memories: dict[Hashable, tuple[Hashable, torch.Tensor]] = {}

    def reset(self):
        """全部の記憶を消す(試合の始め)。"""
        self.memories.clear()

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
    def act(
        self, observations: list[dict], keys: list[tuple[Hashable, Hashable]] | None = None
    ) -> list[dict]:
        """観測ごとに行動を決める。

        Args:
            observations: TokenAgent の観測のリスト。
            keys: 観測と同じ順の ``(枠, 試合)``。枠に記憶がないか、記憶が別の試合のものなら、
                記憶ゼロから始める。記憶を持つネットワークでは必須。

        Returns:
            観測と同じ順の行動のリスト。行動は ``motion`` (機体, 2) と ``target`` (機体,)。

        Raises:
            ValueError: 記憶を持つネットワークで keys を渡さなかった場合。
        """
        if not observations:
            return []
        state = None
        if self.model.memory_cell is not None:
            if keys is None or len(keys) != len(observations):
                raise ValueError("記憶を持つネットワークには観測ごとの key が要る")
            zero = self.model.initial_state(1, self.device)[0]
            memories = []
            for slot, episode in keys:
                stored = self.memories.get(slot)
                memories.append(stored[1] if stored is not None and stored[0] == episode else zero)
            state = torch.stack(memories)
        obs = collate(observations, self.device)
        out = self.model(obs, state=state)
        action = sample(out, self.deterministic)
        action = apply_forced(action, obs.get("forced"), out.yaw.shape[-1])
        if out.state is not None:
            # 前の行動を持つネットワークでは、選んだ行動も次の時刻に持ち越す
            new_state = self.model.with_action(out.state, action)
            for (slot, episode), memory in zip(keys, new_state, strict=True):
                self.memories[slot] = (episode, memory)
        motion = action["motion"].float().cpu().numpy()
        target = action["target"].cpu().numpy()
        return [{"motion": motion[i], "target": target[i]} for i in range(len(observations))]
