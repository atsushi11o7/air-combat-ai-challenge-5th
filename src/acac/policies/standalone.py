"""提出物と対戦プログラムから使う Policy。学習したネットワークで TokenAgent の行動を決める。"""

from pathlib import Path

from ASRCAISim1.policy import StandalonePolicy

from .neural import NeuralPolicy


class NeuralStandalonePolicy(StandalonePolicy):
    """``NeuralPolicy`` を ``StandalonePolicy`` の形で使う。

    Args:
        policy: 推論。
    """

    def __init__(self, policy: NeuralPolicy):
        self.policy = policy

    @classmethod
    def load(
        cls, path: Path, deterministic: bool = False, **config_overrides
    ) -> "NeuralStandalonePolicy":
        """重みのファイルから作る。評価環境は CPU なので CPU で推論する。

        Args:
            path: ``training.bc.train`` のチェックポイントか、``tools.build_submission`` が書き出した
                重みのファイル。
            deterministic: 行動を代表値にするか(既定は分布からサンプル)。
            **config_overrides: 重みのファイルの ModelConfig を上書きする項目(``fire_rnorm_max`` など、
                重みの形を変えないもの)。

        Returns:
            Policy。
        """
        policy = NeuralPolicy.load(path, "cpu", deterministic)
        for name, value in config_overrides.items():
            if not hasattr(policy.model.config, name):
                raise ValueError(f"ModelConfig に {name} はない")
            setattr(policy.model.config, name, value)
        return cls(policy)

    def reset(self):
        # 試合の始めに1回呼ばれる。記憶を持つネットワークの記憶を消す
        self.policy.reset()

    def step(self, observation, reward, done, info, agentFullName, observation_space, action_space):
        return self.policy.act([observation], [(agentFullName, 0)])[0]
