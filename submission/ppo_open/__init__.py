"""開始直後のルール(config.json の opening_*)を使う PPO のモデルの提出用の入口。組み立て後の
ディレクトリでのみ import できる。

重み(``model.pt``)は ``python -m acac.tools.build_submission ppo_open --model <チェックポイント>`` で同梱する。
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent


def getUserAgentClass(args=None):
    from .acac.agents.token_agent import TokenAgent

    return TokenAgent


def getUserAgentModelConfig(args=None):
    with open(ROOT / "config.json") as f:
        return json.load(f)


def isUserAgentSingleAsset(args=None):
    # 4機を1つの TokenAgent で動かす(M方式)
    return False


def getUserPolicy(args=None):
    from .acac.policies.standalone import NeuralStandalonePolicy

    args = args or {}
    deterministic = bool(args.get("deterministic", False))
    # 重みの形を変えない設定は args.json で上書きできる。書かなければ重みのファイルの設定のまま
    overrides = {k: args[k] for k in ("fire_rnorm_max",) if k in args}
    return NeuralStandalonePolicy.load(ROOT / "model.pt", deterministic, **overrides)
