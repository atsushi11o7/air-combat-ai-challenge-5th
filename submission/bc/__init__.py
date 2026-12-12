"""BC のモデル(TokenAgent + ネットワーク)の提出用の入口。組み立て後のディレクトリでのみ import できる。

重み(``model.pt``)は ``python -m acac.tools.build_submission bc --model <チェックポイント>`` で同梱する。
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

    deterministic = bool((args or {}).get("deterministic", False))
    return NeuralStandalonePolicy.load(ROOT / "model.pt", deterministic)
