"""ルールベースエージェントの提出用の入口。組み立て後のディレクトリでのみ import できる。"""

import json
from pathlib import Path


def getUserAgentClass(args=None):
    from .acac.agents.rule_based.agent import RuleBasedAgent

    return RuleBasedAgent


def getUserAgentModelConfig(args=None):
    with open(Path(__file__).parent / "config.json") as f:
        return json.load(f)


def isUserAgentSingleAsset(args=None):
    return False


def getUserPolicy(args=None):
    from .acac.agents.rule_based.policy import RuleBasedPolicy

    return RuleBasedPolicy()
