"""新しく起動したワーカーの初回の試合を確かめる。

テストのプロセスの中には Worker を1つしか作れないので(conftest.py)、別のプロセスで動かす。
"""

import json
import os
import subprocess
import sys

from acac.training.env import rdseed_fix

SCRIPT = """
import hashlib, json
import numpy as np
from acac.training.env.matchmaking import MatchMaker
from acac.training.env.worker import Worker

worker = Worker()
maker = MatchMaker(7)
first, second = (maker.make({"Blue": "token", "Red": "benchmark_random"}) for _ in range(2))
action = {"motion": np.zeros((4, 2), dtype=np.float32), "target": np.zeros(4, dtype=int)}

def play(card, record, steps=100):
    output = worker.reset(card, remote=["Blue"], record=record)
    logger = worker._logger()
    digest = hashlib.sha256()
    for _ in range(steps):
        if output.done:
            break
        for obs in output.obs.values():
            for name in sorted(obs["tokens"]):
                digest.update(obs["tokens"][name].tobytes())
        output = worker.step({name: action for name in output.obs})
    recorded = sum(len(v) for v in logger.samples.values()) if logger is not None else None
    return {
        "logger": logger is not None,
        "enabled": None if logger is None else logger.enabled,
        "recorded": recorded,
        "digest": digest.hexdigest(),
    }

print(json.dumps([play(first, False), play(second, True), play(first, False)]))
"""


def _run_fresh_worker():
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(rdseed_fix.build())
    completed = subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, check=True
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_fresh_worker_has_recorder_and_reproduces_matches():
    first, second, again = _run_fresh_worker()
    # 新しいワーカーの初回から Logger があり、指定した enabled が反映される
    assert [r["logger"] for r in (first, second, again)] == [True, True, True]
    assert [r["enabled"] for r in (first, second, again)] == [False, True, False]
    assert first["recorded"] == 0
    assert second["recorded"] > 0
    assert again["recorded"] == 0
    # 同じカードなら、新しいワーカーの初回と、使い回した後で同じ観測の列になる
    assert first["digest"] == again["digest"]
