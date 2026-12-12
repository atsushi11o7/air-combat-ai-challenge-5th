from multiprocessing import get_context
from unittest.mock import Mock

import pytest
import torch

from acac.training.checkpoint import save_checkpoint
from acac.training.env import vec_env, worker
from acac.training.env.batching import send_responses


def test_interrupted_checkpoint_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    save_checkpoint({"update": 1}, path)

    def fail_save(state, file):
        file.write(b"partial")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail_save)
        with pytest.raises(OSError, match="disk full"):
            save_checkpoint({"update": 2}, path)

    assert torch.load(path, weights_only=True) == {"update": 1}
    assert list(tmp_path.iterdir()) == [path]


def _worker_exits_before_ready(conn):
    conn.close()


def test_worker_startup_failure_closes_pool(monkeypatch):
    monkeypatch.setattr(vec_env.rdseed_fix, "enable", lambda: None)
    monkeypatch.setattr(vec_env, "_CONTEXT", get_context("spawn"))
    monkeypatch.setattr(vec_env, "run_worker", _worker_exits_before_ready)
    env = vec_env.VecEnv.__new__(vec_env.VecEnv)

    with pytest.raises(RuntimeError, match="準備完了前に終了"):
        env.__init__(2)

    assert env._conns == [None, None]
    assert env._processes == [None, None]
    env.close()


def test_send_responses_keeps_step_on_send_failure():
    class Env:
        def step(self, index, actions):
            raise BrokenPipeError

    steps = {0: 0}
    with pytest.raises(BrokenPipeError):
        send_responses(Env(), {0: (1, 0, {})}, {0: 1}, steps)
    assert steps == {0: 0}


@pytest.mark.parametrize(
    "options",
    [{}, {"record_to": "output.npz", "privileged": True, "shaping": True}],
)
def test_reset_message_passes_named_options(monkeypatch, options):
    env = vec_env.VecEnv.__new__(vec_env.VecEnv)
    env.max_matches = None
    env._matches = [0]
    env._send = Mock()
    card = {"seed": 123}
    remote = ["Blue"]
    env.reset(0, card, remote, **options)

    index, message = env._send.call_args.args
    assert index == 0
    tag, payload = message
    conn = Mock()
    conn.recv.side_effect = [(tag, dict(reversed(list(payload.items())))), ("close",)]
    fake_worker = Mock()
    monkeypatch.setattr(worker, "Worker", lambda: fake_worker)

    worker.run_worker(conn)

    fake_worker.reset.assert_called_once_with(
        **(
            {
                "card": card,
                "remote": remote,
                "record_to": None,
                "privileged": False,
                "shaping": False,
            }
            | options
        )
    )
    conn.send.assert_called_with(("ok", fake_worker.reset.return_value))
    conn.close.assert_called_once()


def _worker_reporting_pid(conn):
    import os

    conn.send(("ready", None))
    while True:
        message = conn.recv()
        if message[0] == "close":
            break
        conn.send(("ok", os.getpid()))
    conn.close()


def test_worker_is_recycled_after_max_matches(monkeypatch):
    monkeypatch.setattr(vec_env.rdseed_fix, "enable", lambda: None)
    monkeypatch.setattr(vec_env, "_CONTEXT", get_context("spawn"))
    monkeypatch.setattr(vec_env, "run_worker", _worker_reporting_pid)
    pids = []
    with vec_env.VecEnv(1, max_matches=2) as env:
        for _ in range(5):
            env.reset(0, {"seed": 0}, ["Blue"])
            (received,) = env.receive()
            pids.append(received.output)
        assert (env.recycles, env.restarts) == (2, 0)
    # 2試合ごとに別のプロセスになる
    assert pids[0] == pids[1] != pids[2] == pids[3] != pids[4]


def test_spawned_workers_do_not_reimport_main_module():
    import sys
    from multiprocessing import spawn

    main = sys.modules["__main__"]
    before = (getattr(main, "__spec__", None), getattr(main, "__file__", None))
    with vec_env._without_main_module():
        data = spawn.get_preparation_data("worker")
        assert "init_main_from_name" not in data
        assert "init_main_from_path" not in data
    assert (getattr(main, "__spec__", None), getattr(main, "__file__", None)) == before
