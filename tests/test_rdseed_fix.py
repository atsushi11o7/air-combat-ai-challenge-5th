import ctypes
import os

from acac.training.env import rdseed_fix
from acac.training.env.vec_env import VecEnv


def test_built_library_returns_random_values(tmp_path):
    path = rdseed_fix.build(tmp_path / "librdseed_fix.so")
    getval = ctypes.CDLL(str(path))._ZNSt13random_device9_M_getvalEv
    getval.restype = ctypes.c_uint
    getval.argtypes = [ctypes.c_void_p]
    values = {getval(None) for _ in range(1000)}
    # 壊れた RDSEED のように 0 や同じ値が続かない
    assert 0 not in values
    assert len(values) > 990


def test_workers_load_the_library(monkeypatch):
    monkeypatch.delenv(rdseed_fix.DISABLE_ENV, raising=False)
    monkeypatch.setenv("LD_PRELOAD", os.environ.get("LD_PRELOAD", ""))
    with VecEnv(1) as env:
        assert env.preload is not None
        maps = open(f"/proc/{env._processes[0].pid}/maps").read()
    assert str(env.preload) in maps


def test_can_be_disabled(monkeypatch):
    monkeypatch.setenv(rdseed_fix.DISABLE_ENV, "0")
    assert rdseed_fix.enable() is None
