import pytest


@pytest.fixture(scope="session")
def worker():
    """テスト全体で共有する Worker。シミュレータの環境は1プロセスに1つしか作れない。"""
    from acac.training.env.worker import Worker

    return Worker()
