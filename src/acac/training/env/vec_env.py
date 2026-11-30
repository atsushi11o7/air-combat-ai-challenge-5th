"""複数のワーカーを子プロセスで動かす。

ワーカーごとに試合の進み方が違う(remote の観測が来るまでワーカーの中で進める、試合の長さも違う)ので、
全ワーカーを揃えて step するのではなく、送ったものから順に結果を受け取る。
"""

import multiprocessing as mp
from dataclasses import dataclass
from multiprocessing.connection import wait
from typing import Any

from .worker import StepOutput, run_worker

# 学習側は CUDA を使うので fork しない
_CONTEXT = mp.get_context("spawn")


@dataclass
class Received:
    index: int
    # None のときはワーカーが失敗した(作り直し済み)。その試合は捨てて、新しい試合を reset する
    output: StepOutput | None
    error: str | None = None


class VecEnv:
    def __init__(self, num_workers: int):
        self.num_workers = num_workers
        self._processes: list[Any] = [None] * num_workers
        self._conns: list[Any] = [None] * num_workers
        self._waiting = [False] * num_workers
        self.restarts = 0
        for index in range(num_workers):
            self._start(index)
        for index in range(num_workers):
            self._expect_ready(index)

    def _start(self, index: int):
        parent, child = _CONTEXT.Pipe()
        process = _CONTEXT.Process(target=run_worker, args=(child,), daemon=True)
        process.start()
        child.close()
        self._processes[index], self._conns[index] = process, parent

    def _expect_ready(self, index: int):
        tag, _ = self._conns[index].recv()
        if tag != "ready":
            raise RuntimeError(f"ワーカー {index} が起動しなかった: {tag}")

    def _restart(self, index: int):
        self._conns[index].close()
        self._processes[index].join(timeout=5)
        if self._processes[index].is_alive():
            self._processes[index].kill()
        self.restarts += 1
        self._start(index)
        self._expect_ready(index)

    def _send(self, index: int, message: tuple):
        if self._waiting[index]:
            raise RuntimeError(f"ワーカー {index} の結果を受け取る前に送った")
        self._conns[index].send(message)
        self._waiting[index] = True

    def reset(self, index: int, card: dict[str, Any], remote: list[str]):
        self._send(index, ("reset", card, remote))

    def step(self, index: int, actions: dict[str, Any]):
        self._send(index, ("step", actions))

    def receive(self, timeout: float | None = None) -> list[Received]:
        """結果の届いたワーカーの分を返す。何も待っていなければ空。"""
        waiting = {self._conns[i]: i for i in range(self.num_workers) if self._waiting[i]}
        if not waiting:
            return []
        received = []
        for conn in wait(list(waiting), timeout=timeout):
            index = waiting[conn]
            self._waiting[index] = False
            try:
                tag, payload = conn.recv()
            except (EOFError, OSError):
                tag, payload = "error", f"ワーカー {index} が応答せずに終了した"
            if tag == "ok":
                received.append(Received(index, payload))
            else:
                self._restart(index)
                received.append(Received(index, None, payload))
        return received

    def close(self):
        for index in range(self.num_workers):
            try:
                if not self._waiting[index]:
                    self._conns[index].send(("close",))
            except (BrokenPipeError, OSError):
                pass
        for process in self._processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
