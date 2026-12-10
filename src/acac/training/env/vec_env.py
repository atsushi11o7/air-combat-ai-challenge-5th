"""複数のワーカーを子プロセスで動かす。

ワーカーごとに試合の進み方が違う(remote の観測が来るまでワーカーの中で進める、試合の長さも違う)ので、
全ワーカーを揃えて step するのではなく、送ったものから順に結果を受け取る。
"""

import contextlib
import multiprocessing as mp
import sys
from dataclasses import dataclass
from multiprocessing.connection import wait
from typing import Any

from . import rdseed_fix
from .worker import StepOutput, run_worker

# 学習側は CUDA を使うので fork しない
_CONTEXT = mp.get_context("spawn")


@contextlib.contextmanager
def _without_main_module():
    """この間に起動した spawn の子プロセスに、親のメインモジュールを読み込み直させない。

    spawn の子プロセスは、親の ``__main__``(学習なら acac.training.ppo.train)を読み込み直す。
    ワーカーには不要な torch と CUDA のライブラリまで読み込まれ、ワーカー1つあたり約0.4GB 増える
    (実測)。multiprocessing は ``__main__`` の ``__spec__`` と ``__file__`` から読み込み直す
    モジュールを決めるので、起動の間だけ隠す。ワーカーの関数は acac.training.env.worker から読み込まれる。
    """
    main = sys.modules.get("__main__")
    saved = {k: getattr(main, k) for k in ("__spec__", "__file__") if hasattr(main, k)}
    try:
        if main is not None:
            main.__spec__ = None
            if "__file__" in saved:
                del main.__file__
        yield
    finally:
        for k, v in saved.items():
            setattr(main, k, v)


@dataclass
class Received:
    """ワーカーから届いた結果。

    Attributes:
        index: ワーカーの番号。
        output: ワーカーの出力。None ならワーカーが失敗した(作り直し済み)。その試合は捨てて、
            新しい試合を reset する。
        error: 失敗したときのエラーの内容。
    """

    index: int
    output: StepOutput | None
    error: str | None = None


class VecEnv:
    """複数のワーカーを子プロセスで動かす。

    Args:
        num_workers: ワーカーの数。
        max_matches: 1つのワーカーで続けて回す試合数の上限。超えると次の reset の前にワーカーを
            作り直す。ワーカーは1試合ごとに約3MB ずつメモリが増え続けるので(原因は未特定。実測)、
            長い学習で RAM を使い切らないようにする。None なら作り直さない。

    Attributes:
        restarts: 失敗したワーカーを作り直した回数。
        recycles: 試合数の上限でワーカーを作り直した回数。
    """

    def __init__(self, num_workers: int, max_matches: int | None = 20):
        self.num_workers = num_workers
        self.max_matches = max_matches
        self._processes: list[Any] = [None] * num_workers
        self._conns: list[Any] = [None] * num_workers
        self._waiting = [False] * num_workers
        self._matches = [0] * num_workers
        self.restarts = 0
        self.recycles = 0
        # AMD Zen 5 の RDSEED の不具合で reset が失敗するのを避ける(native/README.md)。
        # spawn で起動するワーカーは、ここで設定した LD_PRELOAD を引き継ぐ
        self.preload = rdseed_fix.enable()
        try:
            for index in range(num_workers):
                self._start(index)
            for index in range(num_workers):
                self._expect_ready(index)
        except BaseException:
            self.close()
            raise

    def _start(self, index: int):
        parent, child = _CONTEXT.Pipe()
        try:
            process = _CONTEXT.Process(target=run_worker, args=(child,), daemon=True)
            with _without_main_module():
                process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._processes[index], self._conns[index] = process, parent

    def _expect_ready(self, index: int):
        try:
            tag, _ = self._conns[index].recv()
        except (EOFError, OSError) as error:
            raise RuntimeError(f"ワーカー {index} が準備完了前に終了した") from error
        if tag != "ready":
            raise RuntimeError(f"ワーカー {index} が起動しなかった: {tag}")

    def _stop(self, index: int):
        conn, process = self._conns[index], self._processes[index]
        if conn is None:
            return
        try:
            if not self._waiting[index]:
                conn.send(("close",))
        except OSError:
            pass
        finally:
            conn.close()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
        self._conns[index] = self._processes[index] = None
        self._waiting[index] = False

    def _restart(self, index: int, recycle: bool = False):
        self._stop(index)
        if recycle:
            self.recycles += 1
        else:
            self.restarts += 1
        self._matches[index] = 0
        self._start(index)
        try:
            self._expect_ready(index)
        except BaseException:
            self._stop(index)
            raise

    def _send(self, index: int, message: tuple):
        if self._waiting[index]:
            raise RuntimeError(f"ワーカー {index} の結果を受け取る前に送った")
        self._conns[index].send(message)
        self._waiting[index] = True

    def reset(
        self,
        index: int,
        card: dict[str, Any],
        remote: list[str],
        record_to: str | None = None,
        privileged: bool = False,
        shaping: bool = False,
    ):
        """ワーカーに試合の開始を送る。結果は receive で受け取る。

        Args:
            index: ワーカーの番号。
            card: 対戦カード。
            remote: Policy を学習側で動かす陣営の一覧。
            record_to: 指定すると BC の教師データを記録し、試合の終了時にワーカーがこのパスに保存する。
            privileged: remote の陣営の観測と一緒に特権情報も返すか(PPO の Critic 用)。
            shaping: 途中の報酬を計算するか(PPO の報酬の整形用)。
        """
        if self.max_matches is not None and self._matches[index] >= self.max_matches:
            self._restart(index, recycle=True)
        self._matches[index] += 1
        options = {
            "card": card,
            "remote": remote,
            "record_to": record_to,
            "privileged": privileged,
            "shaping": shaping,
        }
        self._send(index, ("reset", options))

    def step(self, index: int, actions: dict[str, Any]):
        """ワーカーに行動を送る。結果は receive で受け取る。

        Args:
            index: ワーカーの番号。
            actions: remote の陣営の Agent ごとの行動。
        """
        self._send(index, ("step", actions))

    def receive(self, timeout: float | None = None) -> list[Received]:
        """結果の届いたワーカーの分を返す。

        失敗したワーカーは作り直してから返す。

        Args:
            timeout: 待つ秒数。None なら1件届くまで待つ。

        Returns:
            届いた結果のリスト。何も待っていなければ空。
        """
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
            self._stop(index)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
