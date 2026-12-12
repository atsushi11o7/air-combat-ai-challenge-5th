"""収集を別スレッドで回す。学習(PPO の更新)の間もワーカーに試合を続けさせる。

収集には学習中のモデルの複製(actor)を使い、更新が終わるたびに重みをその場で書き写す。収集の途中で
重みが変わることがあるが、記録する log prob は行動を選んだときの重みのものなので、PPO の比の計算は
そのまま成り立つ(1回分の更新の遅れは、比のクリップの範囲で扱う)。

推論は別の CUDA ストリームで行う。同じストリームに並べると、先に積まれた学習の処理が終わるまで
収集の推論が待たされる。
"""

import copy
import threading
import time
from typing import Any

import torch

from ...models.network import PolicyNetwork
from .rollout import Collected, Learner, collect


class BackgroundCollector:
    """収集を別スレッドで1回ずつ回す。

    Args:
        model: 学習中のモデル。複製して収集に使う。
        device: 推論に使うデバイス。
        cuda_graphs: 収集の推論に CUDA Graphs を使うか。

    Attributes:
        actor: 収集に使うモデルの複製。
        learner: actor の推論。
        seconds: 直前の収集にかかった秒数。
    """

    def __init__(self, model: PolicyNetwork, device: torch.device | str, cuda_graphs: bool = False):
        self.device = torch.device(device)
        self.actor = copy.deepcopy(model).eval()
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)
        self._lock = threading.Lock()
        self.learner = Learner(self.actor, self.device, cuda_graphs=cuda_graphs, lock=self._lock)
        self._stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self._thread: threading.Thread | None = None
        self._result: Collected | None = None
        self._error: BaseException | None = None
        self.seconds = 0.0

    @property
    def running(self) -> bool:
        """収集を始めて、まだ result で受け取っていないか。"""
        return self._thread is not None

    def start(self, **kwargs: Any):
        """収集を始める。

        Args:
            **kwargs: ``learner`` 以外の collect の引数。

        Raises:
            RuntimeError: 前の収集をまだ受け取っていない場合。
        """
        if self._thread is not None:
            raise RuntimeError("前の収集をまだ受け取っていない")
        self._result, self._error = None, None

        def run():
            begin = time.perf_counter()
            try:
                if self._stream is None:
                    self._result = collect(learner=self.learner, **kwargs)
                else:
                    with torch.cuda.stream(self._stream):
                        self._result = collect(learner=self.learner, **kwargs)
            except BaseException as error:  # noqa: BLE001 メインスレッドで投げ直す
                self._error = error
            self.seconds = time.perf_counter() - begin

        # 学習を中断したとき、収集の終わりを待たずにプロセスが終われるよう daemon にする
        self._thread = threading.Thread(target=run, name="collector", daemon=True)
        self._thread.start()

    def result(self) -> Collected:
        """収集の終わりを待って結果を返す。

        Returns:
            collect の結果。

        Raises:
            RuntimeError: 収集を始めていない場合。
            BaseException: 収集のスレッドで起きた例外。
        """
        if self._thread is None:
            raise RuntimeError("収集を始めていない")
        self._thread.join()
        self._thread = None
        if self._error is not None:
            raise self._error
        return self._result

    @torch.no_grad()
    def sync(self, model: PolicyNetwork):
        """学習中のモデルの重みを actor に書き写す。収集の推論の合間に行う。

        その場で書き写すので、CUDA Graphs の記録(重みのアドレスを持つ)は作り直さなくてよい。

        Args:
            model: 学習中のモデル。
        """
        with self._lock:
            for target, source in zip(
                self.actor.state_dict().values(), model.state_dict().values(), strict=True
            ):
                target.copy_(source)
            if self.device.type == "cuda":
                # 書き写しの終わりを待ってからロックを放す(収集の推論は別のストリームで走る)
                torch.cuda.current_stream(self.device).synchronize()
