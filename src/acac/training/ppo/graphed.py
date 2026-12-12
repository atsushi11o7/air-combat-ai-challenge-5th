"""収集の推論の forward を CUDA Graphs で記録し、再生する。

収集中の推論は1回あたり十数件と小さく、forward の時間の大半は GPU にカーネルを1つずつ渡す CPU 側の
処理になる(WSL では特に重く、単体で約2.7ms、収集中は約6ms。実測)。forward 全体をグラフとして
記録しておくと、1回の再生で渡せる(単体で約1.1ms。実測)。

グラフは入力の形が固定のときだけ使える。観測はパディングで形が決まっているので(obs_spec)、
バッチの大きさだけを区分に切り上げ、足りない分は先頭の観測の複製で埋める。区分ごとにグラフを
1つ記録し、出力は実際の件数だけ切り出す。

重みはグラフの中で同じ記憶領域を参照するので、optimizer による in-place の更新はそのまま反映
される(パラメータのテンソル自体を差し替えた場合は反映されない)。
"""

import dataclasses
import logging

import torch

from ...models.network import PolicyNetwork, PolicyOutput, collate
from .buffer import stack_tree

BUCKETS = (8, 16, 32, 64)

logger = logging.getLogger(__name__)


def _shapes(tree):
    if isinstance(tree, dict):
        return {k: _shapes(v) for k, v in tree.items()}
    return (tuple(tree.shape), tree.dtype)


def _copy_(dst, src):
    if isinstance(dst, dict):
        for k in dst:
            _copy_(dst[k], src[k])
    else:
        dst.copy_(src)


def _slice(tree, n: int):
    if isinstance(tree, dict):
        return {k: _slice(v, n) for k, v in tree.items()}
    return tree[:n]


class GraphedForward:
    """バッチの大きさの区分ごとに forward を CUDA Graphs で記録し、再生する。

    Attributes:
        model: 推論するネットワーク。
        device: CUDA のデバイス。
        graphs: 区分の大きさから (グラフ, 入力, 特権情報, 出力, 入力の形) への対応。
        enabled: グラフを使うか。記録に失敗したら False にし、以後は通常の推論をする。
    """

    def __init__(self, model: PolicyNetwork, device: torch.device | str):
        self.model = model
        self.device = torch.device(device)
        self.graphs: dict[int, tuple] = {}
        self.enabled = True

    @torch.no_grad()
    def __call__(self, observations: list[dict], privileged: list[dict]):
        """観測をまとめて推論する。

        Args:
            observations: TokenAgent の観測のリスト。
            privileged: 観測と同じ順の特権情報のリスト。

        Returns:
            観測のテンソルの辞書と PolicyOutput。どちらもバッチの次元は観測の件数。
        """
        n = len(observations)
        size = next((b for b in BUCKETS if b >= n), None)
        if size is None or not self.enabled:
            obs = collate(observations, self.device)
            return obs, self.model(obs, stack_tree(privileged, self.device))
        pad = size - n
        obs = collate(observations + [observations[0]] * pad, self.device)
        priv = stack_tree(privileged + [privileged[0]] * pad, self.device)
        if size not in self.graphs:
            try:
                self.graphs[size] = self._capture(obs, priv)
            except Exception:
                # 記録できない環境でも学習は止めず、遅いだけの通常の推論に切り替える
                logger.warning(
                    "CUDA Graphs の記録に失敗した。通常の推論に切り替える", exc_info=True
                )
                self.enabled = False
                self.graphs.clear()
                torch.cuda.synchronize(self.device)
                return _slice(obs, n), self._trim(self.model(obs, priv), n)
        graph, static_obs, static_priv, static_out, shapes = self.graphs[size]
        if _shapes(obs) != shapes[0] or _shapes(priv) != shapes[1]:
            # 形が記録時と違う入力(想定外)は、グラフを使わずに推論する
            return _slice(obs, n), self._trim(self.model(obs, priv), n)
        _copy_(static_obs, obs)
        _copy_(static_priv, priv)
        graph.replay()
        # 出力は次の再生で上書きされるので複製して返す
        return _slice(obs, n), self._trim(static_out, n, clone=True)

    def _capture(self, obs, priv):
        stream = torch.cuda.Stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            # 記録の前に、別のストリームで数回動かしておく(cuBLAS などの初期化を記録に入れない)
            for _ in range(3):
                self.model(obs, priv)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        # メモリはグラフごとに別にする。共有すると、記録と違う順に再生したときに他のグラフの領域を
        # 上書きし得る(PyTorch の CUDA Graphs の注意事項)。区分ごとに好きな順で再生するので共有しない
        graph = torch.cuda.CUDAGraph()
        # 収集を別スレッドで回すと、記録の最中にメインスレッドが学習の CUDA の処理を出す。既定の
        # "global" ではそれが記録を壊す操作として扱われて失敗するので、このスレッドだけを見る
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            out = self.model(obs, priv)
        return graph, obs, priv, out, (_shapes(obs), _shapes(priv))

    @staticmethod
    def _trim(out: PolicyOutput, n: int, clone: bool = False) -> PolicyOutput:
        def cut(t):
            if t is None:
                return None
            t = t[:n]
            return t.clone() if clone else t

        return dataclasses.replace(
            out, **{f.name: cut(getattr(out, f.name)) for f in dataclasses.fields(out)}
        )
