"""BC の教師データを学習用に読み込む。

学習用と検証用は試合(ファイル)単位で分け、分け方を ``split.json`` に固定する。両陣営のサンプルは
同じファイルにあるので、同じ側に入る。読み込んだデータは丸ごとデバイス(GPU)に載せ、バッチは
デバイスの上で切り出す(Python 側の読み込みで GPU を待たせないため)。
"""

import json
from pathlib import Path

import numpy as np
import torch

from ...agents import obs_spec as spec
from .dataset import load_match

SPLIT_FILE = "split.json"
LABEL_KEYS = ("motion", "motion_valid", "target", "target_valid")


def make_split(data_dir: Path, val_fraction: float, seed: int) -> dict[str, list[str]]:
    """学習用と検証用の試合 ID を決めて ``split.json`` に保存する。保存済みならそれを返す。

    保存済みの分け方は変えない。後から試合を集め足した場合、足した試合はどちらにも入らない
    (検証用を固定して、実験どうしを比べられるようにするため)。

    Args:
        data_dir: 試合ファイルのディレクトリ。
        val_fraction: 検証用にする試合の割合。
        seed: 分け方の seed。

    Returns:
        ``train`` と ``val`` の試合 ID のリスト。

    Raises:
        ValueError: 保存済みの分け方が、今の試合ファイルや引数と合わない場合。
    """
    path = Path(data_dir) / SPLIT_FILE
    ids = sorted(p.stem for p in Path(data_dir).glob("*.npz"))
    if path.exists():
        split = json.loads(path.read_text())
        if split["val_fraction"] != val_fraction or split["seed"] != seed:
            raise ValueError(
                f"{path} は違う引数で作った分け方: {split['val_fraction']}, {split['seed']}"
            )
        missing = sorted((set(split["train"]) | set(split["val"])) - set(ids))
        if missing:
            raise ValueError(f"{path} にある試合のファイルがない: {missing[:5]}")
        return split
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    num_val = max(1, round(len(ids) * val_fraction))
    val = sorted(ids[i] for i in order[:num_val])
    split = {
        "seed": seed,
        "val_fraction": val_fraction,
        "train": [i for i in ids if i not in set(val)],
        "val": val,
    }
    path.write_text(json.dumps(split, indent=2))
    return split


def _concat(data_dir: Path, match_ids: list[str]) -> dict[str, np.ndarray]:
    parts = [load_match(Path(data_dir) / f"{m}.npz").arrays for m in match_ids]
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


class TensorDataset:
    """デバイスに載せた教師データ。

    Args:
        arrays: キーごとの配列(``dataset`` の形式)。
        device: 載せるデバイス。

    Attributes:
        size: サンプル数。
    """

    def __init__(self, arrays: dict[str, np.ndarray], device: torch.device | str):
        self.tensors = {key: torch.from_numpy(value).to(device) for key, value in arrays.items()}
        self.size = len(arrays["time"])
        self.device = device

    @classmethod
    def load(cls, data_dir: Path, match_ids: list[str], device) -> "TensorDataset":
        """試合ファイルを読み込む。

        Args:
            data_dir: 試合ファイルのディレクトリ。
            match_ids: 読み込む試合 ID。
            device: 載せるデバイス。

        Returns:
            読み込んだデータ。
        """
        return cls(_concat(data_dir, match_ids), device)

    def batch(self, index: torch.Tensor) -> tuple[dict, dict]:
        """サンプルを切り出す。

        Args:
            index: サンプルの番号。

        Returns:
            (観測, ラベル)。観測は ``models.network.collate`` と同じ形。
        """
        t = self.tensors
        obs = {
            "tokens": {n: t[f"tokens/{n}"][index] for n in spec.TOKEN_SPECS},
            "masks": {n: t[f"masks/{n}"][index] for n in spec.TOKEN_SPECS},
            "legal_target": t["legal_target"][index],
            "fighter_valid": t["fighter_valid"][index],
        }
        labels = {key: t[key][index] for key in LABEL_KEYS}
        labels["time"] = t["time"][index]
        return obs, labels

    def batches(self, batch_size: int, shuffle: bool, generator: torch.Generator | None = None):
        """バッチを順に返す。

        Args:
            batch_size: バッチの大きさ。
            shuffle: 並べ替えるか。
            generator: 並べ替えの乱数(``self.device`` と同じデバイスのもの)。

        Yields:
            (観測, ラベル)。
        """
        if shuffle:
            order = torch.randperm(self.size, device=self.device, generator=generator)
        else:
            order = torch.arange(self.size, device=self.device)
        for start in range(0, self.size, batch_size):
            yield self.batch(order[start : start + batch_size])
