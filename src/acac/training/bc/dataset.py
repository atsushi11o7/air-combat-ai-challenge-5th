"""BC の教師データのファイル形式。torch を読み込まない。

1試合を1つの npz にし、両陣営のサンプルを同じファイルに入れる。両陣営は同じ試合を共有しているので、
学習用と検証用には試合(ファイル)単位で分ける。

| キー | 形 | 型 | 内容 |
|---|---|---|---|
| ``tokens/<種類>`` | (N, 枠, 特徴量) | float32 | 観測の token |
| ``masks/<種類>`` | (N, 枠) | bool | 枠が有効か |
| ``legal_target`` | (N, 機体, 6) | bool | 射撃目標の合法 mask |
| ``fighter_valid`` | (N, 機体) | bool | 観測の時点で生存していたか |
| ``motion`` / ``motion_valid`` | (N, 機体, 2) / (N, 機体) | float32 / bool | 旋回率・加減速のラベル |
| ``target`` / ``target_valid`` | (N, 機体) | int64 / bool | 射撃目標のラベル |
| ``time`` / ``label_time`` | (N,) | float64 | 観測の時刻、ラベルを取った時刻(秒) |
| ``team`` | (N,) | int64 | ``meta["teams"]`` の位置 |
| ``meta`` | () | str | JSON。試合 ID、陣営、player、対戦カードの seed、試合の結果 |
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...agents import obs_spec as spec

FORMAT_VERSION = 1


@dataclass
class Sample:
    """ラベルを付けた1ステップ分の観測。

    Attributes:
        obs: ``obs_spec.observation_space()`` の形の観測。
        time: 観測の時刻(秒)。
        label_time: ラベルを取った時刻(秒)。``time`` の1秒後。
        motion: (機体, 2) の旋回率・加減速のラベル(-1〜+1)。
        motion_valid: (機体,) の bool。観測の時刻とラベルの時刻の両方で生存していた機体。
        target: (機体,) の射撃目標のラベル。0 は撃たない、j は航跡の枠 j-1。
        target_valid: (機体,) の bool。``motion_valid`` から、TokenAgent では出せない射撃を除いたもの。
    """

    obs: dict
    time: float
    label_time: float
    motion: np.ndarray
    motion_valid: np.ndarray
    target: np.ndarray
    target_valid: np.ndarray


@dataclass
class MatchData:
    """1試合分の教師データ。

    Attributes:
        arrays: キーごとの配列(モジュールの docstring の表)。
        meta: 試合の情報。
    """

    arrays: dict[str, np.ndarray]
    meta: dict[str, Any]

    def __len__(self) -> int:
        return len(self.arrays["time"])


def _empty() -> dict[str, np.ndarray]:
    n = spec.NUM_FIGHTERS
    arrays = {}
    for s in spec.TOKENS:
        arrays[f"tokens/{s.name}"] = np.zeros((0, s.max_count, s.dim), dtype=spec.FLOAT)
        arrays[f"masks/{s.name}"] = np.zeros((0, s.max_count), dtype=bool)
    arrays.update(
        legal_target=np.zeros((0, n, spec.NUM_TARGETS), dtype=bool),
        fighter_valid=np.zeros((0, n), dtype=bool),
        motion=np.zeros((0, n, 2), dtype=spec.FLOAT),
        motion_valid=np.zeros((0, n), dtype=bool),
        target=np.zeros((0, n), dtype=np.int64),
        target_valid=np.zeros((0, n), dtype=bool),
        time=np.zeros(0, dtype=np.float64),
        label_time=np.zeros(0, dtype=np.float64),
        team=np.zeros(0, dtype=np.int64),
    )
    return arrays


def to_arrays(samples_by_team: dict[str, list[Sample]], teams: list[str]) -> dict[str, np.ndarray]:
    """陣営ごとのサンプルを、陣営の順に並べた配列にする。

    Args:
        samples_by_team: 陣営ごとの Sample の列。
        teams: 陣営の順。

    Returns:
        キーごとの配列。サンプルがなくても形と型はそろう。
    """
    arrays = _empty()
    rows: dict[str, list] = {key: [] for key in arrays}
    for index, team in enumerate(teams):
        for s in samples_by_team.get(team, []):
            for t in spec.TOKENS:
                rows[f"tokens/{t.name}"].append(s.obs["tokens"][t.name])
                rows[f"masks/{t.name}"].append(s.obs["masks"][t.name])
            rows["legal_target"].append(s.obs["legal_target"])
            rows["fighter_valid"].append(s.obs["fighter_valid"])
            rows["motion"].append(s.motion)
            rows["motion_valid"].append(s.motion_valid)
            rows["target"].append(s.target)
            rows["target_valid"].append(s.target_valid)
            rows["time"].append(s.time)
            rows["label_time"].append(s.label_time)
            rows["team"].append(index)
    for key, values in rows.items():
        if values:
            arrays[key] = np.asarray(values, dtype=arrays[key].dtype)
    return arrays


def save_match(path: Path, data: MatchData) -> None:
    """1試合分を保存する。

    一時ファイルに書き終えてから名前を付け替えるので、途中で止まっても ``path`` に書きかけのファイルは
    残らない。

    Args:
        path: 保存先(``.npz``)。
        data: 1試合分の教師データ。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"format_version": FORMAT_VERSION, **data.meta}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta)), **data.arrays)
    os.replace(tmp, path)


def load_match(path: Path) -> MatchData:
    """1試合分を読み込む。

    Args:
        path: ``save_match`` で保存したファイル。

    Returns:
        1試合分の教師データ。

    Raises:
        ValueError: ファイル形式の版が違う場合や、中身が形式に合わない場合(``validate``)。
    """
    with np.load(path) as f:
        if "meta" not in f.files:
            raise ValueError("meta がない")
        meta = json.loads(str(f["meta"]))
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"形式の版が違う: {meta.get('format_version')}")
        arrays = {key: f[key] for key in f.files if key != "meta"}
    data = MatchData(arrays=arrays, meta=meta)
    validate(data)
    return data


def validate(data: MatchData) -> None:
    """中身がファイル形式に合っているかを確かめる。

    Args:
        data: 1試合分の教師データ。

    Raises:
        ValueError: 配列の過不足、形・型の違い、行数の食い違い、メタ情報の不足がある場合。
    """
    expected = _empty()
    if set(data.arrays) != set(expected):
        missing = sorted(set(expected) - set(data.arrays))
        extra = sorted(set(data.arrays) - set(expected))
        raise ValueError(f"配列が形式と違う: 不足 {missing}、余分 {extra}")
    rows = len(data.arrays["time"])
    for key, empty in expected.items():
        array = data.arrays[key]
        if array.dtype != empty.dtype or array.shape[1:] != empty.shape[1:]:
            raise ValueError(f"{key} の形か型が違う: {array.shape} {array.dtype}")
        if len(array) != rows:
            raise ValueError(f"{key} の行数が違う: {len(array)} (time は {rows})")
    for key in ("match_id", "teams", "players", "seed"):
        if key not in data.meta:
            raise ValueError(f"meta に {key} がない")
    team = data.arrays["team"]
    if len(team) and (team.min() < 0 or team.max() >= len(data.meta["teams"])):
        raise ValueError("team が meta の陣営の範囲外")


def build_match(
    match_id: str,
    card: dict[str, Any],
    result: dict[str, Any] | None,
    samples_by_team: dict[str, list[Sample]],
) -> MatchData:
    """記録した1試合分を MatchData にする。

    Args:
        match_id: 試合 ID。両陣営のサンプルがこの ID に紐づく。
        card: 対戦カード。
        result: ワーカーが返した試合の結果。試合の途中なら None。
        samples_by_team: 陣営ごとの Sample の列(``BCRecorder.samples``)。

    Returns:
        1試合分の教師データ。
    """
    teams = list(card["players"])
    meta = {
        "match_id": match_id,
        "seed": int(card["seed"]),
        "teams": teams,
        "players": dict(card["players"]),
        "result": result,
    }
    return MatchData(arrays=to_arrays(samples_by_team, teams), meta=meta)
