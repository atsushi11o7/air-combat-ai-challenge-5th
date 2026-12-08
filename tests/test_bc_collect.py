import json

import numpy as np
import pytest

from acac.training.bc.collect import PAIRINGS, collect, is_complete, make_cards, prepare
from acac.training.bc.dataset import FORMAT_VERSION, build_match, load_match, save_match


def _save(path, match):
    card = {"seed": 0, "players": {"Blue": "benchmark_fixed", "Red": "benchmark_fixed"}}
    save_match(path, build_match(match, card, None, {}))


def test_is_complete(tmp_path):
    path = tmp_path / "m000000.npz"
    assert not is_complete(path, "m000000")
    _save(path, "m000000")
    assert is_complete(path, "m000000")
    # 別の試合 ID のファイルや、壊れたファイルは完了済みとしない
    assert not is_complete(path, "m000001")
    path.write_bytes(b"broken")
    assert not is_complete(path, "m000000")


def test_file_with_only_meta_is_not_complete(tmp_path):
    path = tmp_path / "m000000.npz"
    meta = {"format_version": FORMAT_VERSION, "match_id": "m000000"}
    with open(path, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta)))
    assert not is_complete(path, "m000000")


def test_cards_are_reproducible_and_rotate_pairings():
    first, second = make_cards(5, seed=3), make_cards(5, seed=3)
    assert [c["match_id"] for c in first] == [f"m{i:06d}" for i in range(5)]
    assert [c["players"] for c in first] == [PAIRINGS[i % len(PAIRINGS)] for i in range(5)]
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    # 試合数を増やしても、前の試合のカードは変わらない
    assert make_cards(3, seed=3) == first[:3]


def test_prepare_rejects_other_settings_and_cleans_tmp(tmp_path):
    settings = {"format_version": 1, "seed": 0, "num_matches": 2}
    prepare(tmp_path, settings)
    (tmp_path / "m000000.npz.tmp").write_bytes(b"partial")
    prepare(tmp_path, settings | {"num_matches": 4})
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError):
        prepare(tmp_path, settings | {"seed": 1})
    # 試合数は減らせない
    with pytest.raises(ValueError):
        prepare(tmp_path, settings | {"num_matches": 3})


def test_collect_saves_matches_and_skips_completed(tmp_path):
    logs = []
    assert collect(tmp_path, num_matches=2, num_workers=2, seed=0, log=logs.append) == 2
    for index, card in enumerate(make_cards(2, seed=0)):
        data = load_match(tmp_path / f"{card['match_id']}.npz")
        assert data.meta["match_id"] == card["match_id"]
        assert data.meta["players"] == PAIRINGS[index]
        assert data.meta["result"]["elapsed"] > 0
        assert len(data) > 0
    # 再実行では、完了済みの試合は回さない
    assert collect(tmp_path, num_matches=2, num_workers=2, seed=0, log=logs.append) == 0
