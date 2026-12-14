import numpy as np

from acac.training.env.privileged import AssetIndex


class _Motion:
    def __init__(self, x, y):
        self._pos = np.array([x, y, -10_000.0])

    def transformTo(self, crs):  # noqa: N802 (シミュレータの API の名前)
        return self

    def pos(self):
        return self._pos


class _Asset:
    def __init__(self, x, y, alive=True):
        self.motion = _Motion(x, y)
        self.alive = alive

    def isAlive(self):  # noqa: N802
        return self.alive


def _index(assets):
    index = AssetIndex.__new__(AssetIndex)
    index.crs = None
    index.teams = ["Blue", "Red"]
    index.aircraft = sorted(
        (
            (name.split("/")[0], name, name.endswith("E"), lambda a=a: a)
            for name, a in assets.items()
        ),
        key=lambda item: item[1],
    )
    return index


def test_guard_kills_counts_enemies_killed_near_own_escort():
    assets = {
        "Blue/BlueE": _Asset(0.0, 0.0),
        "Blue/BlueF1": _Asset(0.0, 0.0),
        "Red/RedE": _Asset(200_000.0, 0.0),
        "Red/RedF1": _Asset(40_000.0, 30_000.0),  # Blue の護衛対象機から 50km
        "Red/RedF2": _Asset(100_000.0, 0.0),  # 100km
        "Red/RedF3": _Asset(10_000.0, 0.0),  # 近いが前から撃墜済み
    }
    before = {"Blue/BlueF1", "Red/RedF1", "Red/RedF2"}
    for name in ("Red/RedF1", "Red/RedF2", "Red/RedF3"):
        assets[name].alive = False
    index = _index(assets)
    assert index.guard_kills(before, 60_000.0) == {"Blue": 1, "Red": 0}
    assert index.fighter_names_alive() == {"Blue/BlueF1"}


def test_guard_kills_needs_a_living_escort():
    assets = {
        "Blue/BlueE": _Asset(0.0, 0.0, alive=False),
        "Red/RedF1": _Asset(10_000.0, 0.0, alive=False),
    }
    assert _index(assets).guard_kills({"Red/RedF1"}, 60_000.0) == {"Blue": 0, "Red": 0}
