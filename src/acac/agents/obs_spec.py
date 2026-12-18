"""TokenAgent の観測と行動の仕様。

Agent(token を作る側)とネットワーク(token を読む側)の両方がここを参照する。
特徴量の次元は名前の列から導出するので、特徴量を足すときは名前を足すだけでよい。
各値の意味と尺度の根拠は docs/rl-design.md の「観測」。
"""

from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

# token の配列の型。
FLOAT = np.float32

# 枠の数(配列の形を固定するための最大数)
NUM_FIGHTERS = 4  # 自陣営の戦闘機の数(操作する機体)
MAX_TRACKS = 5  # 敵の航跡(レーダ)の枠。敵は戦闘機4機と護衛対象機1機
MAX_MISSILES = 12  # 飛行中の自弾の枠
MAX_MWS = 8  # MWS(自分を狙う誘導弾の警報)の枠
MAX_IRST = 20  # IRST(赤外線で捉えた敵の方位)の枠。自機4機 × 敵5機
# 射撃目標の選択肢。0 は撃たない、1〜MAX_TRACKS は track の枠
NUM_TARGETS = 1 + MAX_TRACKS

# 正規化の尺度(この値で割って、ニューラルネットの入力を1前後にそろえる)
POSITION_SCALE = 100_000.0  # 位置 [m]。100km で1
FIGHTER_SPEED_SCALE = 300.0  # 機体の速度 [m/s]
MISSILE_SPEED_SCALE = 1000.0  # 誘導弾の速度 [m/s]
TIME_SCALE = 1800.0  # 経過時間 [s]。試合の制限時間
MISSILE_TIME_SCALE = 150.0  # 発射からの時間 [s]。誘導弾の最大飛翔時間
BEARING_RATE_SCALE = 100.0  # 方位変化率 [rad/s]。割るのではなく掛ける(値が小さいため)
OUT_DISTANCE_SCALE = 100_000.0  # 戦域からのはみ出し距離 [m]
# rNorm(射程に対する距離の比)の上限。下限は切らない(RTail より近いと負になるが、RTail が正なので有限)
RNORM_MAX = 3.0
MISSILES_PER_FIGHTER = 6  # 1機の誘導弾の数。残弾の尺度
TEAM_MISSILES = MISSILES_PER_FIGHTER * NUM_FIGHTERS  # 陣営の誘導弾の数。陣営の残弾の尺度

# 公開されているルールの値(場外ペナルティの計算に使う)
FIELD_HALF_WIDTH = 150_000.0  # 戦域の半幅 [m]。戦域中心から東西・南北それぞれ
PENALTY_PER_KM_SECOND = 0.01  # 場外ペナルティ [点]。はみ出し1kmあたり、1秒あたり、機体ごと
PENALTY_LIMIT = 10.0  # 陣営の累計がこれに達すると失格 [点]。累計の尺度にも使う


def _indexed(prefix: str, labels) -> tuple[str, ...]:
    """接頭辞に番号やラベルを付けた特徴量名の列を作る。

    Args:
        prefix: 特徴量名の接頭辞。
        labels: 接頭辞の後ろに付ける番号やラベル。

    Returns:
        ``prefix_label`` の形の特徴量名のタプル。
    """
    return tuple(f"{prefix}_{label}" for label in labels)


# 複数の token に共通する特徴量の並び
_POSE = ("x", "y", "heading_cos", "heading_sin")  # 位置と針路(陣営座標系)
# 方位(陣営座標系)と、観測した自機の針路からの相対方位
_BEARING = ("bearing_cos", "bearing_sin", "relative_cos", "relative_sin")
_OWNER = _indexed("owner", range(NUM_FIGHTERS))  # どの自機のものか(one-hot)


@dataclass(frozen=True)
class TokenSpec:
    """token の1種類の仕様。

    Attributes:
        name: token の種類の名前。観測の辞書のキーになる。
        max_count: 枠の最大数。
        features: 特徴量の名前。配列の最後の軸はこの順に並ぶ。
    """

    name: str
    max_count: int
    features: tuple[str, ...]

    @property
    def dim(self) -> int:
        """特徴量の数。"""
        return len(self.features)

    def index(self, feature: str) -> int:
        """特徴量の位置を返す。

        Args:
            feature: 特徴量の名前。

        Returns:
            配列の最後の軸での位置。

        Raises:
            ValueError: その名前の特徴量がない場合。
        """
        return self.features.index(feature)


# token の種類ごとの仕様。特徴量の意味は docs/rl-design.md の「token」の表
TOKENS = (
    # 試合全体の情報
    TokenSpec(
        "global",
        1,
        ("time", "alive_count", "team_missiles", "track_count", "penalty_total"),
    ),
    # 自機(操作する戦闘機)
    TokenSpec(
        "own",
        NUM_FIGHTERS,
        (
            "alive",
            *_POSE,
            "speed",
            "missiles",
            "launchable",
            "flying_missiles",
            "mws_count",
            "out_distance",
        ),
    ),
    # 自陣営の護衛対象機
    TokenSpec("own_escort", 1, ("alive", *_POSE, "speed")),
    # 敵の航跡(レーダで捉えた位置と速度)
    TokenSpec(
        "track",
        MAX_TRACKS,
        (*_POSE, "speed", *_indexed("rnorm", range(NUM_FIGHTERS))),
    ),
    # 飛行中の自弾
    TokenSpec(
        "missile",
        MAX_MISSILES,
        (
            *_POSE,
            "speed",
            "time_since_launch",
            *_indexed("mode", ("guided", "self", "memory")),
            *_OWNER,
            *_indexed("target", range(MAX_TRACKS)),
            "target_lost",
        ),
    ),
    # 自分を狙う誘導弾の方位
    TokenSpec("mws", MAX_MWS, ("origin_x", "origin_y", *_BEARING, *_OWNER)),
    # 赤外線で捉えた敵の方位
    TokenSpec("irst", MAX_IRST, ("origin_x", "origin_y", *_BEARING, "bearing_rate", *_OWNER)),
)
# 名前から仕様を引く辞書
TOKEN_SPECS = {spec.name: spec for spec in TOKENS}


def observation_space(forced: bool = False) -> spaces.Dict:
    """makeObs が返す観測の形を作る。

    観測は次のキーを持つ辞書。

    - ``tokens``: 種類ごとの (最大数, 特徴量) の float32 配列。空いた枠は0。
    - ``masks``: 種類ごとの (最大数,) の bool 配列。枠が有効か。
    - ``legal_target``: (機体, 射撃目標) の bool 配列。射撃目標の合法 mask。
    - ``fighter_valid``: (機体,) の bool 配列。観測の時点で自機が生存しているか。
    - ``target_in_range``: (機体, 射撃目標) の bool 配列。目標が今の速度のまま飛び続けたときの
      射程(Rmax)の内側か。列0(撃たない)と、航跡のない枠は真。射程で射撃目標を絞るモデル
      (``ModelConfig.range_mask``)だけが ``legal_target`` に重ねて使う。

    Args:
        forced: 開始直後のルールを使う Agent か。True なら ``forced``: (機体, 3) の float32 配列
            [ルールが決めたか, yaw, accel] を足す。

    Returns:
        観測の空間。
    """
    extra = {"forced": spaces.Box(-1.0, 1.0, (NUM_FIGHTERS, 3), dtype=FLOAT)} if forced else {}
    return spaces.Dict(
        {
            **extra,
            "tokens": spaces.Dict(
                {
                    s.name: spaces.Box(-np.inf, np.inf, (s.max_count, s.dim), dtype=FLOAT)
                    for s in TOKENS
                }
            ),
            "masks": spaces.Dict(
                {s.name: spaces.Box(0, 1, (s.max_count,), dtype=np.bool_) for s in TOKENS}
            ),
            "legal_target": spaces.Box(0, 1, (NUM_FIGHTERS, NUM_TARGETS), dtype=np.bool_),
            "fighter_valid": spaces.Box(0, 1, (NUM_FIGHTERS,), dtype=np.bool_),
            "target_in_range": spaces.Box(0, 1, (NUM_FIGHTERS, NUM_TARGETS), dtype=np.bool_),
        }
    )


def action_space() -> spaces.Dict:
    """deploy が受け取る行動の形を作る。

    行動は次のキーを持つ辞書。

    - ``motion``: (機体, 2) の [yaw, accel]。-1〜+1 で、direct モードの指令にそのまま渡す。
    - ``target``: (機体,) の射撃目標。0 は撃たない、j は track の枠 j-1。

    Returns:
        行動の空間。
    """
    return spaces.Dict(
        {
            "motion": spaces.Box(-1.0, 1.0, (NUM_FIGHTERS, 2), dtype=FLOAT),
            "target": spaces.MultiDiscrete([NUM_TARGETS] * NUM_FIGHTERS),
        }
    )
