"""GAE(Generalized Advantage Estimation)。"""

import numpy as np


def gae(
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float,
    lam: float,
    bootstrap_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """1本の軌跡のアドバンテージと、価値の目標になる収益を計算する。

    rewards[t] は、t の行動から次の観測までに得た報酬。軌跡の最後のステップの次は、試合の終わり
    (時間切れを含む)なら価値0として扱う。学習の都合で途中で切った軌跡だけ、切った時点の価値を
    bootstrap_value に渡して補う。

    Args:
        rewards: (T,) の報酬。
        values: (T,) の各ステップの価値の推定。
        gamma: 割引率。
        lam: GAE の λ。1 なら、アドバンテージは「割り引いた収益 − 価値」になり、収益は
            bootstrap_value 以外の価値の推定に依存しない(終端で補わない軌跡なら報酬だけで決まる)。
        bootstrap_value: 最後のステップの次の価値。

    Returns:
        (T,) のアドバンテージと、(T,) の収益(アドバンテージ + 価値)。
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if rewards.shape != values.shape or rewards.ndim != 1:
        raise ValueError(f"rewards と values は同じ長さの1次元: {rewards.shape}, {values.shape}")
    advantages = np.zeros_like(rewards)
    next_value, running = float(bootstrap_value), 0.0
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * lam * running
        advantages[t] = running
        next_value = values[t]
    return advantages, advantages + values
