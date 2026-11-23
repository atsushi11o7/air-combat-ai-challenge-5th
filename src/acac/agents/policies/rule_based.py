"""Observation から行動を決める Policy。"""

import numpy as np
from ASRCAISim1.policy import StandalonePolicy

CRUISE_SPEED = 280.0


class RuleBasedPolicy(StandalonePolicy):
    def step(self, observation, reward, done, info, agentFullName, observation_space, action_space):
        action = np.zeros(action_space.shape, dtype=np.float64)
        action[:, 1] = CRUISE_SPEED
        return action
