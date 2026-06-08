# gymansium environment for apartment search MDP
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class ApartmentEnv(gym.Env):

    def __init__(self, T=4, K=4, seed=None):
        super().__init__()

        self.T = T
        self.K = K

        self.action_space = spaces.Discrete(2)

        self.observation_space = spaces.Dict({
            "week": spaces.Discrete(T + 1),
            "quality": spaces.Discrete(K + 1),
        })

        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.week = 1
        self.quality = self.rng.integers(1, self.K + 1)

        obs = {
            "week": self.week,
            "quality": self.quality,
        }
        return obs, {}
    
    def step(self, action):
        if action == 1:
            reward = self.quality
            return (
                {
                    "week": self.week,
                    "quality": self.quality,
                },
                reward,
                True,
                False,
                {},
            )
        
        # reject
        if self.week == self.T:
            reward = 0
            return (
                {
                    "week": self.week,
                    "quality": self.quality,
                },
                reward,
                True,
                False,
                {},
            )
        
        # continue to next week
        self.week += 1
        self.quality = self.rng.integers(1, self.K + 1)

        obs = {
            "week": self.week,
            "quality": self.quality,
        }

        return obs, 0, False, False, {}
    
    # action space?
    # observation space?