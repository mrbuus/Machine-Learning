# Mario orchin: gym-super-mario-bros-iig gymnasium API ruu horvuulne (SB3-d heregtei)
# shortcut: numpy 2 uint8 overflow in nes-py 8.2.1 / gym-super-mario-bros 7.4.0; drop when upstream fixes it
from nes_py._rom import ROM
from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
ROM.prg_rom_stop = property(lambda s: int(s.prg_rom_start) + int(s.prg_rom_size) * 1024)
ROM.chr_rom_stop = property(lambda s: int(s.chr_rom_start) + int(s.chr_rom_size) * 1024)
SuperMarioBrosEnv._x_position = property(lambda s: int(s.ram[0x6d]) * 0x100 + int(s.ram[0x86]))
import numpy as np
np.bool8 = np.bool_  # old gym 0.26 checker uses it

import gymnasium as gym
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
import cv2

class MarioGymnasium(gym.Env):
    """old gym Mario -> gymnasium, frame skip 4, gray 84x84"""
    metadata = {"render_modes": ["rgb_array"]}
    def __init__(self, level="SuperMarioBros-1-1-v0", skip=4, stages=None):
        # stages: RandomStages-d zovhon ene uyenuudees songono (curriculum)
        kw = {"stages": stages} if stages else {}
        self.env = JoypadSpace(gym_super_mario_bros.make(level, apply_api_compatibility=True, **kw), SIMPLE_MOVEMENT)
        self.skip = skip
        self.action_space = gym.spaces.Discrete(len(SIMPLE_MOVEMENT))
        self.observation_space = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)
        self.frame = None
    def _obs(self, f):
        self.frame = f
        return cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (84, 84), interpolation=cv2.INTER_AREA)[:, :, None]
    def reset(self, seed=None, options=None):
        f, info = self.env.reset()  # JoypadSpace seed avahgui
        return self._obs(f), info
    def step(self, a):
        total = 0.0
        for _ in range(self.skip):
            f, r, term, trunc, info = self.env.step(int(a))
            total += r
            if term or trunc: break
        return self._obs(f), total / 15.0, term, trunc, info
    def render(self):
        return self.frame
