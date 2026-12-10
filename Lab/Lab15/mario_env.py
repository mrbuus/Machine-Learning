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

# SIMPLE_MOVEMENT (7) + "down": 8-4-iin hooloigoor oroход dooshoo darah heregtei
ACTIONS = SIMPLE_MOVEMENT + [["down"]]

class MarioGymnasium(gym.Env):
    """old gym Mario -> gymnasium, frame skip 4, gray 84x84. stages ogvol episode burt neg uyeiig magadlalaar songono"""
    metadata = {"render_modes": ["rgb_array"]}
    def __init__(self, level="SuperMarioBros-1-1-v0", skip=4, stages=None, stuck_steps=0, flag_bonus=0.0):
        # stages: uyeiin nersiin jagsaalt (surgalt). set_weights-eer songoh magadlaliig ni oorchilno
        self.stages, self.weights, self.sid = stages, None, 0
        self.rng = np.random.default_rng()
        self.made = {}  # uyeiin emulator-iig anh heregleh uyd ni uusgene
        self.env = None if stages else self._make(level)
        self.skip, self.stuck_steps, self.flag_bonus = skip, stuck_steps, flag_bonus
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)
        self.frame, self.best_x, self.last_x, self.idle = None, 0, 0, 0
    def _make(self, level):
        return JoypadSpace(gym_super_mario_bros.make(level, apply_api_compatibility=True), ACTIONS)
    def set_weights(self, w):
        w = np.asarray(w, dtype=np.float64)
        self.weights = w / w.sum()
    def _obs(self, f):
        self.frame = f
        return cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (84, 84), interpolation=cv2.INTER_AREA)[:, :, None]
    def reset(self, seed=None, options=None):
        if self.stages:
            self.sid = int(self.rng.choice(len(self.stages), p=self.weights))
            st = self.stages[self.sid]
            if st not in self.made:
                self.made[st] = self._make(f"SuperMarioBros-{st}-v0")
            self.env = self.made[st]
        f, info = self.env.reset()  # JoypadSpace seed avahgui
        self.best_x, self.last_x, self.idle = 40, 40, 0  # Mario x=40-oos ehelne
        return self._obs(f), {"sid": self.sid}
    def step(self, a):
        for _ in range(self.skip):
            f, r, term, trunc, info = self.env.step(int(a))
            if term or trunc: break
        # Shagnal: zovhon ene episode-d hursen hamgiin hol x-ees tsaash ahisan zai (px / 15).
        # Sangiin shagnal x-iin zoruug ogdog tul toirog tsaizad (4-4, 7-4) butsaj garaad dahin shagnal avch baisan.
        x = int(info["x_pos"])
        jump = abs(x - self.last_x) > 50  # hooloi, toirog: oor heseg ruu shiljsen
        if jump and x > self.best_x: self.best_x = x  # uragshaa shiljsen zaid shagnal ogohgui
        gain = min(max(x - self.best_x, 0), 16)
        if gain > 0 or jump: self.idle = 0  # butsaj shiljsen bol 150 alhamd omnoh deed x-ee davah yostoi
        else: self.idle += 1
        self.best_x, self.last_x = max(self.best_x, x), x
        total = gain / 15.0
        if info["flag_get"]: total += self.flag_bonus
        elif term: total -= 1.0  # uhel
        stuck = bool(self.stuck_steps and self.idle >= self.stuck_steps and not term)
        info["sid"], info["stuck"] = self.sid, stuck
        return self._obs(f), total, term, trunc or stuck, info
    def render(self):
        return self.frame
