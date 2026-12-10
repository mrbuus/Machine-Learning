# Boxing (PettingZoo Atari, 2 toglogch) orchin. Hoyor toglogch hoyulaa ooriigoo "tsagaan, zuun tald" gej harna.
import os
import numpy as np
import cv2
import gymnasium as gym
import ale_py
from pettingzoo.atari import boxing_v2

cv2.setNumThreads(0)                         # togloom bur neg process: cv2 nemelt thread neehgui
ROM_DIR = os.path.dirname(ale_py.__file__)  # ale-py dotor baigaa ROM-iig ashiglana
WHITE, BLACK = 214, 0                        # saaral zurag deerh hoyor bokschnii ongo
# 2-r toglogchiin zurgiig hevtee tonguruulsan tul uildliin zuun/baruun-iig solino
MIRROR = np.array([0, 1, 2, 4, 3, 5, 7, 6, 9, 8, 10, 12, 11, 13, 15, 14, 17, 16])


def views(gray):
    # gray: (210, 160) delgets. Butsaah: (2, 84, 84) = [1-r toglogchiin haragdats, 2-r toglogchiin haragdats]
    gray = gray[:, 8:152]                              # zuun zahiin har zurvas + baruun 8 px: ring yag golloj, tolind davhtsana
    a = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    g = gray[:, ::-1]                                  # tol: zuun <-> baruun
    sw = np.where(g == WHITE, BLACK, np.where(g == BLACK, WHITE, g)).astype(np.uint8)  # ongo: tsagaan <-> har
    b = cv2.resize(sw, (84, 84), interpolation=cv2.INTER_AREA)
    return np.stack([a, b])


class BoxingDuel(gym.Env):
    """Neg alham = 4 frame. Uildel: (2,) hoyor toglogchiin uildel (2-r toglogchiinh ni ooriinh ni haragdatsaar).
    Shagnal: 1-r toglogchiin onoo (tsohivol +, tsohiulbal -). 2-r toglogchiin shagnal info["r2"]-d."""
    def __init__(self, skip=4, sticky=0.25, render=False):
        self.env = boxing_v2.parallel_env(auto_rom_install_path=ROM_DIR, obs_type="grayscale_image",
                                          render_mode="rgb_array" if render else None)
        self.skip, self.sticky = skip, sticky
        self.rng = np.random.default_rng()
        self.prev = np.zeros(2, dtype=np.int64)
        self.observation_space = gym.spaces.Box(0, 255, (2, 84, 84), np.uint8)
        self.action_space = gym.spaces.MultiDiscrete([18, 18])

    def reset(self, seed=None, options=None):
        o, _ = self.env.reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.prev[:] = 0
        return views(o["first_0"][:, :, 0]), {}

    def step(self, a):
        a = np.array(a, dtype=np.int64)
        keep = self.rng.random(2) < self.sticky         # sticky action: 25%-d omnoh uildlee davtana (ALE standart)
        a = np.where(keep, self.prev, a); self.prev = a
        act = {"first_0": int(a[0]), "second_0": int(MIRROR[a[1]])}
        r1 = r2 = 0.0; done = False
        for _ in range(self.skip):
            o, r, te, tr, _ = self.env.step(act)
            r1 += r["first_0"]; r2 += r["second_0"]
            if not self.env.agents or any(te.values()) or any(tr.values()):
                done = True; break
        return views(o["first_0"][:, :, 0]), r1, done, False, {"r2": r2}

    def render(self):
        return self.env.render()
