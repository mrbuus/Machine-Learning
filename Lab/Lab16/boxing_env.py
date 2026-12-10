# Boxing (PettingZoo Atari) orchin: 2 toglogch, SuperSuit-aar bolovsruulna
import os
import ale_py
import supersuit as ss
from pettingzoo.atari import boxing_v2

ROM_DIR = os.path.dirname(ale_py.__file__)  # ale-py dotor baigaa ROM-iig ashiglana


def make_boxing(**kwargs):
    env = boxing_v2.parallel_env(auto_rom_install_path=ROM_DIR, **kwargs)
    env = ss.max_observation_v0(env, 2)      # 2 frame-iin max: anivchilt arilna
    env = ss.sticky_actions_v0(env, 0.25)    # 25% omnoh uildlee davtana (ALE standart)
    env = ss.frame_skip_v0(env, 4)
    env = ss.color_reduction_v0(env, "full")
    env = ss.resize_v1(env, 84, 84)
    env = ss.agent_indicator_v0(env, type_only=False)  # ali toglogch gedgee medne
    env = ss.frame_stack_v1(env, 4)
    return env
