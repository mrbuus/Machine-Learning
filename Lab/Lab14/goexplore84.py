# 8-4-iin zov zamyg Go-Explore-oor (NN-gui) haina: demonstration bolgoj behavior cloning-d ashiglana.
# nes-py emulyator bur neg l backup slot-toi tul cell bur oor env-d snapshot-oo hadgalna (pool):
# explore hiihdee restore (hurdan), shine cell olbol neg udaa ehnees replay hiij shine env-d hadgalna.
import sys, json, random, time
import mario_parallel as M  # numpy2 ROM patch + ACTIONS
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace

STAGE = "8-4"


def make():
    env = JoypadSpace(gym_super_mario_bros.make(f"SuperMarioBros-{STAGE}-v0", apply_api_compatibility=True), M.ACTIONS)
    base = env
    while not isinstance(base, M.SuperMarioBrosEnv):
        base = base.env
    env.reset()
    return env, base


def step(env, u, a, life):
    """4 frame (MarioEnv-tei adil frame skip). Ukhvel/hugatsaa duusval None, tug avbal 'flag'"""
    for _ in range(4):
        _, _, term, trunc, info = env.step(a)
        if info.get("flag_get"):
            return "flag"
        if term or trunc or int(u._life) < life or int(u.ram[0x0E]) in (6, 11):
            return None
    return info


def cell(u):
    # area pointer + 32px x + 32px y: buruu hoolojoor gogtsoolohod adil cell-d buuna, zov hoolojoor shine area
    return (int(u.ram[0x0750]), int(u._x_position) // 32, int(u.ram[0xCE]) // 32)


def replay(seq):
    env, u = make()
    life = int(u._life)
    for a in seq:
        r = step(env, u, a, life)
        if r is None or r == "flag":
            return None
    u._backup()
    return env, u


def main(seed, hours, out):
    rng = random.Random(seed)
    env, u = make(); u._backup()
    archive = {cell(u): dict(seq=[], env=env, u=u, visits=0, found=0)}
    areas, t0, it = set(), time.time(), 0
    while time.time() - t0 < hours * 3600:
        it += 1
        keys = list(archive)
        # shine (tsoon udaa songogdson), sayahan olddson cell-iig iluu songono
        w = [1 / (1 + archive[k]["visits"]) ** 0.5 + 0.5 / (1 + it - archive[k]["found"]) ** 0.1 for k in keys]
        k = rng.choices(keys, w)[0]
        c = archive[k]; c["visits"] += 1
        env, u = c["env"], c["u"]
        u._restore(); u.done = False
        life, seq = int(u._life), list(c["seq"])
        a = rng.choice([1, 2, 3, 4, 4, 9, 0, 5, 7])
        for _ in range(rng.randint(10, 60)):
            if rng.random() < 0.2:
                a = rng.choice([1, 2, 3, 4, 4, 9, 9, 0, 5, 5, 6, 7, 8])
            r = step(env, u, a, life)
            if r is None:
                break
            seq.append(a)
            if r == "flag":
                json.dump(seq, open(f"{out}/win_{seed}.json", "w"))
                print("WIN", it, len(seq), f"{time.time()-t0:.0f}s", flush=True)
                return seq
            nk = cell(u)
            if nk not in archive or len(seq) < len(archive[nk]["seq"]) - 50:
                ne = replay(seq)
                if ne is None:
                    continue
                if nk in archive:
                    archive[nk]["env"].close()
                archive[nk] = dict(seq=list(seq), env=ne[0], u=ne[1], visits=0, found=it)
                if nk[0] not in areas:
                    areas.add(nk[0]); print("new area", nk, len(seq), flush=True)
                break  # ene env-iin state replay-d ashiglagdsan, daraagiin explore
        if it % 500 == 0:
            print(it, "cells", len(archive), "areas", sorted(areas), f"{time.time()-t0:.0f}s", flush=True)
            json.dump({str(k): v["seq"] for k, v in archive.items()}, open(f"{out}/archive_{seed}.json", "w"))
    return None


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ".")
