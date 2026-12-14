# 8-4-iin zov zamyg uruu bureer Go-Explore-oor (NN-gui) haina: demonstration bolgoj behavior cloning-d ashiglana.
# goexplore84.py-aas yalgaa n:
#  - hooloin deer zov zogsvol "down" darna (macro). 8-4-d WARP hooloi bur odoogiin pointer (0x0750/0x0751) ruu avaachna
#  - 2-r uruunii dald block-iin (RAM block buffer-aas olson) orchimd iluu haina, block il garsan cell-iig iluu songono
#  - neg emulyator: uragshaa ahih bur (shine uruu) backup hiij archive-aa shineer ehelne; cell = uruun dotorh uildliin daraalal
import sys, json, random, time
from goexplore84 import make, step

HID = (2400, 144)  # dald coin block (x, y); deer n garch baij hooson dundah hooloid (x 2432, y 96) hurne
PULSE = {10: (2, 1), 11: (5, 0), 12: (6, 7)}  # A-g darj-tavih (usand selehed heregtei)


def tile(u, x, y):
    r = (y - 32) // 16
    return int(u.ram[0x500 + ((x // 256) % 2) * 208 + r * 16 + (x % 256) // 16]) if 0 <= r < 13 else 0


def pos(u):
    return int(u._x_position), int(u.ram[0xCE])


def area(u):
    return int(u.ram[0xE8]) * 256 + int(u.ram[0xE7])  # odoogiin area-iin ogogdliin hayag


def rev(u, room):
    scr = int(u.ram[0x071A]) * 256 + int(u.ram[0x071C])
    return int(room == 1 and scr <= HID[0] < scr + 256 and tile(u, *HID) != 0x5F)


def key(u, room):
    x, y = pos(u)
    return (int(u.ram[0x0750]), int(u.ram[0x0751]), x // 16, y // 16, rev(u, room))


def on_pipe(u):
    """WARP hooloin deer gazart zogsoj baival hooloin zuun irmegiin x"""
    x, y = pos(u)
    if int(u.ram[0x1D]) == 0:
        for p in ((x + 8) // 16 * 16, (x + 8) // 16 * 16 - 16):
            if tile(u, p, y + 32) == 0x10 and tile(u, p + 16, y + 32) == 0x11:
                return p
    return None


def play(env, u, life, seq, best):
    """seq-iig toglulna: ("dead"|"flag"|"room"|"end", toglogdson alhmiin too). "room" = hooloigoor uragshaa shine uruu"""
    for i, a in enumerate(seq):
        x, ar = pos(u)[0], area(u)
        r = step(env, u, a, life)
        if r is None:
            return "dead", i
        if r == "flag":
            return "flag", i + 1
        x2, ar2 = pos(u)[0], area(u)
        if (ar2 != ar or x2 // 256 >= x // 256 + 2) and x2 // 256 > best.get(ar2, -1):
            return "room", i + 1
    return "end", len(seq)


def search_room(env, u, life, rng, room, best, deadline, seeds=()):
    """Backup hiisen uruunii ehlelees daraagiin uruu / tug hurtel Go-Explore. (uildluud, "room"|"flag") butsaana;
    cell = uruun dotorh uildliin daraalal (restore + replay). Hugatsaa duusval (None, None).
    seeds: ene uruunii medegdej bui (ene udaa uhsen) daraalluud - tednii zamiin cell-uudeer archive-aa ehluulne"""
    u._restore(); u.done = False  # duudagch omno n oor yum toglulsan baij bolno
    archive, bad, t0, it = {key(u, room): dict(seq=[], visits=0)}, set(), time.time(), 0
    for seg in seeds:
        u._restore(); u.done = False
        seq = []
        for a in seg:
            if play(env, u, life, [a], best)[0] != "end":
                break
            seq.append(a)
            archive.setdefault(key(u, room), dict(seq=list(seq), visits=0))
    while time.time() < deadline:
        it += 1
        keys = list(archive)
        mx = max(k[2] for k in keys) - 4  # hamgiin hol hursen 64px: iluu songono
        w = [(1 + archive[k]["visits"]) ** -0.5 * (5 if room == 1 and abs(k[2] * 16 - HID[0]) < 96 else 1) * (20 if k[4] else 1) * (3 if k[2] >= mx else 1) for k in keys]
        k = rng.choices(keys, w)[0]
        c = archive[k]; c["visits"] += 1
        u._restore(); u.done = False
        seq = list(c["seq"])
        if play(env, u, life, seq, best)[0] != "end" or key(u, room) != k:
            del archive[k]  # replay taarsangui
            continue
        m = rng.choice([1, 2, 3, 4, 4, 9, 0, 5, 7, 10, 11])
        for i in range(rng.randint(8, 40)):
            if rng.random() < 0.2:
                m = rng.choice([1, 2, 3, 4, 4, 9, 0, 5, 5, 6, 7, 8, 10, 10, 11, 12])
            a = PULSE[m][i % 2] if m in PULSE else m
            x, p = pos(u)[0], on_pipe(u)
            pk = (int(u.ram[0x0750]), int(u.ram[0x0751]), p)
            if p is not None and pk not in bad and rng.random() < 0.8:
                a = 9 if p + 4 <= x <= p + 12 else (1 if x < p + 4 else 7)  # hoyor hol hooloin deer baih yostoi
            res = play(env, u, life, [a], best)[0]
            if res == "dead":
                break
            seq.append(a)
            if res != "end":
                return seq, res
            if x - pos(u)[0] > 64 and p is not None and a == 9:
                bad.add(pk)  # butsaadag hooloi
            nk = key(u, room)
            if nk not in archive or len(seq) < len(archive[nk]["seq"]):
                archive[nk] = dict(seq=list(seq), visits=0)
        if it % 300 == 0:
            print(it, "room", room, "cells", len(archive), "rev", sum(k[4] for k in archive), "maxx", max(k[2] for k in archive) * 16, f"{time.time()-t0:.0f}s", flush=True)
    return None, None


def main(seed, hours, out, init=()):
    rng = random.Random(seed)
    env, u = make()
    life = int(u._life)
    for a in init:  # medegdej bui ehlel (pretrained agent 2-r uruu hurtel ooroo hurdeg)
        assert step(env, u, a, life) is not None
    total, room, best, t0 = list(init), int(bool(init)), {}, time.time()
    while True:
        u._backup(); best[area(u)] = pos(u)[0] // 256  # uruu bur: endees ehelj haina
        seq, res = search_room(env, u, life, rng, room, best, t0 + hours * 3600)
        if seq is None:
            return None
        total += seq; room += 1
        if res == "flag":
            json.dump(total, open(f"{out}/win_{seed}.json", "w", encoding="utf-8"))
            print("WIN", len(total), f"{time.time()-t0:.0f}s", flush=True)
            return total
        print("room", room, "x", pos(u)[0], "area", hex(area(u)), "steps", len(total), f"{time.time()-t0:.0f}s", flush=True)
        json.dump(total, open(f"{out}/part_{seed}.json", "w", encoding="utf-8"))


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ".",
         json.load(open(sys.argv[4], encoding="utf-8")) if len(sys.argv) > 4 else ())
