# 8-4-iin demo-g ehleliin noop (0..30 frame) bureer gargana: uneleh uyd orchin 0-30 noop-oor ehledeg, daisnuudiin
# tsag shiljihed neg demo-iin uildluud uhdeg. Hooloigoor orohod Mario togtmol tsegt garch irdeg tul demo-g uruugeer
# hesegleed, medegdej bui hesguudiig dahin toglulj uzne; ali n ch taarahgui uruug l Go-Explore-oor dahin haina.
import sys, json, glob, random, time
from goexplore84 import make, step
from solve84 import play, search_room, area, pos


def library(out):
    """{uruunii dugaar: [uildliin hesguud]} - out dotorh buh demo-oos"""
    L = {}
    for f in sorted(glob.glob(f"{out}/demo_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        for r, (i, j) in enumerate(zip([0] + d["cuts"], d["cuts"] + [len(d["seq"])])):
            if d["seq"][i:j] not in L.setdefault(r, []):
                L[r].append(d["seq"][i:j])
    return L


def solve(noops, out, seed, base=None, minutes=20):
    """base ogvol zovhon ter daraalliig hesegleed hadgalna (haihgui)"""
    if not base and glob.glob(f"{out}/demo_{noops:02d}_*.json"):
        return  # ene noop-iin demo bii
    rng = random.Random(seed)
    env, u = make()
    life = int(u._life)
    for _ in range(noops):
        env.step(0)
    total, cuts, room, best, how, t0 = [], [], 0, {}, [], time.time()
    while True:
        u._backup(); best[area(u)] = pos(u)[0] // 256
        res = None
        for seg in [base[len(total):]] if base else library(out).get(room, []):
            u._restore(); u.done = False
            res, n = play(env, u, life, seg, best)
            if res in ("room", "flag"):
                seq = seg[:n]; how.append("replay")
                break
            res = None
        if res is None:
            if base:
                return print("FAIL base", noops, flush=True)
            seq, res = search_room(env, u, life, rng, room, best, t0 + minutes * 60, library(out).get(room, [])[-6:])
            if seq is None:
                return print("FAIL", noops, "room", room, how, flush=True)
            how.append("search")
        total += seq; room += 1
        if res == "flag":
            json.dump(dict(noops=noops, seq=total, cuts=cuts), open(f"{out}/demo_{noops:02d}_{seed}.json", "w", encoding="utf-8"))
            return print("OK", noops, len(total), how, f"{time.time()-t0:.0f}s", flush=True)
        cuts.append(len(total))


if __name__ == "__main__":  # python robust84.py out seed noops,noops,... | python robust84.py out name win.json
    out, seed = sys.argv[1], sys.argv[2]
    if sys.argv[3].endswith(".json"):
        solve(0, out, seed, base=json.load(open(sys.argv[3], encoding="utf-8")))
    else:
        for k in map(int, sys.argv[3].split(",")):
            solve(k, out, int(seed))
