# DAgger (Dataset Aggregation) 8-4 deer: surgasan agent ooriin toglolt deeree uhdeg tul (demo-nd baihgui toloviin
# aldaa huragdana), agentiin oorin uildliig uhehees D alham omno tasalj, ter tsegees Go-Explore-oor (bagsh) zasvar
# olno. Shine demo = agentiin ooriin zam + zasvar: daraagiin BC agentiin ooriin ochdog toloviig zaana.
# python dagger84.py run weights.pt eval.json              (agentiig noop 0..30 bureer neg amiar toglulna)
# python dagger84.py eval.json out seed noops,noops,...    (unasan toglolt buriig zasna -> out/dag_*.json)
import sys, json, random, time
from goexplore84 import make
from solve84 import play, search_room, area, pos
from robust84 import library


def fix(run, lib, seed, back=(40, 80, 160), minutes=8):
    k, acts = run["noops"], run["acts"]
    for D in back:
        rng, t0 = random.Random(seed + D), time.time()
        env, u = make()
        life = int(u._life)
        for _ in range(k):
            env.step(0)
        total, cuts, room, best, i = [], [], 0, {}, 0
        pre = acts[:max(len(acts) - D, 0)]
        while i < len(pre):  # agentiin zamyg uruugeer hesegleed toglulna (robust84-tei adil uruunii dugaar)
            best[area(u)] = pos(u)[0] // 256
            res, n = play(env, u, life, pre[i:], best)
            if res == "dead":
                break
            total += pre[i:i + n]; i += n
            if res == "room":
                room += 1; cuts.append(len(total))
        else:
            res = None
        if res == "dead":
            print("prefix uhsen", k, D, flush=True)
            continue
        how = []
        while True:
            u._backup(); best[area(u)] = pos(u)[0] // 256
            res = None
            for seg in lib.get(room, []) if how else []:  # tasalsan uruu dund: medegdsen hesguud taarahgui
                u._restore(); u.done = False
                res, n = play(env, u, life, seg, best)
                if res in ("room", "flag"):
                    seq = seg[:n]; how.append("replay")
                    break
                res = None
            if res is None:
                seq, res = search_room(env, u, life, rng, room, best, time.time() + minutes * 60, lib.get(room, [])[-6:])
                if seq is None:
                    break
                how.append("search")
            total += seq; room += 1
            if res == "flag":
                print("OK", k, "D", D, "prefix", len(pre), len(total), how, f"{time.time() - t0:.0f}s", flush=True)
                return dict(noops=k, seq=total, cuts=cuts, prefix=len(pre))
            cuts.append(len(total))
        print("FAIL", k, "D", D, how, flush=True)


def run(args):
    """agentiig 8-4 deer togtmol noop-oor neg amiar (greedy) toglulna: uildluud, tug, uhsen x"""
    import torch, mario_parallel as M
    w, k = args
    torch.set_num_threads(1)
    m = M.MarioNet(); m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True)); m.eval()
    env = M.MarioEnv(lambda: "8-4", tps=400); env.noops = k
    obs, st, acts = env.reset(), M.MarioNet.zero_state(), []
    with torch.no_grad():
        while len(acts) < 3000:
            lg, _, st = m.core(m.features(torch.from_numpy(obs)[None]), st)
            acts.append(int(lg.argmax()))
            obs, r, done, info = env.step(acts[-1])
            if done:
                break
    return dict(noops=k, flag=bool(info["flag"]), x=info["x"], steps=len(acts), acts=acts)


if __name__ == "__main__" and sys.argv[1] == "run":
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(4) as p:
        res = p.map(run, [(sys.argv[2], k) for k in range(31)])
    json.dump(res, open(sys.argv[3], "w", encoding="utf-8"))
    print("8-4 tug", sum(r["flag"] for r in res), "/ 31; unasan noop:", ",".join(str(r["noops"]) for r in res if not r["flag"]))
elif __name__ == "__main__":
    runs = {r["noops"]: r for r in json.load(open(sys.argv[1], encoding="utf-8"))}
    out, seed = sys.argv[2], int(sys.argv[3])
    lib = library(out)
    for k in map(int, sys.argv[4].split(",")):
        d = fix(runs[k], lib, seed)
        if d:
            json.dump(d, open(f"{out}/dag_{k:02d}_{seed}.json", "w", encoding="utf-8"))
