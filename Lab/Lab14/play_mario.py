# Lab 14: sursan Mario agentiig (dagger84b) local deer tsonhond shuud toglulj harna. Surgalt bish, zovhon inference.
# python play_mario.py                 # uyeee asuuna (VS Code-iin Run tovchoор ch ajillana)
# python play_mario.py 8-4 1-1         # songoson uyeud, all = 32 uye, 8 = 8-r yortontsiin 4 uye
# python play_mario.py 8-4 --noops 5   # togtmol ehlel (0..30), --fps 30 udaan, --weights busad .pt
# Tovchluur: q garah, n daraagiin uye, space tur zogsooh
import argparse, contextlib, io, os, sys, time, warnings
warnings.filterwarnings("ignore")  # gym 0.26-giin huuchirsan gesen anhaaruulguud
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # VS Code-oos ali ch havtasnaas ajilluulahad mario_parallel-iig olno
import cv2, numpy as np, torch
with contextlib.redirect_stderr(io.StringIO()):  # gym import hiihed hevledeg "unmaintained" banner
    import mario_parallel as M

p = argparse.ArgumentParser()
p.add_argument("stages", nargs="*")
p.add_argument("--weights", default=os.path.join(HERE, "kaggle_out_dagger84b", "best.pt"))
p.add_argument("--fps", type=float, default=60)  # NES 60 frame/s
p.add_argument("--noops", type=int, default=None)
p.add_argument("--scale", type=int, default=3)
a = p.parse_args()


class Skip(Exception):
    pass


class ShowEnv(M.MarioEnv):
    """MarioEnv, NES-iin frame burtgel tsonhond zurna"""
    hud, t = "", 0.0

    def _raw(self, act):
        f, done, info = super()._raw(act)
        img = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, self.hud, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Mario agent (dagger84b)", img)
        wait = max(1, int((self.t + 1 / a.fps - time.time()) * 1000))
        k = cv2.waitKey(wait) & 0xFF
        while k == ord(" "):  # tur zogsooh
            k = cv2.waitKey(0) & 0xFF
            if k == ord(" "):
                break
        if k == ord("q"):
            raise SystemExit
        if k == ord("n"):
            raise Skip
        self.t = time.time()
        return f, done, info


torch.set_num_threads(2)
model = M.MarioNet()
model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
model.eval()
print("загвар:", a.weights)


def parse(text):
    """'8-4 1-1' / '8' (yortontsiin 4 uye) / 'all' -> uyeuudiin jagsaalt"""
    out = []
    for t in text.replace(",", " ").split():
        if t.lower() == "all":
            out += M.STAGES
        elif t in M.STAGES:
            out.append(t)
        elif t.isdigit() and 1 <= int(t) <= 8:
            out += [f"{t}-{j}" for j in range(1, 5)]
        else:
            print(f"  '{t}' буруу: 1-1 … 8-4, 1 … 8 эсвэл all гэж бичнэ үү")
    return out


def play(stage):
    env = ShowEnv(lambda: stage, tps=400)
    env.noops = a.noops
    obs, state, life, flag = env.reset(), M.MarioNet.zero_state(), 1, False
    try:
        with torch.no_grad():
            for _ in range(6000):
                env.hud = f"WORLD {stage}   MARIO x {4 - life}"  # togloomiin oor ug: uldsen ami
                logits, _, state = model.core(model.features(torch.from_numpy(obs)[None]), state)
                obs, r, done, info = env.step(int(logits.argmax()))
                if done:
                    if info["flag"]:
                        flag = True
                        break
                    if life == 3:
                        break
                    life += 1
                    obs, state = env.reset(), M.MarioNet.zero_state()
    except Skip:
        print(f"{stage}: алгассан", flush=True)
        return False
    print(f"{stage}: {'туг ✓ (' + str(life) + '-р амиар)' if flag else 'туг авсангүй ✗'} (x {env.max_x})", flush=True)
    return flag


def run(stages):
    res = [play(s) for s in stages]
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    if len(res) > 1:
        print(f"нийт: {sum(res)} / {len(res)} үе")


if a.stages:
    run(parse(" ".join(a.stages)))
else:
    print("Super Mario Bros: 8 ертөнц × 4 үе = 32 үе (1-1 … 8-4)")
    while True:
        try:
            text = input("\nҮе (жишээ: 8-4, 1-1 2-3, 8 = 8-р ертөнц, all = бүгд, q = гарах): ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+C asuult deer: garna
            print()
            break
        if text.lower() in ("q", "quit", "exit", ""):
            break
        try:
            run(parse(text))
        except KeyboardInterrupt:  # Ctrl+C toglolt deer: zogsoood dahin asuuna
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            print("\nзогсоосон")
