# Lab 14: sursan Mario agentiig (dagger84b) local deer tsonhond shuud toglulj harna. Surgalt bish, zovhon inference.
# python play_mario.py                 # 32 uyiig daraallaar
# python play_mario.py 8-4 1-1         # songoson uyeud
# python play_mario.py 8-4 --noops 5   # togtmol ehlel (0..30), --fps 30 udaan, --weights busad .pt
# Tovchluur: q garah, n daraagiin uye, space tur zogsooh
import argparse, os, time
import cv2, numpy as np, torch
import mario_parallel as M

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("stages", nargs="*", default=M.STAGES)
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
res = []
for stage in a.stages:
    env = ShowEnv(lambda: stage, tps=400)
    env.noops = a.noops
    obs, state, life, flag = env.reset(), M.MarioNet.zero_state(), 1, False
    try:
        with torch.no_grad():
            for _ in range(6000):
                env.hud = f"{stage}  ami {life}/3"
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
        pass
    res.append(flag)
    print(f"{stage}: {'туг ✓ (' + str(life) + '-р амиар)' if flag else 'туг авсангүй ✗'}", flush=True)
cv2.destroyAllWindows()
print(f"нийт: {sum(res)} / {len(res)} үе")
