# Surgasan PPO agentiig neg uye deer tsonhond shuud togluulna (surgalt bish, zovhon togloh)
# python watch_mario.py checkpoints/ppo_state_sess2.pt 1-1 [greedy|stoch]
import sys, time
import numpy as np, torch, cv2
import ppo_mario as P
from mario_env import MarioGymnasium

ckpt, stage = sys.argv[1], sys.argv[2]
greedy = (sys.argv[3] if len(sys.argv) > 3 else "greedy") == "greedy"
state = torch.load(ckpt, map_location="cpu", weights_only=True)
model = P.ActorCritic(len(P.ACTIONS))
P.load_weights(model, state["model"]); model.eval()

env = MarioGymnasium(f"SuperMarioBros-{stage}-v0")
fs = P.FrameStack(1)
o, info = env.reset(); x = fs.reset(o[None])
win = f"Mario {stage} | PPO {state['st']['global_step']:,} alham"
cv2.namedWindow(win)
for _ in range(4000):
    with torch.no_grad():
        logits, _ = model(torch.as_tensor(x))
    a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
    # frame skip 4-iin frame buriig haruulna, NES 60 fps hurdaar
    total = 0.0
    for _ in range(env.skip):
        f, r, term, trunc, info = env.env.step(int(a))
        total += r
        img = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, f"x {info['x_pos']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow(win, img)
        if cv2.waitKey(16) == 27:  # Esc: zogsooh
            term = True
        if term or trunc: break
    x = fs.step(env._obs(f)[None], np.array([term or trunc]))
    if term or trunc: break
print(f"{stage}: x_pos {info['x_pos']}, tug {info['flag_get']}")
cv2.waitKey(2000); cv2.destroyAllWindows(); env.close()
