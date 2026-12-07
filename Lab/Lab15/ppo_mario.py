# Mario PPO: oorsdoo bichsen PPO (PyTorch), curriculum + avtomat hyanalt. Kaggle deer sessuudeer surgana.
import os, time, json, glob, shutil, collections
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from mario_env import MarioGymnasium

STAGES = [f"{w}-{s}" for w in range(1, 9) for s in range(1, 5)]  # 1-1 ... 8-4


def make_env(stages):
    def thunk():
        return MarioGymnasium("SuperMarioBrosRandomStages-v0", stages=stages)
    return thunk


class FrameStack:
    # suuliin 4 frame-iig hadgalna (N, 4, 84, 84)
    def __init__(self, n_envs, k=4):
        self.buf = np.zeros((n_envs, k, 84, 84), dtype=np.uint8)

    def reset(self, obs):
        self.buf[:] = obs[:, None, :, :, 0]
        return self.buf.copy()

    def step(self, obs, done):
        self.buf[:, :-1] = self.buf[:, 1:]
        self.buf[:, -1] = obs[..., 0]
        for i in np.nonzero(done)[0]:  # shine episode: buh frame-iig shine zurgaar dugargana
            self.buf[i] = obs[i, ..., 0]
        return self.buf.copy()


class ActorCritic(nn.Module):
    # Nature CNN + actor (uildliin magadlal) + critic (V(s))
    def __init__(self, n_actions):
        super().__init__()
        init = lambda m, g=np.sqrt(2): (nn.init.orthogonal_(m.weight, g), nn.init.zeros_(m.bias), m)[2]
        self.body = nn.Sequential(
            init(nn.Conv2d(4, 32, 8, stride=4)), nn.ReLU(),
            init(nn.Conv2d(32, 64, 4, stride=2)), nn.ReLU(),
            init(nn.Conv2d(64, 64, 3, stride=1)), nn.ReLU(),
            nn.Flatten(), init(nn.Linear(64 * 7 * 7, 512)), nn.ReLU())
        self.actor = init(nn.Linear(512, n_actions), 0.01)
        self.critic = init(nn.Linear(512, 1), 1.0)

    def forward(self, x):
        h = self.body(x.float() / 255.0)
        return self.actor(h), self.critic(h).squeeze(-1)


class Controller:
    # hyanaltiin dureem: lr, entropy, curriculum-iig metrik deer undeslen oorchilno
    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log

    # x_pos zogsongi uyd lr buuruulah duremiig 1-r sessiin daraa hassan: lr 1e-5 hurtel unaj 1-2 deer surahaa bolison
    def after_update(self, st, kl, entropy, flag_rate_new, n_new_eps):
        c = self.cfg
        if kl > c["kl_high"]:
            c["lr"] = max(c["lr_min"], c["lr"] * 0.7)
            self.log(f"KL {kl:.4f} > {c['kl_high']}: lr -> {c['lr']:.2e}")
        if entropy < c["entropy_low"] and c["ent_coef"] < 0.05:
            c["ent_coef"] = round(c["ent_coef"] * 1.5, 5)
            self.log(f"entropy {entropy:.3f} baga: ent_coef -> {c['ent_coef']}")
        st["since_promote"] = st.get("since_promote", 0) + 1
        passed = n_new_eps >= c["promote_episodes"] and flag_rate_new >= c["promote_flag_rate"]
        stuck = st["since_promote"] >= c["stuck_updates"]  # heterhii hetsuu uye curriculum-iig buu zogsoog
        if (passed or stuck) and st["n_unlocked"] < len(STAGES):
            st["n_unlocked"] += 1
            st["since_promote"] = 0
            c["lr"] = c["lr_init"]  # shine uye: dahin surah heregtei
            why = f"tug {flag_rate_new:.0%}" if passed else f"{c['stuck_updates']} update-d tug {flag_rate_new:.0%}-d l hurev (gatsav)"
            self.log(f"{STAGES[st['n_unlocked'] - 2]} {why}: {STAGES[st['n_unlocked'] - 1]} nemev ({st['n_unlocked']} uye), lr -> {c['lr']:.0e}")
            return True
        return False


def train(out_dir, budget_hours, n_envs=8, device=None, max_updates=None, verbose_every=10, overrides=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    # omnoh sessiin tolov baival tendees urgeljluulne (hamgiin ih alhamtai ppo_state.pt)
    prev = sorted(glob.glob("/kaggle/input/**/ppo_state.pt", recursive=True) + glob.glob(os.path.join(out_dir, "ppo_state.pt")),
                  key=lambda p: torch.load(p, map_location="cpu", weights_only=False)["st"]["global_step"])
    if prev:
        for f in ("metrics.csv", "events.log"):
            src, dst = os.path.join(os.path.dirname(prev[-1]), f), os.path.join(out_dir, f)
            if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy(src, dst)
    events = open(os.path.join(out_dir, "events.log"), "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); events.write(line + "\n"); events.flush()

    cfg = dict(lr=1e-4, lr_init=1e-4, lr_min=1e-5, gamma=0.95, gae_lambda=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5,
               n_steps=256, epochs=4, minibatches=8, max_grad_norm=0.5,
               kl_high=0.03, entropy_low=0.3, stuck_updates=600,
               promote_flag_rate=0.5, promote_episodes=50)
    st = dict(global_step=0, n_unlocked=1, updates=0, since_promote=0)
    model = ActorCritic(7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=1e-5)

    if prev:
        s = torch.load(prev[-1], map_location=device, weights_only=False)  # oorsdiin hadgalsan file
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); cfg.update(s["cfg"]); st.update(s["st"])
        log(f"urgeljluulj bna: {prev[-1]} alham {st['global_step']:,}, {st['n_unlocked']} uye, lr {cfg['lr']:.2e}")
    if overrides:
        # hadgalsan cfg shine utgiig darahgui baihaar achaalsnii daraa oorchilno
        changed = {k: (cfg.get(k), v) for k, v in overrides.items() if cfg.get(k) != v}
        cfg.update(overrides)
        st["since_promote"] = 0  # shine tohirgoond odoogiin uyed buten bolomj ogno
        log("tohirgoo oorchlov: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in changed.items()) + "; since_promote -> 0")
    ctrl = Controller(cfg, log)

    def build_envs():
        stages = STAGES[:st["n_unlocked"]]
        return gym.vector.AsyncVectorEnv([make_env(stages) for _ in range(n_envs)],
                                         autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)

    envs = build_envs()
    fs = FrameStack(n_envs)
    obs = fs.reset(envs.reset()[0])
    metrics_path = os.path.join(out_dir, "metrics.csv")
    new_file = not os.path.exists(metrics_path)
    mf = open(metrics_path, "a", encoding="utf-8")
    if new_file:
        mf.write("update,global_step,sps,lr,ent_coef,n_unlocked,ep_return,x_pos,flag_rate_all,flag_rate_new,kl,clipfrac,entropy,v_loss\n")
    recent = collections.deque(maxlen=200)        # (stage, return, x_pos, flag)
    ep_ret = np.zeros(n_envs)
    t_end = time.time() + budget_hours * 3600
    T, N = cfg["n_steps"], n_envs
    b_obs = torch.zeros((T, N, 4, 84, 84), dtype=torch.uint8, device=device)
    b_act = torch.zeros((T, N), dtype=torch.long, device=device)
    b_logp, b_rew, b_done, b_val = (torch.zeros((T, N), device=device) for _ in range(4))
    next_obs = torch.as_tensor(obs, device=device)
    next_done = torch.zeros(N, device=device)

    while time.time() < t_end and (max_updates is None or st["updates"] < max_updates):
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = cfg["lr"]
        # ---- rollout ----
        for t in range(T):
            b_obs[t], b_done[t] = next_obs, next_done
            with torch.no_grad():
                logits, v = model(next_obs)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            b_act[t], b_logp[t], b_val[t] = a, dist.log_prob(a), v
            o, r, term, trunc, info = envs.step(a.cpu().numpy())
            done = np.logical_or(term, trunc)
            b_rew[t] = torch.as_tensor(r, device=device, dtype=torch.float32)
            ep_ret += r
            for i in np.nonzero(done)[0]:
                fi = info["final_info"] if "final_info" in info else info
                x = int(fi["x_pos"][i]); flag = bool(fi["flag_get"][i])
                stage = f"{int(fi['world'][i])}-{int(fi['stage'][i])}"
                recent.append((stage, ep_ret[i], x, flag)); ep_ret[i] = 0
            next_obs = torch.as_tensor(fs.step(o, done), device=device)
            next_done = torch.as_tensor(done, device=device, dtype=torch.float32)
        st["global_step"] += T * N
        # ---- GAE ----
        with torch.no_grad():
            next_v = model(next_obs)[1]
            adv = torch.zeros_like(b_rew); last = 0
            for t in reversed(range(T)):
                nonterm = 1.0 - (next_done if t == T - 1 else b_done[t + 1])
                nv = next_v if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + cfg["gamma"] * nv * nonterm - b_val[t]
                last = delta + cfg["gamma"] * cfg["gae_lambda"] * nonterm * last
                adv[t] = last
            ret = adv + b_val
        # ---- PPO update ----
        f_obs, f_act, f_logp = b_obs.reshape(-1, 4, 84, 84), b_act.reshape(-1), b_logp.reshape(-1)
        f_adv, f_ret = adv.reshape(-1), ret.reshape(-1)
        idx = np.arange(T * N); mb = T * N // cfg["minibatches"]
        kls, clips, ents, vls = [], [], [], []
        for _ in range(cfg["epochs"]):
            np.random.shuffle(idx)
            for s in range(0, T * N, mb):
                j = torch.as_tensor(idx[s:s + mb], device=device)
                logits, v = model(f_obs[j])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(f_act[j]); ratio = (logp - f_logp[j]).exp()
                a_n = (f_adv[j] - f_adv[j].mean()) / (f_adv[j].std() + 1e-8)
                pg = torch.max(-a_n * ratio, -a_n * ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"])).mean()
                vl = 0.5 * ((v - f_ret[j]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg + cfg["vf_coef"] * vl - cfg["ent_coef"] * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"]); opt.step()
                with torch.no_grad():
                    kls.append(((ratio - 1) - (logp - f_logp[j])).mean().item())
                    clips.append(((ratio - 1).abs() > cfg["clip"]).float().mean().item())
                ents.append(ent.item()); vls.append(vl.item())
        st["updates"] += 1
        # ---- hyanalt ----
        newest = STAGES[st["n_unlocked"] - 1]
        new_eps = [e for e in recent if e[0] == newest][-cfg["promote_episodes"]:]
        flag_new = np.mean([e[3] for e in new_eps]) if new_eps else 0.0
        x_mean = np.mean([e[2] for e in recent]) if recent else 0.0
        kl, ent_m = float(np.mean(kls)), float(np.mean(ents))
        sps = T * N / (time.time() - t0)
        row = [st["updates"], st["global_step"], round(sps), f"{cfg['lr']:.2e}", cfg["ent_coef"], st["n_unlocked"],
               round(float(np.mean([e[1] for e in recent])) if recent else 0.0, 3), round(float(x_mean)),
               round(float(np.mean([e[3] for e in recent])) if recent else 0.0, 3), round(float(flag_new), 3),
               round(kl, 5), round(float(np.mean(clips)), 3), round(ent_m, 3), round(float(np.mean(vls)), 4)]
        mf.write(",".join(map(str, row)) + "\n"); mf.flush()
        if st["updates"] % verbose_every == 0:
            print(f"upd {st['updates']} step {st['global_step']:,} sps {sps:.0f} | uye {st['n_unlocked']} ({newest} tug {flag_new:.0%}) "
                  f"| x {x_mean:.0f} | kl {kl:.4f} ent {ent_m:.2f} lr {cfg['lr']:.1e}", flush=True)
        if ctrl.after_update(st, kl, ent_m, flag_new, len(new_eps)):
            envs.close(); envs = build_envs(); obs = fs.reset(envs.reset()[0])
            next_obs = torch.as_tensor(obs, device=device); next_done = torch.zeros(N, device=device)
            ep_ret[:] = 0
        if st["updates"] % 200 == 0:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), cfg=cfg, st=st), os.path.join(out_dir, "ppo_state.pt"))
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), cfg=cfg, st=st), os.path.join(out_dir, "ppo_state.pt"))
    envs.close(); mf.close()
    log(f"sess duuslaa: niit {st['global_step']:,} alham, {st['updates']} update, {st['n_unlocked']} uye neegdsen")
    events.close()
    return model, cfg, st


def play(model, stage, device=None, greedy=False, max_steps=4000, frames=None):
    # neg uye deer neg episode togloj (x_pos, tug) butsaana
    device = device or next(model.parameters()).device
    env = MarioGymnasium(f"SuperMarioBros-{stage}-v0")
    fs = FrameStack(1)
    o, info = env.reset(); x = fs.reset(o[None])
    for _ in range(max_steps):
        with torch.no_grad():
            logits, _ = model(torch.as_tensor(x, device=device))
        a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        o, r, term, trunc, info = env.step(int(a))
        if frames is not None:
            frames.append(env.render())
        x = fs.step(o[None], np.array([term or trunc]))
        if term or trunc:
            break
    env.close()
    return int(info.get("x_pos", 0)), bool(info.get("flag_get", False))
