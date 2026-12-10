# Boxing: oorsdoo bichsen PPO, self-play. Hoyor bokschin neg suljeeg (shared parameter) ashiglana.
# Zarim togloomd orsoldogch ni huuchin huulbar esvel sanamsargui toglogch baina (Bansal 2018, OpenAI Five).
import os, time, glob, shutil, copy, collections
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from boxing_duel import BoxingDuel, views

COLS = ["update", "step", "sps", "lr", "kl", "clipfrac", "entropy", "v_loss", "vs_rand", "vs_past", "games", "pool", "t_env", "t_upd"]


class ActorCritic(nn.Module):
    # Jijig CNN (DQN-iin suljeenii suvgiig hagaslasan): CPU deer surgahad hurdan
    def __init__(self, n_actions=18, w=16):
        super().__init__()
        init = lambda m, g=np.sqrt(2): (nn.init.orthogonal_(m.weight, g), nn.init.zeros_(m.bias), m)[2]
        self.body = nn.Sequential(
            init(nn.Conv2d(4, w, 8, stride=4)), nn.ReLU(),
            init(nn.Conv2d(w, 2 * w, 4, stride=2)), nn.ReLU(),
            init(nn.Conv2d(2 * w, 2 * w, 3, stride=1)), nn.ReLU(),
            nn.Flatten(), init(nn.Linear(2 * w * 7 * 7, 256)), nn.ReLU())
        self.actor = init(nn.Linear(256, n_actions), 0.01)
        self.critic = init(nn.Linear(256, 1), 1.0)

    def forward(self, x):
        h = self.body(x.float() / 255.0)
        return self.actor(h), self.critic(h).squeeze(-1)


class FrameStack:
    # suuliin 4 frame (S, 4, 84, 84); S = togloomiin too x 2 toglogch
    def __init__(self, n, k=4):
        self.buf = np.zeros((n, k, 84, 84), dtype=np.uint8)

    def reset(self, obs):
        self.buf[:] = obs[:, None]
        return self.buf

    def step(self, obs, done):
        self.buf[:, :-1] = self.buf[:, 1:]
        self.buf[:, -1] = obs
        self.buf[done] = obs[done, None]  # shine togloom: buh frame-iig shine zurgaar dugargana
        return self.buf


def slots(n_games, frac_past, frac_random):
    # Togloom burt orsoldogchiin torol: self (hoyor tal hoyulaa suraltsagch), past (huuchin huulbar), rand (sanamsargui).
    # Slot = togloom * 2 + tal. past/rand togloomd suraltsagchiin taliig eeljluulne.
    n_rand = max(1, round(n_games * frac_random))
    n_past = round(n_games * frac_past)
    kind = np.array(["rand"] * n_rand + ["past"] * n_past + ["self"] * (n_games - n_rand - n_past))
    learner = np.ones((n_games, 2), dtype=bool)
    for g in range(n_games):
        if kind[g] != "self":
            learner[g, 1 - g % 2] = False
    flat = learner.reshape(-1)
    opp_kind = np.repeat(kind, 2)
    return kind, np.nonzero(flat)[0], np.nonzero(~flat & (opp_kind == "past"))[0], np.nonzero(~flat & (opp_kind == "rand"))[0]


def train(out_dir, budget_hours, n_games=None, device=None, max_updates=None, verbose_every=20, overrides=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    n_games = n_games or 4 * os.cpu_count()  # CPU burt 4 togloom
    prev = sorted(glob.glob("/kaggle/input/**/boxing_state.pt", recursive=True) + glob.glob(os.path.join(out_dir, "boxing_state.pt")),
                  key=lambda p: torch.load(p, map_location="cpu", weights_only=False)["st"]["step"])
    if prev:
        for f in ("metrics.csv", "events.log"):
            src, dst = os.path.join(os.path.dirname(prev[-1]), f), os.path.join(out_dir, f)
            if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy(src, dst)
    events = open(os.path.join(out_dir, "events.log"), "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); events.write(line + "\n"); events.flush()

    cfg = dict(lr=2.5e-4, lr_min=5e-5, lr_max=2.5e-4, gamma=0.99, gae_lambda=0.95, clip=0.1, ent_coef=0.01, vf_coef=0.5,
               n_steps=128, epochs=3, minibatches=8, max_grad_norm=0.5, kl_high=0.03, kl_low=0.01,
               frac_past=0.25, frac_random=0.125, train_vs_random=True, snap_every=100, pool_max=30, width=16)
    st = dict(step=0, updates=0)
    if overrides:
        cfg.update(overrides)
    model = ActorCritic(18, cfg["width"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=1e-5)
    pool = []  # (update, state_dict): huuchin huulbaruud
    if prev:
        s = torch.load(prev[-1], map_location=device, weights_only=False)  # oorsdiin hadgalsan file
        cfg.update(s["cfg"]); cfg.update(overrides or {})
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); st.update(s["st"]); pool = s["pool"]
        log(f"urgeljluulj bna: {prev[-1]} alham {st['step']:,}, lr {cfg['lr']:.2e}, huulbar {len(pool)}")
    else:
        log(f"shineer ehellee: {n_games} togloom, tohirgoo {cfg}")
    snap = lambda: (st["updates"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    if not pool:
        pool.append(snap())
    opp = copy.deepcopy(model).eval()

    def save():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), cfg=cfg, st=st, pool=pool), os.path.join(out_dir, "boxing_state.pt"))

    kind, learn_idx, past_idx, rand_idx = slots(n_games, cfg["frac_past"], cfg["frac_random"])
    # sanamsargui orsoldogchtoi togloomiig zovhon hyanaltad ashiglaj bolno (train_vs_random=False)
    train_cols = np.array([cfg["train_vs_random"] or kind[i // 2] != "rand" for i in learn_idx])
    log(f"togloom: self {(kind == 'self').sum()}, past {(kind == 'past').sum()}, rand {(kind == 'rand').sum()}; surgaltiin slot {train_cols.sum()}")
    envs = gym.vector.AsyncVectorEnv([BoxingDuel for _ in range(n_games)], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    S, L, T = n_games * 2, len(learn_idx), cfg["n_steps"]
    fs = FrameStack(S)
    obs = fs.reset(envs.reset()[0].reshape(S, 84, 84))

    metrics_path = os.path.join(out_dir, "metrics.csv")
    if not os.path.exists(metrics_path):
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write(",".join(COLS) + "\n")
    mf = open(metrics_path, "a", encoding="utf-8")
    score = np.zeros(S)                                   # ene togloomiin onoonii zoruu, slot bureer
    hist = {"rand": collections.deque(maxlen=20), "past": collections.deque(maxlen=40)}
    n_done = 0
    b_obs = torch.zeros((T, L, 4, 84, 84), dtype=torch.uint8, device=device)
    b_act = torch.zeros((T, L), dtype=torch.long, device=device)
    b_logp, b_rew, b_done, b_val = (torch.zeros((T, L), device=device) for _ in range(4))
    next_done = torch.zeros(L, device=device)
    t_end = time.time() + budget_hours * 3600
    cpu = device == "cpu"
    rng = np.random.default_rng()
    tcols = torch.as_tensor(train_cols, device=device)

    while time.time() < t_end and (max_updates is None or st["updates"] < max_updates):
        t0, t_env = time.time(), 0.0
        for g in opt.param_groups:
            g["lr"] = cfg["lr"]
        if len(past_idx):  # ene rollout-iin orsoldogch: huuchin huulbaruudaas sanamsargui neg (Bansal 2018)
            opp.load_state_dict(pool[rng.integers(len(pool))][1])
        if cpu:
            torch.set_num_threads(1)  # rollout: CPU-g togloomuud ashiglana
        for t in range(T):
            x = torch.as_tensor(obs, device=device)
            b_obs[t], b_done[t] = x[learn_idx], next_done
            act = np.zeros(S, dtype=np.int64)
            with torch.no_grad():
                logits, v = model(x[learn_idx])
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                if len(past_idx):
                    act[past_idx] = torch.distributions.Categorical(logits=opp(x[past_idx])[0]).sample().cpu().numpy()
            b_act[t], b_logp[t], b_val[t] = a, dist.log_prob(a), v
            act[learn_idx] = a.cpu().numpy()
            act[rand_idx] = rng.integers(18, size=len(rand_idx))
            te = time.time()
            o, r1, term, trunc, _ = envs.step(act.reshape(n_games, 2))
            t_env += time.time() - te
            r = np.stack([r1, -r1], axis=1).reshape(S)        # zero-sum: 2-r toglogchiin shagnal = -(1-r toglogchiinh)
            done = np.repeat(np.logical_or(term, trunc), 2)
            score += r
            for g in np.nonzero(done[::2])[0]:
                n_done += 1
                if kind[g] != "self":
                    hist[kind[g]].append(score[2 * g + g % 2])  # suraltsagchiin talin onoo
                score[2 * g:2 * g + 2] = 0
            b_rew[t] = torch.as_tensor(r[learn_idx], device=device, dtype=torch.float32)
            next_done = torch.as_tensor(done[learn_idx], device=device, dtype=torch.float32)
            obs = fs.step(o.reshape(S, 84, 84), done)
        st["step"] += T * int(train_cols.sum())
        # ---- GAE ----
        with torch.no_grad():
            next_v = model(torch.as_tensor(obs, device=device)[learn_idx])[1]
            adv = torch.zeros_like(b_rew); last = 0
            for t in reversed(range(T)):
                nonterm = 1.0 - (next_done if t == T - 1 else b_done[t + 1])
                nv = next_v if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + cfg["gamma"] * nv * nonterm - b_val[t]
                last = delta + cfg["gamma"] * cfg["gae_lambda"] * nonterm * last
                adv[t] = last
            ret = adv + b_val
        # ---- PPO update ----
        tu = time.time()
        if cpu:
            torch.set_num_threads(os.cpu_count())
        f_obs, f_act, f_logp = b_obs[:, tcols].reshape(-1, 4, 84, 84), b_act[:, tcols].reshape(-1), b_logp[:, tcols].reshape(-1)
        f_adv, f_ret = adv[:, tcols].reshape(-1), ret[:, tcols].reshape(-1)
        B = f_act.shape[0]; idx = np.arange(B); mb = B // cfg["minibatches"]
        kls, clips, ents, vls = [], [], [], []
        for _ in range(cfg["epochs"]):
            np.random.shuffle(idx)
            for s0 in range(0, mb * cfg["minibatches"], mb):
                j = torch.as_tensor(idx[s0:s0 + mb], device=device)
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
        t_upd = time.time() - tu
        kl = float(np.mean(kls))
        if kl > cfg["kl_high"]:
            cfg["lr"] = max(cfg["lr_min"], cfg["lr"] * 0.7); log(f"KL {kl:.4f} > {cfg['kl_high']}: lr -> {cfg['lr']:.2e}")
        elif kl < cfg["kl_low"]:
            cfg["lr"] = min(cfg["lr_max"], cfg["lr"] * 1.05)
        if st["updates"] % cfg["snap_every"] == 0:
            pool.append(snap())
            if len(pool) > cfg["pool_max"]:
                pool.pop(int(rng.integers(len(pool) - 1)))  # sanamsargui negiig hasna: tuuhiin turshid jigd uldene
        # hyanaltiin gol too: sanamsargui toglogchiin esreg neg togloomiin onoonii zoruu (suuliin 20 togloom)
        vr = float(np.mean(hist["rand"])) if hist["rand"] else float("nan")
        vp = float(np.mean(hist["past"])) if hist["past"] else float("nan")
        sps = T * L / (time.time() - t0)
        row = [st["updates"], st["step"], round(sps), f"{cfg['lr']:.2e}", round(kl, 5), round(float(np.mean(clips)), 3),
               round(float(np.mean(ents)), 3), round(float(np.mean(vls)), 4), round(vr, 2), round(vp, 2), n_done, len(pool),
               round(t_env, 2), round(t_upd, 2)]
        mf.write(",".join(map(str, row)) + "\n"); mf.flush()
        if st["updates"] % verbose_every == 0:
            print(f"upd {st['updates']} step {st['step']:,} sps {sps:.0f} | sanamsargui-n esreg {vr:+.1f} huuchin huulbariin esreg {vp:+.1f} "
                  f"| kl {kl:.4f} ent {np.mean(ents):.2f} lr {cfg['lr']:.1e} | orchin {t_env:.1f}s shinechlel {t_upd:.1f}s", flush=True)
        if st["updates"] % 200 == 0:
            save()
    save(); envs.close(); mf.close()
    log(f"sess duuslaa: {st['step']:,} alham, {st['updates']} update, sanamsargui-n esreg {vr:+.1f}")
    events.close()
    return model, cfg, st, pool


def act_fn(policy, greedy=False):
    # policy: "random" esvel suljee. Butsaah: (4,84,84) -> uildel
    if isinstance(policy, str):
        return lambda x: np.random.randint(18)
    dev = next(policy.parameters()).device
    def f(x):
        with torch.no_grad():
            logits = policy(torch.as_tensor(x[None], device=dev))[0][0]
        return int(logits.argmax()) if greedy else int(torch.distributions.Categorical(logits=logits).sample())
    return f


def play(pol_a, pol_b, games=5, greedy=False, frames=None):
    # 2 toglogchtoi Boxing: A (1-r tal) B-tei togloj A-giin onoonii zoruug butsaana
    fa, fb = act_fn(pol_a, greedy), act_fn(pol_b, greedy)
    env = BoxingDuel(render=frames is not None); out = []
    for _ in range(games):
        fs = FrameStack(2); x = fs.reset(env.reset()[0]); total, done = 0.0, False
        while not done:
            o, r, done, _, _ = env.step([fa(x[0]), fb(x[1])])
            total += r; x = fs.step(o, np.array([done, done]))
            if frames is not None:
                frames.append(env.render())
        out.append(total)
    return np.array(out)


def play_cpu(policy, games=3, greedy=False):
    # 1 toglogchtoi Atari Boxing: togloomiin ooriin CPU orsoldogchiin esreg (uran zohiolin PPO 94.6-tai haritsuulna)
    import ale_py
    gym.register_envs(ale_py)
    env = gym.make("ALE/Boxing-v5", obs_type="grayscale", frameskip=4, repeat_action_probability=0.25, full_action_space=True)
    f = act_fn(policy, greedy); out = []
    for _ in range(games):
        o, _ = env.reset(); fs = FrameStack(1); x = fs.reset(views(o)[:1]); total, done = 0.0, False
        while not done:
            o, r, term, trunc, _ = env.step(f(x[0]))
            done = term or trunc; total += r; x = fs.step(views(o)[:1], np.array([done]))
        out.append(total)
    env.close()
    return np.array(out)


if __name__ == "__main__":
    kind, learn, past, rand = slots(16, 0.25, 0.125)
    assert len(learn) == 26 and len(past) == 4 and len(rand) == 2 and set(learn) | set(past) | set(rand) == set(range(32))
    kind, learn, past, rand = slots(16, 0.0, 0.125)
    assert len(past) == 0 and len(learn) == 30
    print("ok", sum(p.numel() for p in ActorCritic().parameters()))
