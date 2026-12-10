# Mario PPO: oorsdoo bichsen PPO (PyTorch). Neg agent 32 uye deer, uyeiig TD aldaagaar erembelj songono. Kaggle deer sessuudeer surgana.
import os, time, glob, shutil, collections
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from mario_env import MarioGymnasium, ACTIONS

STAGES = [f"{w}-{s}" for w in range(1, 9) for s in range(1, 5)]  # 1-1 ... 8-4
# ehnii 14 bagana 1, 2-r sessiinhtei ijil; suuliin 6-g 3-r sessees nemsen
COLS = ["update", "global_step", "sps", "lr", "ent_coef", "n_unlocked", "ep_return", "x_pos", "flag_rate_all", "flag_rate_new",
        "kl", "clipfrac", "entropy", "v_loss", "flag32", "n50", "stuck_rate", "ep_len", "t_env", "t_upd"]


def make_env(stuck_steps, flag_bonus, stages=STAGES):
    def thunk():
        return MarioGymnasium(stages=stages, stuck_steps=stuck_steps, flag_bonus=flag_bonus)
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


def load_weights(model, sd):
    # Huuchin (7 uildeltei) jing shine uildeltei suljeend achaalna: huuchin uildluudiin jin hevee,
    # shine uildliin logit = huuchin hamgiin baga bias - 2 (ehendee barag songogdohgui). Butsaah: huuchin uildliin too esvel 0
    old = sd["actor.weight"].shape[0]
    new = model.actor.weight.shape[0]
    if old == new:
        model.load_state_dict(sd); return 0
    sd = dict(sd); w, b = sd.pop("actor.weight"), sd.pop("actor.bias")
    model.load_state_dict(sd, strict=False)
    with torch.no_grad():
        model.actor.weight.zero_(); model.actor.weight[:old] = w
        model.actor.bias.fill_(float(b.min()) - 2.0); model.actor.bias[:old] = b
    return old


def stage_probs(prio, seen, beta, uniform):
    # Uyeiig songoh magadlal. Prioritized replay-iin sanaa uyeiin tuvshind: TD aldaa (|advantage|) ih uye deer surah zuil ih.
    # Erembeer: P ~ (1/rank)^(1/beta). Deer ni jigd huviig holij, yamar ch uyeiig orhihgui.
    n = len(prio)
    if not seen.all():
        return np.full(n, 1.0 / n)  # buh uyeiig neg udaa uztel jigd
    rank = np.empty(n)
    rank[np.argsort(-prio, kind="stable")] = np.arange(1, n + 1)
    p = (1.0 / rank) ** (1.0 / beta)
    return (1 - uniform) * p / p.sum() + uniform / n


class Controller:
    # hyanaltiin dureem: KL-eer lr-iig, entropy-oor ent_coef-iig tohiruulna
    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log

    # 1-r sess: x_pos zogsoход lr buuruulah dureem lr-iig 1e-5 bolgoj surahiig zogsooson tul hassan.
    # 3-r sess: curriculum-iin "shine uye -> lr butsaah" baihgui bolson tul KL baga uyd lr-iig aajmaar osgodog bolgov.
    def after_update(self, kl, entropy):
        c = self.cfg
        if kl > c["kl_high"]:
            c["lr"] = max(c["lr_min"], c["lr"] * 0.7)
            self.log(f"KL {kl:.4f} > {c['kl_high']}: lr -> {c['lr']:.2e}")
        elif kl < c["kl_low"]:
            c["lr"] = min(c["lr_max"], c["lr"] * 1.05)  # metrics.csv-iin lr baganad haragdana
        if entropy < c["entropy_low"] and c["ent_coef"] < 0.05:
            c["ent_coef"] = round(c["ent_coef"] * 1.5, 5)
            self.log(f"entropy {entropy:.3f} baga: ent_coef -> {c['ent_coef']}")


def train(out_dir, budget_hours, n_envs=None, device=None, max_updates=None, verbose_every=10, overrides=None, stages=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    n_envs = n_envs or max(16, 4 * os.cpu_count())  # emulator ni hurdnii saatal: CPU-iin toond taaruulna
    stages = list(stages or STAGES)  # mergeshsen agent: 32 uyeiin zovhon heseg deer surgana
    S = len(stages)
    # omnoh sessiin tolov baival tendees urgeljluulne (hamgiin ih alhamtai ppo_state.pt)
    prev = sorted(glob.glob("/kaggle/input/**/ppo_state.pt", recursive=True) + glob.glob(os.path.join(out_dir, "ppo_state.pt")),
                  key=lambda p: torch.load(p, map_location="cpu", weights_only=False)["st"]["global_step"])
    ck = torch.load(prev[-1], map_location="cpu", weights_only=False) if prev else None
    ck_stages = ck["st"].get("stages", STAGES) if ck else stages
    if prev and ck_stages == stages:  # oor uyeiin bagts bol huuchin metrics-iig huulahgui
        for f in ("metrics.csv", "events.log", "stage_hist.csv"):
            src, dst = os.path.join(os.path.dirname(prev[-1]), f), os.path.join(out_dir, f)
            if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy(src, dst)
    events = open(os.path.join(out_dir, "events.log"), "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); events.write(line + "\n"); events.flush()

    cfg = dict(lr=1e-4, lr_min=3e-5, lr_max=2e-4, gamma=0.95, gae_lambda=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.5,
               n_steps=128, epochs=4, minibatches=8, max_grad_norm=0.5,
               kl_high=0.03, kl_low=0.01, kl_stop=0.045, entropy_low=0.3,
               stuck_steps=150, flag_bonus=5.0, prio_beta=1.0, prio_uniform=0.3, prio_ema=0.1, stat_ema=0.05)
    st = dict(global_step=0, updates=0, n_unlocked=S)
    model = ActorCritic(len(ACTIONS)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=1e-5)

    if prev:
        s = ck  # oorsdiin hadgalsan file
        grown = load_weights(model, s["model"])
        if grown:
            log(f"uildel {grown} -> {len(ACTIONS)}: shine uildliin magadlal bagaas ehelne, Adam-iin tolov shineer")
        else:
            opt.load_state_dict(s["opt"])
        cfg.update(s["cfg"]); st.update(s["st"])
        if ck_stages != stages:  # uyeiin statistikiig nereer ni shiljuulne
            for k in ("s_n", "s_flag", "s_x", "s_prio", "s_seen"):
                if k in st:
                    st[k] = [st[k][ck_stages.index(n)] if n in ck_stages else 0 for n in stages]
            log(f"uyeiin bagts oorchlogdov: {len(ck_stages)} -> {stages}")
        log(f"urgeljluulj bna: {prev[-1]} alham {st['global_step']:,}, lr {cfg['lr']:.2e}")
    if overrides:
        # hadgalsan cfg shine utgiig darahgui baihaar achaalsnii daraa oorchilno
        changed = {k: (cfg.get(k), v) for k, v in overrides.items() if cfg.get(k) != v}
        cfg.update(overrides)
        if changed:
            log("tohirgoo oorchlov: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in changed.items()))
    if "s_n" not in st:
        log(f"buh {S} uye neegdev (omno ni {st['n_unlocked']}). Uyeiig TD aldaagaar erembelj songono, "
            f"tugnii shagnal +{cfg['flag_bonus']}, {cfg['stuck_steps']} alham ahitsgui bol episode duusna")
    st["n_unlocked"], st["stages"] = S, stages
    # uye buriin statistik: episode-iin too, tug hursen huvi (EMA), x_pos (EMA), |advantage| (EMA)
    s_n = np.array(st.get("s_n", [0] * S), dtype=np.int64)
    s_flag, s_x, s_prio = (np.array(st.get(k, [0.0] * S), dtype=np.float64) for k in ("s_flag", "s_x", "s_prio"))
    s_seen = np.array(st.get("s_seen", [False] * S), dtype=bool)
    ctrl = Controller(cfg, log)

    def save():
        st.update(s_n=s_n.tolist(), s_flag=s_flag.tolist(), s_x=s_x.tolist(), s_prio=s_prio.tolist(), s_seen=s_seen.tolist())
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), cfg=cfg, st=st), os.path.join(out_dir, "ppo_state.pt"))

    envs = gym.vector.AsyncVectorEnv([make_env(cfg["stuck_steps"], cfg["flag_bonus"], stages) for _ in range(n_envs)],
                                     autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    probs = stage_probs(s_prio, s_seen, cfg["prio_beta"], cfg["prio_uniform"])
    envs.call("set_weights", probs)
    fs = FrameStack(n_envs)
    obs = fs.reset(envs.reset()[0])

    metrics_path = os.path.join(out_dir, "metrics.csv")
    if os.path.exists(metrics_path):
        lines = open(metrics_path, encoding="utf-8").read().splitlines()
        if lines and lines[0] != ",".join(COLS):  # huuchin 14 baganatai file: shine baganuudiig hooson utgaar nemne
            pad = "," * (len(COLS) - len(lines[0].split(",")))
            with open(metrics_path, "w", encoding="utf-8") as f:
                f.write("\n".join([",".join(COLS)] + [l + pad for l in lines[1:]]) + "\n")
    else:
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write(",".join(COLS) + "\n")
    mf = open(metrics_path, "a", encoding="utf-8")
    hist_path = os.path.join(out_dir, "stage_hist.csv")
    if not os.path.exists(hist_path):
        with open(hist_path, "w", encoding="utf-8") as f:
            f.write("update,global_step,stage,episodes,flag,x_pos,td_err,prob\n")

    def write_hist():
        with open(hist_path, "a", encoding="utf-8") as f:
            for i, name in enumerate(stages):
                f.write(f"{st['updates']},{st['global_step']},{name},{s_n[i]},{s_flag[i]:.3f},{s_x[i]:.0f},{s_prio[i]:.4f},{probs[i]:.4f}\n")

    recent = collections.deque(maxlen=400)        # (return, x_pos, flag, urt, stuck)
    ep_ret, ep_len = np.zeros(n_envs), np.zeros(n_envs, dtype=np.int64)
    t_end = time.time() + budget_hours * 3600
    T, N = cfg["n_steps"], n_envs
    b_obs = torch.zeros((T, N, 4, 84, 84), dtype=torch.uint8, device=device)
    b_act = torch.zeros((T, N), dtype=torch.long, device=device)
    b_stage = torch.zeros((T, N), dtype=torch.long, device=device)
    b_logp, b_rew, b_done, b_val = (torch.zeros((T, N), device=device) for _ in range(4))
    next_obs = torch.as_tensor(obs, device=device)
    next_done = torch.zeros(N, device=device)
    cpu = device == "cpu"

    while time.time() < t_end and (max_updates is None or st["updates"] < max_updates):
        t0, t_env = time.time(), 0.0
        for g in opt.param_groups:
            g["lr"] = cfg["lr"]
        if cpu:
            torch.set_num_threads(1)  # rollout: CPU-g emulator-uud ashiglana
        # ---- rollout ----
        for t in range(T):
            b_obs[t], b_done[t] = next_obs, next_done
            with torch.no_grad():
                logits, v = model(next_obs)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            b_act[t], b_logp[t], b_val[t] = a, dist.log_prob(a), v
            te = time.time()
            o, r, term, trunc, info = envs.step(a.cpu().numpy())
            t_env += time.time() - te
            done = np.logical_or(term, trunc)
            sid = np.array(info["sid"])  # ene alham ali uyed hiigdsen
            b_rew[t] = torch.as_tensor(r, device=device, dtype=torch.float32)
            ep_ret += r; ep_len += 1
            for i in np.nonzero(done)[0]:
                fi = info["final_info"] if "final_info" in info else info
                k = int(fi["sid"][i]); sid[i] = k  # info["sid"] ni daraagiin episode-iin uye bolson baina
                x, flag = int(fi["x_pos"][i]), bool(fi["flag_get"][i])
                recent.append((ep_ret[i], x, flag, ep_len[i], bool(fi["stuck"][i]))); ep_ret[i] = 0; ep_len[i] = 0
                s_n[k] += 1
                w = max(cfg["stat_ema"], 1.0 / s_n[k])  # ehnii 20 episode: engiin dundaj, daraa ni EMA
                s_flag[k] += w * (flag - s_flag[k]); s_x[k] += w * (x - s_x[k])
            b_stage[t] = torch.as_tensor(sid, device=device)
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
            # uye buriin TD aldaa: ene rollout-d tuhain uyed hiigdsen alhmuudiin dundaj |advantage|
            for k in torch.unique(b_stage).tolist():
                e = adv[b_stage == k].abs().mean().item()
                s_prio[k] = e if not s_seen[k] else s_prio[k] + cfg["prio_ema"] * (e - s_prio[k])
                s_seen[k] = True
        # ---- PPO update ----
        tu = time.time()
        if cpu:
            torch.set_num_threads(os.cpu_count())  # update-iin uyd emulator-uud zogsson baina
        f_obs, f_act, f_logp = b_obs.reshape(-1, 4, 84, 84), b_act.reshape(-1), b_logp.reshape(-1)
        f_adv, f_ret = adv.reshape(-1), ret.reshape(-1)
        idx = np.arange(T * N); mb = T * N // cfg["minibatches"]
        kls, clips, ents, vls = [], [], [], []
        for _ in range(cfg["epochs"]):
            np.random.shuffle(idx); ek = []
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
                    ek.append(((ratio - 1) - (logp - f_logp[j])).mean().item())
                    clips.append(((ratio - 1).abs() > cfg["clip"]).float().mean().item())
                ents.append(ent.item()); vls.append(vl.item())
            kls += ek
            if np.mean(ek) > cfg["kl_stop"]:  # bodlogo hetersen: uldsen epoch-iig algasna
                break
        st["updates"] += 1
        t_upd = time.time() - tu
        # ---- hyanalt ----
        probs = stage_probs(s_prio, s_seen, cfg["prio_beta"], cfg["prio_uniform"])
        envs.call("set_weights", probs)
        kl, ent_m = float(np.mean(kls)), float(np.mean(ents))
        rec = np.array(recent, dtype=np.float64) if recent else np.zeros((1, 5))
        flag32, n50 = float(s_flag.mean()), int((s_flag >= 0.5).sum())  # hyanaltiin gol too: 32 uyeiin dundaj tug huvi
        sps = T * N / (time.time() - t0)
        row = [st["updates"], st["global_step"], round(sps), f"{cfg['lr']:.2e}", cfg["ent_coef"], S,
               round(rec[:, 0].mean(), 3), round(rec[:, 1].mean()), round(rec[:, 2].mean(), 3), "",
               round(kl, 5), round(float(np.mean(clips)), 3), round(ent_m, 3), round(float(np.mean(vls)), 4),
               round(flag32, 4), n50, round(rec[:, 4].mean(), 3), round(rec[:, 3].mean()), round(t_env, 2), round(t_upd, 2)]
        mf.write(",".join(map(str, row)) + "\n"); mf.flush()
        if st["updates"] % verbose_every == 0:
            top = ",".join(stages[i] for i in np.argsort(-probs)[:3])
            print(f"upd {st['updates']} step {st['global_step']:,} sps {sps:.0f} | tug32 {flag32:.3f} (>=50%: {n50} uye) "
                  f"| x {rec[:, 1].mean():.0f} zogsolt {rec[:, 4].mean():.0%} | kl {kl:.4f} ent {ent_m:.2f} lr {cfg['lr']:.1e} | ih songoj bui: {top}", flush=True)
        ctrl.after_update(kl, ent_m)
        if st["updates"] % 100 == 0:
            write_hist()
        if st["updates"] % 200 == 0:
            save()
    write_hist(); save()
    envs.close(); mf.close()
    log(f"sess duuslaa: niit {st['global_step']:,} alham, {st['updates']} update, tug32 {s_flag.mean():.3f}, >=50% tugtai {int((s_flag >= 0.5).sum())} uye")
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


if __name__ == "__main__":
    # stage_probs-iin shalgalt
    m = ActorCritic(8); sd = ActorCritic(7).state_dict()
    assert load_weights(m, sd) == 7 and torch.equal(m.actor.weight[:7], sd["actor.weight"]) and m.actor.bias[7] < sd["actor.bias"].min()
    p = stage_probs(np.array([0.1, 0.9, 0.5]), np.array([True] * 3), 1.0, 0.3)
    assert abs(p.sum() - 1) < 1e-9 and p[1] > p[2] > p[0] > 0.3 / 3 - 1e-9
    assert np.allclose(stage_probs(np.zeros(3), np.array([True, False, True]), 1.0, 0.3), 1 / 3)
    print("ok", p.round(3))
