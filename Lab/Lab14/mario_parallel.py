# Lab 14, Daalgavar 2: neg agentiig olon huvilj zereg toglui surgah.
# Ehlel: dgriff777/SuperMarioRL-iin 32 uyeiig toglodog pretrained MarioNET (ResNet + LSTM).
# Nemelt: LSTM-iin ard GRU (ehendee 0 nemelttei tul pretrained toglolt oorchlogdohgui).
# Surgalt: N worker process (4 ni) buh uyeiin orchnuudiig zereg alhuulna, 1 learner (GPU) tednii nuhtsul batch-aar surna.
# Zagvariin gargaltiig learner deer GPU-gaar buh orchind neg dor (batch) gargana: worker bolgon CPU deer zagvar ajilluulahgui.
import os, time, csv, math

# shortcut: numpy 2 + nes-py 8.2.1 / gym-super-mario-bros 7.4.0 uint8 overflow; drop when upstream fixes it
from nes_py._rom import ROM
from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
ROM.prg_rom_stop = property(lambda s: int(s.prg_rom_start) + int(s.prg_rom_size) * 1024)
ROM.chr_rom_stop = property(lambda s: int(s.chr_rom_start) + int(s.chr_rom_size) * 1024)
SuperMarioBrosEnv._x_position = property(lambda s: int(s.ram[0x6d]) * 0x100 + int(s.ram[0x86]))
SuperMarioBrosEnv._y_position = property(
    lambda s: 255 + (255 - int(s._y_pixel)) if s._y_viewport < 1 else 255 - int(s._y_pixel))
import numpy as np
np.bool8 = np.bool_  # old gym 0.26 checker uses it

import cv2
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp

STAGES = [f"{w}-{s}" for w in range(1, 9) for s in range(1, 5)]
# dgriff-iin CUSTOM_MOVEMENT (pretrained-iin 10 uildel)
ACTIONS = [["NOOP"], ["right"], ["right", "A"], ["right", "B"], ["right", "A", "B"], ["A"],
           ["left", "A"], ["left", "B"], ["left", "A", "B"], ["down"]]
STAGE_TIME = {1: [400, 400, 300, 300], 2: [400, 400, 300, 300], 3: [400, 300, 300, 300], 4: [400, 400, 300, 400],
              5: [300, 400, 300, 300], 6: [400, 400, 300, 300], 7: [400, 400, 300, 400], 8: [300, 400, 300, 400]}
# dgriff-iin test_env_data/obs_rms.pkl-ees unshsan dundaj, dispersi (pretrained ene normchlolood surgasan)
OBS_MEAN, OBS_STD = 88.85887367964793, math.sqrt(3658.130707887576 + 1e-8)
FRAMES, HIDDEN = 4, 512
PRETRAINED_URL = "https://github.com/dgriff777/SuperMarioRL/raw/main/trained_models/SuperMarioBros-v0.dat"


def process_frame(f):
    """dgriff-tei yag adil: tasdah, 100 -> 80 bolgoh, saaral. uint8 bolgoj hadgalna (rollout-iig 4 dahin bagasgana)"""
    f = f[15:-25, 43:-13]
    f = cv2.resize(cv2.resize(f, (100, 100), interpolation=cv2.INTER_AREA), (80, 80), interpolation=cv2.INTER_AREA)
    g = 0.2989 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


class MarioEnv:
    """Neg uyeiin orchin (dgriff-iin wrapper-uudtai adil). Ami aldah, tug, hugatsaa duusahad episode duusna,
    daraagiin reset pick_stage()-eer shine uye songono."""

    def __init__(self, pick_stage, tps=300, noop_max=30, seed=0, record=False, frontier=0.0):
        self.pick_stage, self.tps, self.noop_max = pick_stage, tps, noop_max
        self.rng = np.random.default_rng(seed)
        self.envs, self.env, self.stage = {}, None, None
        # frontier: episode-iin ene huvi ni uyeiin ehnees bish, ene orchin hamgiin hol hursen (amid, gazar deer)
        # tsegees ehelne (Go-Explore). Hund heseg dahin dahin oroldogdono; ugaasaa n ehnees ch toglono
        self.frontier, self.from_front, self.front_x, self.front_age = frontier, False, {}, {}
        self.real_done, self.record, self.rgb = True, record, []
        self.frames = 0
        self.noops = None  # togtmol noop-iin too (demo-g dahin toglulhad); None bol 0..noop_max sanamsargui

    def _raw(self, a):
        f, _, term, trunc, info = self.env.step(a)
        self.frames += 1
        if self.record and self.frames % 4 == 0:
            self.rgb.append(f[::2, ::2].copy())
        return f, term or trunc, info

    def reset(self):
        if self.real_done:
            self.stage = self.pick_stage()
            self.from_front = self.frontier > 0 and self.rng.random() < self.frontier
            key = (self.stage, self.from_front)
            if self.from_front:
                self.front_age[self.stage] = self.front_age.get(self.stage, 0) + 1
                if self.front_age[self.stage] > 300:  # 300 oroldlogod uragshlaagui: ondoo zamaar shine frontier haina
                    self.envs.pop(key, None)
            if key not in self.envs:
                env = JoypadSpace(gym_super_mario_bros.make(
                    f"SuperMarioBros-{self.stage}-v0", apply_api_compatibility=True), ACTIONS)
                base = env
                while not isinstance(base, SuperMarioBrosEnv):  # gym 0.26 EnvCompatibility unwrapped-iig nuudag
                    base = base.env
                self.envs[key] = (env, base)
                if self.from_front:
                    self.front_x[self.stage], self.front_age[self.stage] = 0, 0
            self.env, self.base = self.envs[key]
            self.last, _ = self.env.reset()  # nes-py reset: backup bga bol tuuniig sergeene
            self.real_done = False
        u = self.base
        self.lives = int(u._life)
        w, s = map(int, self.stage.split("-"))
        self.time_level = max(STAGE_TIME[w][s - 1] - self.tps, 0)
        for _ in range(int(self.rng.integers(0, self.noop_max + 1)) if self.noops is None else self.noops):
            self.last, done, _ = self._raw(0)
            if done:  # noop-iin uyd ukhsen: uyeiig ehnees n
                self.last, _ = self.env.reset()
                self.lives = int(u._life)
        self.max_x = int(u._x_position)
        self.buzz = []
        self.stack = [process_frame(self.last)] * FRAMES
        return np.stack(self.stack)

    def step(self, a):
        flag = life_lost = time_out = env_done = False
        for _ in range(4):  # frame skip 4
            f, env_done, info = self._raw(int(a))
            lives = int(info["life"])
            life_lost = lives < self.lives and lives != 255
            self.lives = lives
            flag = bool(info["flag_get"])
            time_out = info["time"] < self.time_level
            if env_done or life_lost or flag or time_out:
                break
        self.last = f
        done = env_done or life_lost or flag or time_out
        self.real_done = done  # neg uyeiin env ukhehed done ogdog tul uye bur ehnees ehelne
        x, y = int(info["x_pos"]), int(info["y_pos"])
        if x > 60000:
            x = 1
        u = self.base
        if (self.from_front and not done and x > self.front_x[self.stage] + 128 and int(u.ram[0x0E]) == 8
                and int(u.ram[0x1D]) == 0 and int(u._y_viewport) == 1):
            u._backup()  # amid, gazar deer zogsoj bui ene tsegiig daraagiin frontier episode-iin ehlel bolgono
            self.front_x[self.stage], self.front_age[self.stage] = x, 0
        r = float(min(max(x - self.max_x, 0), 30))
        self.max_x = max(self.max_x, x)
        if self.stage == "7-4":
            r = self._puzzle_7_4(x, y, r)
        elif self.stage in ("1-2", "4-2") and y > 254:  # warp zone-oor useren uye algasahaas sergiilne
            r = -1.0
        if y < 70:  # nuh ruu unaj baina
            r = -1.0
        if done:
            r = 30.0 if flag else -30.0
        self.stack = self.stack[1:] + [process_frame(f)]
        return np.stack(self.stack), r / 30.0, done, dict(flag=flag, x=x, stage=self.stage, real_done=self.real_done)

    def _puzzle_7_4(self, x, y, r):
        """7-4 toirog: zov zamaar yavbal togloomin dohio garna; dgriff ter dohiog +30 shagnalaar orluulsan"""
        b, n = self.buzz, self.frames
        if x < 1700:
            b.clear()
        if b and b[0] <= n - 400:
            b.clear()
        if 1700 < x < 1846 and y >= 191 and not b:
            b.append(n)
        elif 1903 <= x <= 1927 and y == 191 and len(b) == 1 and b[0] > n - 400:
            b.append("first")
        elif 1984 <= x <= 2080 and len(b) >= 2:
            if y == 127:
                if "main" not in b:
                    b.append("main")
            else:
                b.clear()
        elif 2114 <= x <= 2164 and y == 127 and len(b) == 3:
            b.append("last")
        elif 2200 < x <= 2440 and y >= 191 and len(b) == 4 and b[0] > n - 400:
            if {"first", "main", "last"} < set(b):
                r, self.max_x = 30.0, x
            b.clear()
        return r


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.conv2, self.conv3, self.conv4, self.conv5 = (nn.Conv2d(cout, cout, 3, 1, 1) for _ in range(4))

    def forward(self, x):
        x = F.max_pool2d(self.conv1(x), 3, 2, 1)
        x = x + self.conv3(F.relu(self.conv2(F.relu(x))))
        return x + self.conv5(F.relu(self.conv4(F.relu(x))))


class MarioNet(nn.Module):
    """Feature extractor: 3 ResBlock (80 -> 40 -> 20 -> 10), fc 3200 -> 512. Core: LSTM -> GRU. Toloogui: actor, critic."""

    def __init__(self, n_actions=len(ACTIONS)):
        super().__init__()
        chans = [FRAMES, 16, 32, 32]
        self.resnet_blocks = nn.ModuleList(ResBlock(a, b) for a, b in zip(chans, chans[1:]))
        self.fc = nn.Linear(3200, HIDDEN)
        self.lstm = nn.LSTMCell(HIDDEN, HIDDEN)
        self.gru = nn.GRUCell(HIDDEN, HIDDEN)
        self.gru_out = nn.Linear(HIDDEN, HIDDEN)
        nn.init.zeros_(self.gru_out.weight)  # ehend GRU-iin nemelt 0: pretrained-tai yag adil toglono
        nn.init.zeros_(self.gru_out.bias)
        self.actor_linear = nn.Linear(HIDDEN, n_actions)
        self.critic_linear = nn.Linear(HIDDEN, 1)

    def features(self, obs_u8):
        x = ((obs_u8.float() - OBS_MEAN) / OBS_STD).clamp(-10, 10)
        for b in self.resnet_blocks:
            x = b(x)
        return F.relu(self.fc(F.relu(x).flatten(1)))

    def core(self, feat, state, detach_critic=False):
        h, c, g = state
        h, c = self.lstm(feat, (h, c))
        g = self.gru(h, g)
        out = h + self.gru_out(g)
        v = self.critic_linear(out.detach() if detach_critic else out)  # detach: critic-iin gradient trunk-iig buzurgui
        return self.actor_linear(out), v.squeeze(-1), (h, c, g)

    @staticmethod
    def zero_state(batch=1, device="cpu"):
        return tuple(torch.zeros(batch, HIDDEN, device=device) for _ in range(3))


def load_pretrained(model, path):
    """dgriff-iin jingees taarah heseg buriig huulna; GRU shine tul ehnii init-eeree uldene"""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    own = model.state_dict()
    loaded = [k for k, v in sd.items() if k in own and own[k].shape == v.shape]
    model.load_state_dict({k: sd[k] for k in loaded}, strict=False)
    return loaded, [k for k in own if k not in loaded]


def stage_sampler(rng, ema, stages=STAGES):
    """Uye bur zaaval toglogdono: p = 0.5 * jigd + 0.5 * (1 - tug avah davtamj + 0.05). Jigd huvi ni
    pretrained-iin chadah uyeiig martahaas sergiilne (omnoh run-d zuvhun hund uyeer surahad muudsan)"""
    idx = [STAGES.index(s) for s in stages]

    def pick():
        w = 1.05 - np.asarray(ema[:], dtype=np.float64)[idx]
        p = 0.5 / len(idx) + 0.5 * w / w.sum()
        return stages[int(rng.choice(len(idx), p=p))]
    return pick


def vtrace(behav_logp, target_logp, rewards, discounts, values, bootstrap):
    """IMPALA V-trace (rho, c 1-eer taslana). Buh tensor (T, B). Actor-iin jin learner-ees 1-2 alham hotsorson ch zov"""
    rhos = torch.exp(target_logp - behav_logp).clamp(max=1.0)
    next_v = torch.cat([values[1:], bootstrap[None]])
    deltas = rhos * (rewards + discounts * next_v - values)
    acc, out = torch.zeros_like(bootstrap), []
    for t in reversed(range(len(deltas))):
        acc = deltas[t] + discounts[t] * rhos[t] * acc
        out.append(acc)
    vs = torch.stack(out[::-1]) + values
    next_vs = torch.cat([vs[1:], bootstrap[None]])
    return vs, rhos * (rewards + discounts * next_vs - values)


class Demos:
    """Behavior cloning: demonstration (ehleliin noop, uildliin daraalal, skip: ehnii hed alhmiig zaahgui)-uudiig orchnoor dahin toglulj (obs, uildel)
    bolgono. loss(): demo bureer daraagiin T alhmiig (toirch) avch cross-entropy bodno. LSTM/GRU tolov demo bureer
    chunk hoorond urgeljilne (truncated BPTT), demo duusahad 0 bolno"""

    def __init__(self, stage, demos, T, device, G=64):
        self.T, self.O, self.A = T, [], []
        for d in demos:
            env = MarioEnv(lambda: stage, tps=400)
            env.noops = d["noops"]
            obs = [env.reset()]
            for a in d["seq"]:
                o, _, done, info = env.step(a)
                obs.append(o)
            assert done and info["flag"], f"demo (noop {d['noops']}) tug avsangui"
            self.O.append(torch.from_numpy(np.stack(obs[:-1])).to(device))
            lab = torch.tensor(d["seq"], device=device)
            lab[:d.get("skip", 0)] = -100  # sanamsargui (sampling) toglosn ehnii hesgiin uildliig zaahgui
            self.A.append(lab)
        self.pos, self.k, self.G = [0] * len(demos), 0, G
        self.state = MarioNet.zero_state(len(demos), device)

    def loss(self, model):
        D = len(self.A)
        sel = [(self.k + j) % D for j in range(min(self.G, D))]  # alham bured G demo (eeljleed), GPU sanah oid bagtaana
        self.k = (self.k + self.G) % D
        A = [self.A[j] for j in sel]
        ar = torch.arange(self.T, device=A[0].device)
        idx = [(self.pos[j] + ar) % len(a) for j, a in zip(sel, A)]
        for j, i, a in zip(sel, idx, A):
            self.pos[j] = int(i[-1] + 1) % len(a)
        obs = torch.stack([self.O[j][i] for j, i in zip(sel, idx)])  # (G, T, 4, 80, 80)
        act = torch.stack([a[i] for a, i in zip(A, idx)])
        last = torch.stack([i == len(a) - 1 for a, i in zip(A, idx)]).float()
        feat = model.features(obs.flatten(0, 1)).view(len(idx), self.T, -1)
        state, logits = tuple(s[sel] for s in self.state), []
        for t in range(self.T):
            lg, _, state = model.core(feat[:, t], state)
            logits.append(lg)
            state = tuple(s * (1 - last[:, t])[:, None] for s in state)
        for full, s in zip(self.state, state):
            full[sel] = s.detach()
        lg = torch.stack(logits, 1).flatten(0, 1)
        act = act.flatten()
        ok = act >= 0
        if not ok.any():  # bugd zaahgui heseg bol loss 0
            return lg.sum() * 0, 1.0
        return F.cross_entropy(lg, act, ignore_index=-100), (lg.argmax(1) == act)[ok].float().mean().item()


def learn_step(model, opt, batch, device, gamma=0.99, ent_coef=0.01, v_coef=0.5, kl_coef=0.0, pg_coef=1.0, warmup=False,
               bc=None, bc_coef=1.0):
    """B rollout-iig neg dor: CNN-iig buh frame deer batch-aar, LSTM/GRU-g tsag tsagaar n ajilluulna.
    warmup=True: zuvhun critic surna (pretrained critic ene shine shagnaliin hemjeeniin tulhuur tohiruulagdaagui,
    shuud buh yumiig surgaval pretrained policy-g aldana)"""
    obs = torch.from_numpy(np.stack([b["obs"] for b in batch])).to(device)  # (B, T+1, 4, 80, 80)
    B, T1 = obs.shape[:2]
    feat = model.features(obs.flatten(0, 1)).view(B, T1, -1)
    state = tuple(torch.from_numpy(np.stack([b["state"] for b in batch])).to(device).view(B, 3, HIDDEN).unbind(1))
    done = torch.from_numpy(np.stack([b["done"] for b in batch])).to(device).float().T  # (T, B)
    logits, values = [], []
    for t in range(T1):
        lg, v, state = model.core(feat[:, t], state, detach_critic=warmup)
        logits.append(lg); values.append(v)
        if t < T1 - 1:
            state = tuple(s * (1 - done[t])[:, None] for s in state)  # episode duusval sanah oig arilgana
    logits, values = torch.stack(logits[:-1]), torch.stack(values)
    act = torch.from_numpy(np.stack([b["act"] for b in batch])).to(device).T
    rew = torch.from_numpy(np.stack([b["rew"] for b in batch])).to(device).T
    behav = torch.from_numpy(np.stack([b["logits"] for b in batch])).to(device).transpose(0, 1)
    logp = F.log_softmax(logits, -1)
    target_logp = logp.gather(-1, act[..., None]).squeeze(-1)
    behav_logp = F.log_softmax(behav, -1).gather(-1, act[..., None]).squeeze(-1)
    with torch.no_grad():
        vs, adv = vtrace(behav_logp, target_logp, rew, gamma * (1 - done), values[:-1], values[-1])
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)  # advantage normchlol: jijig batch-iin shuugian bagasgana
    pg = -(target_logp * adv).mean()
    v_loss = 0.5 * ((vs - values[:-1]) ** 2).mean()
    ent = -(logp.exp() * logp).sum(-1).mean()
    # KL(pretrained || odoogiin): rollout-iin uyd hadgalsan pretrained-iin logits-oos hol zailahiig torguulna
    ref = F.log_softmax(torch.from_numpy(np.stack([b["ref"] for b in batch])).to(device).transpose(0, 1), -1)
    kl = (ref.exp() * (ref - logp)).sum(-1).mean()
    loss = v_coef * v_loss if warmup else pg_coef * pg + v_coef * v_loss - ent_coef * ent + kl_coef * kl
    bc_loss, bc_acc = bc.loss(model) if bc is not None and not warmup else (torch.zeros((), device=device), 0.0)
    loss = loss + bc_coef * bc_loss
    opt.zero_grad()
    loss.backward()
    gn = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    return dict(pg=pg.item(), v=v_loss.item(), ent=ent.item(), kl=kl.item(), gn=float(gn), bc=bc_loss.item(), bc_acc=bc_acc)


def worker(rank, conn, ema, n_envs, seed, stages=STAGES, frontier=0.0):
    """Neg CPU process n_envs orchiig alhuulna. Main process-oos (alhmuud) avch, (obs, shagnal, done, info) butsaana.
    Zagvar ene process-t ajillahgui, tul CPU zuvhun emulator deer zartsuulagdana."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed + rank)
    envs = [MarioEnv(stage_sampler(rng, ema, stages), tps=300, seed=seed + rank * 100 + i, frontier=frontier)
            for i in range(n_envs)]
    while True:
        cmd, arg = conn.recv()
        if cmd == "close":
            break
        if cmd == "reset":
            conn.send((np.stack([e.reset() for e in envs]), [e.stage for e in envs]))
            continue
        obs, rew, done, infos = [], np.zeros(n_envs, np.float32), np.zeros(n_envs, bool), []
        for i, (e, a) in enumerate(zip(envs, arg)):
            o, rew[i], done[i], info = e.step(int(a))
            if done[i]:
                infos.append(info)
                o = e.reset()
            obs.append(o)
        conn.send((np.stack(obs), rew, done, infos, [e.stage for e in envs]))


def train(out, pretrained, resume=None, total_steps=10_000_000, hours=10.5, n_workers=4, envs_per_worker=4, T=32,
          lr=1e-5, ent_coef=0.0, kl_coef=1.0, warmup_updates=60, seed=1, log_every=60, ckpt_every=1200,
          stages=STAGES, frontier=0.0, teachers=None, pg_coef=1.0, v_coef=0.5, demos=None, demo_stage="8-4", bc_coef=1.0):
    """n_workers process (CPU) n_workers*envs_per_worker orchiig zereg alhuulna; learner (GPU) buh orchind neg dor
    zagvariin gargaltiig gargaj, T alhmiin tuuhiig tsugluulaad surna. Hugatsaa/alhmaar zogsono.
    stages/frontier: zovhon hund uyenuud deer, hund hesgees ni ehluulj surgah (specialist).
    teachers {uye: jin}: KL zangaa uye bureer ondoo bagshtai (distillation: pg_coef=0, busad uyed pretrained).
    demos: demo_stage-iin demonstration-uud; update bur behavior cloning loss nemne (ter uyeiig stages-aas hasna).
    pretrained n .pt baij bolno (omnoh run-iin shildeg agent): ehlel ba 0-r bagsh n ter bolno."""
    os.makedirs(out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    N = n_workers * envs_per_worker
    model = MarioNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, amsgrad=True)
    steps, updates, elapsed0 = 0, 0, 0.0
    ctx = mp.get_context("spawn")
    ema = ctx.Array("d", len(STAGES))
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        steps, updates, elapsed0 = ck["steps"], ck["updates"], ck["elapsed"]
        ema[:] = ck["ema"]
        warmup_updates = 0
        print(f"resume: {steps:,} alham, {elapsed0 / 3600:.2f} tsag")
    elif pretrained.endswith(".dat"):
        loaded, new = load_pretrained(model, pretrained)
        print(f"pretrained: {len(loaded)} tensor huulsan, shine: {new}")
    else:
        model.load_state_dict(torch.load(pretrained, map_location=device, weights_only=True))
    bc = Demos(demo_stage, demos, T, device) if demos else None
    # hodolgoongui bagsh: 0 = pretrained (KL zangaa, 32 uyiin chadvaraa martahgui), busad ni uyenii specialist
    paths = [pretrained] + sorted(set((teachers or {}).values()))
    refs = []
    for pth in paths:
        r = MarioNet().to(device)
        if pth.endswith(".dat"):
            load_pretrained(r, pth)
        else:
            r.load_state_dict(torch.load(pth, map_location=device, weights_only=True))
        refs.append(r.eval().requires_grad_(False))
    teacher_of = {s: paths.index(p) for s, p in (teachers or {}).items()}
    pipes, procs = [], []
    for r in range(n_workers):
        parent, child = ctx.Pipe()
        p = ctx.Process(target=worker, args=(r, child, ema, envs_per_worker, seed + 1000 * updates, stages, frontier),
                        daemon=True)
        p.start(); pipes.append(parent); procs.append(p)

    def vec_reset():
        for c in pipes:
            c.send(("reset", None))
        res = [c.recv() for c in pipes]
        return np.concatenate([r[0] for r in res]), [s for r in res for s in r[1]]

    def vec_step(act):
        for i, c in enumerate(pipes):
            c.send(("step", act[i * envs_per_worker:(i + 1) * envs_per_worker]))
        res = [c.recv() for c in pipes]
        return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
                np.concatenate([r[2] for r in res]), [i for r in res for i in r[3]], [s for r in res for s in r[4]])

    new_log = not (resume and os.path.exists(f"{out}/metrics.csv"))
    fcsv = open(f"{out}/metrics.csv", "a", newline="", encoding="utf-8")
    wr = csv.writer(fcsv)
    if new_log:
        wr.writerow(["hours", "steps", "sps", "updates", "pg", "v", "ent", "kl", "rollout_return", "flag_rate",
                     "stage_flag_mean"])
    t0 = time.time() - elapsed0
    last_log = last_ck = time.time()
    s_at_log, hist, life_ret, flags = steps, [], [], []
    (obs, cur), state = vec_reset(), MarioNet.zero_state(N, device)
    rstates = [MarioNet.zero_state(N, device) for _ in refs]
    try:
        while steps < total_steps and time.time() - t0 < hours * 3600:
            warm = updates < warmup_updates
            for g in opt.param_groups:
                g["lr"] = 3e-4 if warm else lr
            init = torch.cat(state, 1).cpu().numpy()
            O, A, R, D, L, RL = [obs], [], [], [], [], []
            for _ in range(T):
                with torch.no_grad():
                    x = torch.from_numpy(obs).to(device)
                    lg, _, state = model.core(model.features(x), state)
                    who = torch.tensor([teacher_of.get(s, 0) for s in cur], device=device)
                    rl = torch.zeros_like(lg)
                    for j, ref in enumerate(refs):
                        lj, _, rstates[j] = ref.core(ref.features(x), rstates[j])
                        rl = torch.where((who == j)[:, None], lj, rl)  # env bur ooriin uyeiin bagshiin logits
                    a = torch.multinomial(F.softmax(lg, 1), 1).squeeze(1)
                obs, r, d, infos, cur = vec_step(a.cpu().numpy())
                keep = torch.from_numpy(1.0 - d.astype(np.float32)).to(device)[:, None]
                state = tuple(s * keep for s in state)
                rstates = [tuple(s * keep for s in rs) for rs in rstates]
                A.append(a.cpu().numpy()); R.append(r); D.append(d); L.append(lg.cpu().numpy()); O.append(obs)
                RL.append(rl.cpu().numpy())
                for e in infos:
                    flags.append(e["flag"])
                    i = STAGES.index(e["stage"])
                    ema[i] = 0.97 * ema[i] + 0.03 * float(e["flag"])
            O, A, R, D, L, RL = np.stack(O), np.stack(A), np.stack(R), np.stack(D), np.stack(L), np.stack(RL)
            batch = [dict(obs=O[:, i], act=A[:, i], rew=R[:, i], done=D[:, i], logits=L[:, i], ref=RL[:, i],
                          state=init[i]) for i in range(N)]
            st = learn_step(model, opt, batch, device, ent_coef=ent_coef, kl_coef=kl_coef, pg_coef=pg_coef,
                            v_coef=v_coef, warmup=warm, bc=bc, bc_coef=bc_coef)
            hist.append(st)
            updates += 1
            steps += T * N
            life_ret.extend(R.sum(0).tolist())
            now = time.time()
            if now - last_log >= log_every:
                m = {k: np.mean([h[k] for h in hist]) for k in hist[0]}
                row = [round((now - t0) / 3600, 3), steps, round((steps - s_at_log) / (now - last_log)), updates,
                       round(m["pg"], 4), round(m["v"], 4), round(m["ent"], 3), round(m["kl"], 4),
                       round(float(np.mean(life_ret[-400:])), 3), round(float(np.mean(flags[-200:] or [0])), 3),
                       round(float(np.mean(ema[:])), 3)]
                wr.writerow(row); fcsv.flush()
                print("tsag {} alham {:,} sps {} update {} pg {} v {} ent {} kl {} rollout_return {} tug {} uye_tug {}"
                      .format(*row), "(critic warmup)" if warm else "", f"bc {m['bc']:.4f} acc {m['bc_acc']:.3f}" if bc else "", flush=True)
                hist, s_at_log, last_log = [], steps, now
            if now - last_ck >= ckpt_every:
                save(out, model, opt, steps, updates, now - t0, ema)
                last_ck = now
    finally:
        save(out, model, opt, steps, updates, time.time() - t0, ema)
        fcsv.close()
        for c in pipes:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
    print(f"duuslaa: {steps:,} alham, {updates} update, {(time.time() - t0) / 3600:.2f} tsag")
    return model


def save(out, model, opt, steps, updates, elapsed, ema):
    sd = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(dict(model=sd, opt=opt.state_dict(), steps=steps, updates=updates, elapsed=elapsed, ema=list(ema[:])),
               f"{out}/ckpt.pt")
    torch.save(sd, f"{out}/mario_gru.pt")
    torch.save(sd, f"{out}/snap_{int(elapsed / 60):04d}.pt")  # minut tutamd zagvar; daraa n 32 uye deer shalgaj sainiig songono


def eval_stage(args):
    """Greedy (argmax) toglolt neg uye deer, hamgiin ihdee 3 oroldlogoor. Tug avsan esekh, hed dehi oroldlogo, hamgiin hol x"""
    weights, stage, seed, gif, noops = args
    torch.set_num_threads(1)
    model = MarioNet()
    if weights.endswith(".dat"):
        load_pretrained(model, weights)
    else:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    env = MarioEnv(lambda: stage, tps=400, seed=seed, record=bool(gif))
    env.noops = noops  # togtmol noop: oroldlogo bur adilhan (greedy) tul neg amiar shalgasantai adil
    obs, state, life, best, steps, flag_life = env.reset(), MarioNet.zero_state(), 1, 0, 0, 0
    with torch.no_grad():
        while steps < 6000:
            logits, _, state = model.core(model.features(torch.from_numpy(obs)[None]), state)
            obs, r, done, info = env.step(int(logits.argmax()))
            steps += 1
            best = max(best, info["x"])
            if done:
                if info["flag"]:
                    flag_life = life
                if info["flag"] or life == 3:
                    break
                life += 1
                obs, state = env.reset(), MarioNet.zero_state()
    if gif:
        import imageio
        imageio.mimsave(gif, env.rgb[:900], duration=1 / 15, loop=0)
    return dict(stage=stage, flag=flag_life > 0, flag_life=flag_life, max_x=best, steps=steps)


def evaluate(weights, stages=STAGES, procs=4, seed=0, gifs=None, noops=None):
    """noops: uye bureer togtmol noop-iin jagsaalt (None bol sanamsargui 0..30)"""
    gifs = gifs or {}
    jobs = [(weights, s, seed + i, gifs.get(s), noops[i] if noops else None) for i, s in enumerate(stages)]
    with mp.get_context("spawn").Pool(procs) as pool:
        return pool.map(eval_stage, jobs)
