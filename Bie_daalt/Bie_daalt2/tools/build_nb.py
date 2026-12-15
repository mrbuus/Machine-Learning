"""Бие даалт 2-ын notebook-ийг үүсгэнэ. Аргумент: гаралтын .ipynb зам."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Бие даалт 2 — Deep Knowledge Tracing: хэрэгжүүлэлт ба дахин шалгалт

**F.CSM308 Машин сургалт** · B231910012, Б. Өсөхбаяр

Үндэслэсэн өгүүлэл: C. Piech нар, *Deep Knowledge Tracing*, NeurIPS 2015 ([arXiv:1506.05908](https://arxiv.org/abs/1506.05908)).
Онолын хэсэг нь Бие даалт 1-ийн өгүүлэлд бий. Энэ notebook нь тэнд «дараагийн туршилт» гэж үлдээсэн асуултуудад хариулна.

| # | Туршилт | Асуулт |
|---|---|---|
| E1 | Давталт | Зохиогчдын нийтэлсэн файл дээр өгүүллийн 0.86 AUC гарах уу? |
| E2 | Цэвэр өгөгдөл | Давхардлыг арилгаж, **жинхэнэ цаг хугацааны дарааллаар** сургавал AUC хэд болох вэ? |
| E3 | Эрэмбийн нөлөө | Ижил өгөгдлийг зөвхөн чадвараар эрэмбэлэхэд AUC хэрхэн өөрчлөгдөх вэ? |
| E4 | DKT+ | Тогтворгүй таамаглалыг регуляризацаар засаж болох уу? |
| E5 | 5-fold CV | Өгүүллийн үнэлгээний аргаар үр дүн тогтвортой юу? |
| E6 | Өгөгдлийн хэмжээ | DKT хэдэн хариултаас суурь загваруудыг давах вэ? |
| E7 | Тайлбар | Чадвар хоорондын нөлөө $J_{ij}$ ба нэг сурагчийн мэдлэгийн явц |

Сургасан загварыг төгсгөлд нь хадгална. `CS308_BD2_demo_B231910012.ipynb` нь түүнийг ачаалж шууд ашиглана.
**Runtime:** CPU дээр ~20 минут. GPU шаардлагагүй.
""")

code(r"""
import os, io, json, time, random, base64, zipfile, itertools, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = 42
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QUICK = os.environ.get("DKT_QUICK") == "1"     # кодоо шалгахад: бүх туршилтыг товчилно
FIG = "figs"; os.makedirs(FIG, exist_ok=True)
def savefig(name):
    plt.savefig(f"{FIG}/{name}.png", dpi=160, bbox_inches="tight"); plt.show()
print("device:", DEVICE, "| torch", torch.__version__, "| QUICK =", QUICK)
""")

md(r"""
## 1. Өгөгдөл

Хоёр хувилбар ашиглана.

* **A — зохиогчдын файл** (`builder_train/test.csv`, [GitHub](https://github.com/chrispiech/DeepKnowledgeTracing)). Өгүүллийн үр дүн үүн дээр гарсан.
* **B — цэвэр өгөгдөл.** ASSISTments 2009–2010 *skill builder*-ийн `corrected` хувилбар. Чадваргүй мөр ба олон чадвартай бодлогын давхардсан мөрийг (`order_id` давхардсан) хасаж, сурагч бүрийн хариултыг `order_id`-аар буюу **жинхэнэ цаг хугацааны дарааллаар** эрэмбэлнэ.
""")

code(r"""
DATA = "dkt_data"; os.makedirs(DATA, exist_ok=True)
A_URL = "https://raw.githubusercontent.com/chrispiech/DeepKnowledgeTracing/master/data/assistments/"
B_URL = "http://base.ustc.edu.cn/data/ASSISTment/2009_skill_builder_data_corrected.zip"
B_CSV = os.path.join(DATA, "skill_builder_data_corrected.csv")

for name in ["builder_train.csv", "builder_test.csv"]:
    if not os.path.exists(os.path.join(DATA, name)):
        urllib.request.urlretrieve(A_URL + name, os.path.join(DATA, name))
if not os.path.exists(B_CSV):
    with urllib.request.urlopen(B_URL) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA)

def load_authors(path):
    # 3 мөр = 1 сурагч: урт / чадварын таг / зөв эсэх
    with open(path, encoding="utf-8") as f:
        lines = [l.strip().rstrip(",") for l in f]
    seqs = []
    for i in range(0, len(lines) - 2, 3):
        q = np.array([int(x) for x in lines[i + 1].split(",") if x], dtype=np.int64)
        a = np.array([int(x) for x in lines[i + 2].split(",") if x], dtype=np.int64)
        seqs.append((q, a))
    return seqs

A_train_all = load_authors(os.path.join(DATA, "builder_train.csv"))
A_test_all  = load_authors(os.path.join(DATA, "builder_test.csv"))

raw = pd.read_csv(B_CSV, encoding="latin-1", low_memory=False,
                  usecols=["order_id", "user_id", "skill_id", "skill_name", "correct"])
clean = (raw.dropna(subset=["skill_id"]).drop_duplicates("order_id")
            .sort_values(["user_id", "order_id"]))
skill_ids = np.sort(clean.skill_id.unique())
sid2idx = {s: i for i, s in enumerate(skill_ids)}
SKILL = clean.drop_duplicates("skill_id").set_index("skill_id").skill_name.reindex(skill_ids).tolist()
SKILL = [n.strip() if isinstance(n, str) else f"Skill {int(i)}" for n, i in zip(SKILL, skill_ids)]   # нэг чадвар нэргүй
clean["q"] = clean.skill_id.map(sid2idx)
B_all = [(g.q.values.astype(np.int64), g.correct.values.astype(np.int64))
         for _, g in clean.groupby("user_id", sort=True)]
print(f"Эх CSV: {len(raw)} мөр, {raw.user_id.nunique()} сурагч · чадваргүй {raw.skill_id.isna().sum()} мөр · "
      f"давхардсан order_id {raw.order_id.duplicated().sum()} · чадвараар эрэмбэлэгдсэн: {raw.skill_id.dropna().is_monotonic_increasing}")
""")

code(r"""
def describe(seqs):
    seqs = [s for s in seqs if len(s[0]) >= 2]
    lens = np.array([len(q) for q, _ in seqs])
    same = np.concatenate([q[1:] == q[:-1] for q, _ in seqs]).mean()
    multi = [q for q, _ in seqs if len(np.unique(q)) > 1]
    sorted_ = np.mean([np.all(q[1:] >= q[:-1]) for q in multi])
    return {"сурагч": len(seqs), "хариулт": int(lens.sum()),
            "чадвар": len(np.unique(np.concatenate([q for q, _ in seqs]))),
            "зөв хувь": round(float(np.concatenate([a for _, a in seqs]).mean()), 3),
            "урт (медиан)": int(np.median(lens)), "урт (их)": int(lens.max()),
            "өмнөхтэй ижил чадвар": f"{same:.1%}", "чадвараар эрэмбэлэгдсэн сурагч": f"{sorted_:.1%}"}

data_stats = pd.DataFrame({"A: зохиогчдын файл": describe(A_train_all + A_test_all),
                           "B: цэвэр, цаг хугацааны": describe(B_all)})
data_stats
""")

md(r"""
**Ажиглалт.** A файлд сурагч бүрийн хариулт чадварын дугаараар 100% эрэмбэлэгдсэн. Эх CSV өөрөө чадвараар эрэмбэлэгдсэн байгаа нь үүний шалтгаан. Өөрөөр хэлбэл A дахь «дараалал» нь чадвар хооронд цаг хугацааны дараалал биш. B-д жинхэнэ дарааллыг `order_id`-аар сэргээсэн.
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for name, S, c in [("A", A_train_all + A_test_all, "tab:gray"), ("B", B_all, "tab:blue")]:
    lens = np.array([len(q) for q, _ in S if len(q) >= 2])
    ax[0].hist(lens, bins=np.logspace(0, 4, 40), alpha=.6, label=name, color=c)
ax[0].set_xscale("log"); ax[0].set_title("Сурагчийн дарааллын урт"); ax[0].set_xlabel("хариултын тоо (log)"); ax[0].legend()
cnt = np.bincount(np.concatenate([q for q, _ in B_all]), minlength=len(SKILL))
top = np.argsort(-cnt)[:12]
ax[1].barh([SKILL[i][:34] for i in top][::-1], cnt[top][::-1], color="tab:blue")
ax[1].set_title("B: хамгийн их хариулттай 12 чадвар"); ax[1].tick_params(axis="y", labelsize=7)
acc = np.bincount(np.concatenate([q for q, _ in B_all]), weights=np.concatenate([a for _, a in B_all]),
                  minlength=len(SKILL)) / np.maximum(cnt, 1)
ax[2].hist(acc[cnt > 0], bins=25, color="tab:blue"); ax[2].set_title("B: чадвар тус бүрийн зөв хувь")
plt.tight_layout(); savefig("data_overview")
""")

md(r"""
**Хуваалт.** A-д зохиогчдын train/test хуваалтыг хадгална. B-д сурагчаар 80/20 хуваана. Аль алинд train-ийн 10% сурагчийг validation (early stopping, гиперпараметр сонгох) болгоно. Test-ийг зөвхөн эцсийн үнэлгээнд ашиглана.
""")

code(r"""
def split_val(train, seed=SEED):
    train = [s for s in train if len(s[0]) >= 2]
    perm = np.random.default_rng(seed).permutation(len(train))
    n_val = len(train) // 10
    return [train[i] for i in perm[n_val:]], [train[i] for i in perm[:n_val]]

A_tr, A_va = split_val(A_train_all)
A_te = [s for s in A_test_all if len(s[0]) >= 2]
A_M = 1 + max(int(q.max()) for q, _ in A_train_all + A_test_all)

B_ok = [s for s in B_all if len(s[0]) >= 2]
perm = np.random.default_rng(SEED).permutation(len(B_ok))
n_te = len(B_ok) // 5
B_te = [B_ok[i] for i in perm[:n_te]]
B_tr, B_va = split_val([B_ok[i] for i in perm[n_te:]])
B_M = len(SKILL)
n_ans = lambda S: sum(len(q) for q, _ in S)
for n, (tr, va, te, M) in {"A": (A_tr, A_va, A_te, A_M), "B": (B_tr, B_va, B_te, B_M)}.items():
    print(f"{n}: M={M} · train {len(tr)}/{n_ans(tr)} · val {len(va)}/{n_ans(va)} · test {len(te)}/{n_ans(te)}  (сурагч/хариулт)")
""")

md(r"""
## 2. Суурь загварууд

Бүх загвар ижил зорилтыг таамаглана: сурагчийн эхний хариултаас бусад бүх $a_{t+1}$.

* **Marginal** — чадвар бүрийн дундаж зөв хувь.
* **Сүүлийн хариулт** — тухайн чадварын өмнөх хариултыг давтана, байхгүй бол 0.5. Сургагдах параметргүй.
* **BKT** — чадвар бүрт $(P(L_0), T, G, S)$. Train дээрх log-likelihood-ийг grid search-ээр хамгийн их болгоно.
* **PFA** — логистик регресс: $\operatorname{logit} p = \beta_q + \gamma_q \log(1+s_q) + \rho_q \log(1+f_q)$.
""")

code(r"""
def targets(seqs):
    return np.concatenate([a[1:] for _, a in seqs])

def marginal_predict(train, test, M):
    q = np.concatenate([q for q, _ in train]); a = np.concatenate([a for _, a in train])
    p = (np.bincount(q, weights=a, minlength=M) + 1) / (np.bincount(q, minlength=M) + 2)
    return targets(test), p[np.concatenate([q[1:] for q, _ in test])]

def last_answer_predict(train, test, M):
    y, p = [], []
    for q, a in test:
        last = {}
        for t in range(len(q)):
            if t > 0:
                y.append(a[t]); p.append(last.get(q[t], 0.5))
            last[q[t]] = a[t]
    return np.array(y), np.array(p)

def pfa_features(seqs, M, skip_first=True):
    rows, cols, vals, y, r = [], [], [], [], 0
    for q, a in seqs:
        s = np.zeros(M); f = np.zeros(M)
        for t in range(len(q)):
            k = q[t]
            if t > 0 or not skip_first:
                rows += [r, r, r]; cols += [k, M + k, 2 * M + k]
                vals += [1.0, np.log1p(s[k]), np.log1p(f[k])]
                y.append(a[t]); r += 1
            if a[t]: s[k] += 1
            else:    f[k] += 1
    return sparse.csr_matrix((vals, (rows, cols)), shape=(r, 3 * M)), np.array(y)

def pfa_predict(train, test, M):
    X_tr, y_tr = pfa_features(train, M, skip_first=False)
    X_te, y_te = pfa_features(test, M)
    return y_te, LogisticRegression(C=1.0, max_iter=3000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
""")

code(r"""
GRID = np.array(list(itertools.product(
    [0.1, 0.3, 0.5, 0.7, 0.9],      # P(L0)
    [0.02, 0.05, 0.1, 0.2, 0.35],   # T
    [0.1, 0.2, 0.3],                # G
    [0.05, 0.1, 0.2, 0.3])))        # S
EPS = 1e-6

def bkt_update(L, o, G, S):
    # 1-p-г (1-L)(1-G) + L·S гэж шууд тооцно: 1 - p гэж хасвал L≈1 үед бөөрөнхийлөлтийн
    # алдаа буруу хариулт бүрт ~(1-S-G)/S дахин өсөж P(L) > 1 болдог.
    p = L * (1 - S) + (1 - L) * G
    q = (1 - L) * (1 - G) + L * S
    return (p if o else q), (L * (1 - S) / p if o else L * S / q)

def bkt_fit(train, M):
    params = np.tile([0.5, 0.1, 0.2, 0.1], (M, 1))
    runs = {k: [] for k in range(M)}
    for q, a in train:
        for k in np.unique(q):
            runs[k].append(a[q == k])
    L0, T, G, S = GRID.T
    for k, obs_list in runs.items():
        if not obs_list:
            continue
        ll = np.zeros(len(GRID))
        for obs in obs_list:                     # grid-ийн бүх мөрийг нэг дор тооцно
            L = L0.copy()
            for o in obs:
                lik, post = bkt_update(L, o, G, S)
                ll += np.log(lik)
                L = np.clip(post + (1 - post) * T, EPS, 1 - EPS)
        params[k] = GRID[np.argmax(ll)]
    return params

def bkt_predict(train, test, M):
    params = bkt_fit(train, M)
    y, p_out = [], []
    for q, a in test:
        Lk = params[:, 0].copy()
        for t in range(len(q)):
            k = q[t]; _, T, G, S = params[k]
            if t > 0:
                y.append(a[t]); p_out.append(Lk[k] * (1 - S) + (1 - Lk[k]) * G)
            _, post = bkt_update(Lk[k], a[t], G, S)
            Lk[k] = min(max(post + (1 - post) * T, EPS), 1 - EPS)
    return np.array(y), np.array(p_out)

BASELINES = {"Marginal": marginal_predict, "Сүүлийн хариулт": last_answer_predict,
             "BKT": bkt_predict, "PFA": pfa_predict}
def run_baselines(train, test, M, names=BASELINES):
    return {n: roc_auc_score(*BASELINES[n](train, test, M)) for n in names}

# Өөрийгөө шалгах: BKT-ийн гар тооцоо (Бие даалт 1-ийн 1-р зураг)
L = 0.2
for o, want in zip([0, 0, 1, 0], [0.176, 0.172, 0.561, 0.267]):
    _, post = bkt_update(L, o, 0.2, 0.1); L = post + (1 - post) * 0.15
    assert abs(L - want) < 1e-3, (L, want)
print("BKT шалгалт OK")
""")

md(r"""
## 3. Deep Knowledge Tracing

**Оролт.** $(q_t,a_t)$ хосыг нэг индекс $x_t=q_t+M a_t$ болгож, $2M$ урттай one-hot вектороор LSTM-д өгнө.
**Гаралт.** $\mathbf y_t=\sigma(W\,\mathrm{dropout}(\mathbf h_t)+\mathbf b)\in(0,1)^M$: бодлого бүрийг дараагийн алхамд зөв бодох магадлал.
**Сургалт.** Хэт урт дарааллыг 200 алхмын цонхонд хуваана. **Үнэлгээнд** дарааллыг таслахгүй, далд төлөвийг цонхноос цонх руу дамжуулна. Ингэснээр суурь загваруудтай яг ижил зорилтууд дээр AUC тооцогдоно.
""")

code(r"""
MAX_LEN = 200

def chunk(seqs, max_len=MAX_LEN):
    return [(q[s:s + max_len], a[s:s + max_len]) for q, a in seqs
            for s in range(0, len(q), max_len) if len(q[s:s + max_len]) >= 2]

def make_batch(batch, M):
    T = max(len(q) for q, _ in batch) - 1
    x = torch.zeros(len(batch), T, dtype=torch.long)
    q_next = torch.zeros_like(x); a_next = torch.zeros_like(x)
    mask = torch.zeros(len(batch), T, dtype=torch.bool)
    for i, (q, a) in enumerate(batch):
        n = len(q) - 1
        x[i, :n] = torch.from_numpy(q[:-1] + M * a[:-1])
        q_next[i, :n] = torch.from_numpy(q[1:]); a_next[i, :n] = torch.from_numpy(a[1:])
        mask[i, :n] = True
    return x, q_next, a_next, mask

class DKT(nn.Module):
    def __init__(self, M, hidden=200, cell="lstm", dropout=0.2):
        super().__init__()
        self.M = M
        self.rnn = {"lstm": nn.LSTM, "rnn": nn.RNN}[cell](2 * M, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)          # зөвхөн h_t → y_t замд (өгүүллийн 3.3)
        self.out = nn.Linear(hidden, M)

    def forward(self, x_idx, state=None):
        h, state = self.rnn(F.one_hot(x_idx, 2 * self.M).float(), state)
        return self.out(self.drop(h)), state     # (B, T, M) logit

print(DKT(B_M), "\nпараметр:", sum(p.numel() for p in DKT(B_M).parameters()))
""")

md(r"""
### Алдагдлын функц

Өгүүллийн (3) тэгшитгэл: $\mathcal L=\sum_t \ell(\mathbf y_t^\top\delta(q_{t+1}),a_{t+1})$. Загвар алхам бүрт $M$ таамаглал гаргах боловч зөвхөн **дараагийн бодлогын** нэг гаралт дээр суралцана. `gather` нь $\mathbf y_t^\top\delta(q_{t+1})$ буюу тухайн нэг элементийг сонгох үйлдэл.

**DKT+ (Yeung, Yeung 2018).** Ганц гаралтын хяналтаас үүдэх хоёр асуудлыг засах нэмэлт гишүүд:

$$\mathcal L' = \mathcal L + \lambda_r\sum_t \ell(\mathbf y_t^\top\delta(q_t),a_t) + \lambda_{w1}\frac{\sum_t\lVert\mathbf y_{t+1}-\mathbf y_t\rVert_1}{M} + \lambda_{w2}\frac{\sum_t\lVert\mathbf y_{t+1}-\mathbf y_t\rVert_2^2}{M}$$

Эхнийх нь саяхан бодсон бодлогын хариултыг «сэргээх», сүүлийн хоёр нь таамаглалыг алхам хооронд жигд байлгах зорилготой. `lam=(0,0,0)` үед энгийн DKT болно.
""")

code(r"""
def dkt_loss(logits, q_next, a_next, mask, x=None, lam=(0.0, 0.0, 0.0)):
    '''Буцаах: (loss, z). z — mask-тай алхмуудын сонгосон logit (AUC тооцоход).'''
    z = logits.gather(2, q_next.unsqueeze(-1)).squeeze(-1)[mask]      # y_t^T δ(q_{t+1})
    loss = F.binary_cross_entropy_with_logits(z, a_next[mask].float())
    lr_, lw1, lw2 = lam
    if lr_ or lw1 or lw2:
        M = logits.shape[-1]
        zr = logits.gather(2, (x % M).unsqueeze(-1)).squeeze(-1)[mask]  # одоогийн бодлого q_t
        loss = loss + lr_ * F.binary_cross_entropy_with_logits(zr, (x // M)[mask].float())
        p = torch.sigmoid(logits)
        d = (p[:, 1:] - p[:, :-1])[mask[:, 1:]]                         # (N, M)
        if d.numel():
            loss = loss + lw1 * d.abs().mean() + lw2 * d.pow(2).mean()
    return loss, z

# Өөрийгөө шалгах: гараар тооцсон BCE-тэй тулгана, padding нөлөөлөхгүй
_lg = torch.tensor([[[2.0, -1.0, 0.5], [0.0, 3.0, -2.0]]])
_l, _z = dkt_loss(_lg, torch.tensor([[1, 0]]), torch.tensor([[1, 0]]), torch.tensor([[True, False]]))
assert torch.allclose(_z, torch.tensor([-1.0])) and abs(_l.item() - np.log(1 + np.e)) < 1e-6
print("dkt_loss шалгалт OK")
""")

code(r"""
@torch.no_grad()
def dkt_predict(model, seqs, bs=64, win=MAX_LEN):
    model.eval(); ys, ps = [], []
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    for s in range(0, len(order), bs):
        x, q, a, mask = make_batch([seqs[i] for i in order[s:s + bs]], model.M)
        state = None
        for w in range(0, x.shape[1], win):
            sl = slice(w, w + win)
            if not mask[:, sl].any():
                break
            logits, state = model(x[:, sl].to(DEVICE), state)
            _, z = dkt_loss(logits, q[:, sl].to(DEVICE), a[:, sl].to(DEVICE), mask[:, sl].to(DEVICE))
            ys.append(a[:, sl][mask[:, sl]].numpy()); ps.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)

def train_dkt(train, val, M, cell="lstm", hidden=200, dropout=0.2, lam=(0, 0, 0), epochs=40,
              lr=1e-3, bs=100, clip=1.0, patience=4, seed=SEED, verbose=False):
    set_seed(seed)
    model = DKT(M, hidden, cell, dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    chunks = chunk(train)
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(1, (2 if QUICK else epochs) + 1):
        model.train(); tot = n = 0
        idx = np.random.permutation(len(chunks))
        for s in range(0, len(chunks), bs):
            x, q, a, mask = (t.to(DEVICE) for t in make_batch([chunks[i] for i in idx[s:s + bs]], M))
            logits, _ = model(x)
            loss, _ = dkt_loss(logits, q, a, mask, x, lam)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)   # градиент таслалт
            opt.step()
            tot += loss.item() * mask.sum().item(); n += mask.sum().item()
        auc = roc_auc_score(*dkt_predict(model, val))
        hist.append({"epoch": ep, "train_loss": tot / n, "val_auc": auc})
        if verbose:
            print(f"  эпох {ep:2d}  loss {tot / n:.4f}  val AUC {auc:.4f}")
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)

auc_of = lambda model, seqs: roc_auc_score(*dkt_predict(model, seqs))
""")

md(r"""
## E1. Давталт: зохиогчдын файл (A)

Өгүүллийн тохиргоо: далд давхарга 200, минибатч 100, гаралтын dropout, градиент таслалт. Өгүүлэлд SGD гэсэн ч сурах хурдыг заагаагүй тул **Adam (lr=1e-3)** хэрэглэв.
""")

code(r"""
t0 = time.time()
res_A = run_baselines(A_tr + A_va, A_te, A_M)
model_A, hist_A = train_dkt(A_tr, A_va, A_M, verbose=True)
res_A["DKT-LSTM"] = auc_of(model_A, A_te)
paper = {"Marginal": 0.62, "BKT": 0.67, "DKT-LSTM": 0.86}
tab_A = pd.DataFrame({"Миний test AUC": pd.Series(res_A).round(4), "Өгүүлэл": pd.Series(paper)})
print(f"({time.time() - t0:.0f} c)"); tab_A
""")

md(r"""
## E2. Цэвэр, цаг хугацааны дараалалтай өгөгдөл (B)

Эхлээд validation AUC-аар жижиг гиперпараметрийн хайлт хийж, хамгийн сайн тохиргоог test дээр 3 өөр seed-ээр үнэлнэ.
""")

code(r"""
t0 = time.time()
res_B = run_baselines(B_tr + B_va, B_te, B_M)
grid = []
for hidden, dropout in ([(100, 0.2)] if QUICK else [(100, 0.2), (100, 0.5), (200, 0.2), (200, 0.5)]):
    m, h = train_dkt(B_tr, B_va, B_M, hidden=hidden, dropout=dropout)
    grid.append({"hidden": hidden, "dropout": dropout, "эпох": len(h), "val AUC": h.val_auc.max(), "model": m, "hist": h})
grid_df = pd.DataFrame(grid).drop(columns=["model", "hist"]).round(4)
best = max(grid, key=lambda g: g["val AUC"]); HID, DROP = best["hidden"], best["dropout"]
print(f"Сонгосон: hidden={HID}, dropout={DROP}  ({time.time() - t0:.0f} c)"); grid_df
""")

code(r"""
seeds = [SEED] if QUICK else [SEED, 1, 2]
runs_B = [best["model"]] + [train_dkt(B_tr, B_va, B_M, hidden=HID, dropout=DROP, seed=s)[0] for s in seeds[1:]]
aucs = [auc_of(m, B_te) for m in runs_B]
model_B, hist_B = best["model"], best["hist"]
res_B["DKT-LSTM"] = float(np.mean(aucs))
model_rnn, hist_rnn = train_dkt(B_tr, B_va, B_M, cell="rnn", hidden=HID, dropout=DROP)
res_B["DKT-RNN"] = auc_of(model_rnn, B_te)
print(f"DKT-LSTM test AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}  (seed тус бүр: {np.round(aucs, 4)})")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for name, h in [("LSTM", hist_B), ("RNN", hist_rnn)]:
    ax[0].plot(h.epoch, h.train_loss, "o-", label=name); ax[1].plot(h.epoch, h.val_auc, "o-", label=name)
ax[0].set_title("B: train BCE"); ax[1].set_title("B: validation AUC")
for a_ in ax: a_.set_xlabel("эпох"); a_.legend(); a_.grid(alpha=.3)
plt.tight_layout(); savefig("training_curves")
pd.Series(res_B).round(4).sort_values().to_frame("B: test AUC")
""")

md(r"""
## E3. Эрэмбийн нөлөө

B өгөгдлийн **яг ижил хариултуудыг** сурагч бүрт чадварын дугаараар тогтвортой эрэмбэлнэ (чадвар доторх дараалал хэвээр). Энэ нь зохиогчдын файлын бүтэцтэй ижил. Өгөгдөл, сурагч, хуваалт өөрчлөгдөхгүй тул AUC-ийн зөрүү зөвхөн эрэмбээс үүдэлтэй.
""")

code(r"""
def by_skill(seqs):
    out = []
    for q, a in seqs:
        o = np.argsort(q, kind="stable"); out.append((q[o], a[o]))
    return out

S_tr, S_va, S_te = by_skill(B_tr), by_skill(B_va), by_skill(B_te)
res_S = run_baselines(S_tr + S_va, S_te, B_M)
model_S, _ = train_dkt(S_tr, S_va, B_M, hidden=HID, dropout=DROP)
res_S["DKT-LSTM"] = auc_of(model_S, S_te)

order_tab = pd.DataFrame({"B: цаг хугацааны": pd.Series(res_B), "B: чадвараар эрэмбэлсэн": pd.Series(res_S),
                          "A: зохиогчдын файл": pd.Series(res_A)}).drop(index="DKT-RNN")
order_tab["эрэмбийн нөлөө"] = order_tab.iloc[:, 1] - order_tab.iloc[:, 0]
ax = order_tab.iloc[:, :3].plot.bar(figsize=(9, 3.8), rot=0, width=.8, color=["tab:blue", "tab:orange", "tab:gray"])
ax.set_ylim(0.5, 0.9); ax.set_ylabel("test AUC"); ax.grid(axis="y", alpha=.3); ax.set_title("Ижил хариултууд, өөр эрэмбэ")
savefig("ordering_effect"); order_tab.round(4)
""")

md(r"""
## E4. DKT+: тогтворгүй таамаглалыг засах

Гурван хэмжүүрээр харьцуулна.

* **AUC** — таамаглалын чанар.
* **Долгионтолт $w_1$** — $\mathbf y_{t+1}-\mathbf y_t$-ийн дундаж абсолют өөрчлөлт. Бага байх нь сайн.
* **Нийцэл** — зөв хариулсны дараа тухайн чадварын таамаглал өсөж, буруу хариулсны дараа буурсан алхмын хувь. Их байх нь сайн.
""")

code(r"""
@torch.no_grad()
def behaviour(model, seqs, n=300):
    model.eval(); w, ok, tot = [], 0, 0
    for q, a in seqs[:n]:
        q, a = q[:MAX_LEN], a[:MAX_LEN]
        if len(q) < 3: continue
        x = torch.from_numpy(q + model.M * a).unsqueeze(0).to(DEVICE)
        P = torch.sigmoid(model(x)[0])[0].cpu().numpy()            # P[t] — t дэх хариултын дараах төлөв
        w.append(np.abs(P[1:] - P[:-1]).mean())
        t = np.arange(1, len(q))
        delta = P[t, q[t]] - P[t - 1, q[t]]                        # q_t-г бодсоны дараа q_t-ийн таамаглал
        ok += np.sum((delta > 0) == (a[t] == 1)); tot += len(t)
    return float(np.mean(w)), ok / tot

LAM = (0.1, 0.003, 3.0)
model_plus, hist_plus = train_dkt(B_tr, B_va, B_M, hidden=HID, dropout=DROP, lam=LAM)
plus_tab = pd.DataFrame({name: {"test AUC": auc_of(m, B_te), "долгионтолт w1": behaviour(m, B_te)[0],
                                "нийцэл": behaviour(m, B_te)[1]}
                         for name, m in [("DKT", model_B), ("DKT+", model_plus)]}).T
res_B["DKT+"] = plus_tab.loc["DKT+", "test AUC"]
plus_tab.round(4)
""")

md(r"""
## E5. 5-fold cross-validation (B)

Өгүүллийн үнэлгээний арга. Бүх сурагчийг 5 хэсэгт хувааж, хэсэг бүрийг нэг удаа test болгоно.
""")

code(r"""
folds = np.array_split(np.random.default_rng(SEED).permutation(len(B_ok)), 2 if QUICK else 5)
cv = []
for i, te_idx in enumerate(folds):
    te = [B_ok[j] for j in te_idx]
    tr, va = split_val([B_ok[j] for k, f in enumerate(folds) if k != i for j in f])
    row = run_baselines(tr + va, te, B_M, ["Marginal", "Сүүлийн хариулт", "PFA"])
    row["DKT-LSTM"] = auc_of(train_dkt(tr, va, B_M, hidden=HID, dropout=DROP)[0], te)
    cv.append(row); print(i + 1, {k: round(v, 4) for k, v in row.items()})
cv = pd.DataFrame(cv); cv_tab = cv.agg(["mean", "std"]).T.round(4); cv_tab
""")

md(r"""
## E6. Өгөгдлийн хэмжээ: DKT хэдэн хариултаас суурь загваруудыг давах вэ?

Сургалтын сурагчдын хэсгийг авч, загвар бүрийг сургаад **ижил test** дээр үнэлнэ. Энэ нь `pimath.mn` шиг шинэ платформд DKT руу шилжих өгөгдлийн босгыг тооцоход хэрэгтэй.
""")

code(r"""
curve = []
for frac in ([0.05, 0.25] if QUICK else [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]):
    k = max(30, int(len(B_tr) * frac))
    sub = [B_tr[i] for i in np.random.default_rng(SEED).permutation(len(B_tr))[:k]]
    row = {"сурагч": k, "хариулт": n_ans(sub)}
    row.update(run_baselines(sub, B_te, B_M))
    row["DKT-LSTM"] = auc_of(train_dkt(sub, B_va, B_M, hidden=HID, dropout=DROP)[0], B_te)
    curve.append(row); print({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items()})
curve = pd.DataFrame(curve)

plt.figure(figsize=(7.5, 4))
for name in ["Marginal", "Сүүлийн хариулт", "BKT", "PFA", "DKT-LSTM"]:
    plt.plot(curve["хариулт"], curve[name], "o-", label=name, lw=2.5 if name == "DKT-LSTM" else 1.5)
plt.xscale("log"); plt.xlabel("сургалтын хариултын тоо (log)"); plt.ylabel("test AUC")
plt.title("B: өгөгдлийн хэмжээ ба AUC"); plt.legend(); plt.grid(alpha=.3); savefig("data_size")
curve.round(4)
""")

md(r"""
## E7. Загвар юу сурсан бэ?

### Чадвар хоорондын нөлөө $J_{ij}$

$J_{ij}=y(j\mid i)/\sum_k y(j\mid k)$: эхний алхамд $i$-г зөв бодсон сурагч дараагийн алхамд $j$-г зөв бодох таамаглалыг бүх $i$-ээр нормчилно. $J\cdot M>1$ бол жигд утгаас их.
""")

code(r"""
@torch.no_grad()
def influence(model):
    model.eval(); M = model.M
    Y = torch.sigmoid(model((torch.arange(M) + M).unsqueeze(1).to(DEVICE))[0])[:, 0].cpu().numpy()
    return Y / Y.sum(0, keepdims=True)

J = influence(model_plus) * B_M
common = cnt >= np.sort(cnt)[-40]                       # хангалттай өгөгдөлтэй 40 чадвар
Jc = np.where(np.outer(common, common), J, 0); np.fill_diagonal(Jc, 0)
edges = pd.DataFrame([(SKILL[i], SKILL[j], round(Jc[i, j], 2))
                      for i, j in zip(*np.unravel_index(np.argsort(-Jc, axis=None)[:12], Jc.shape))],
                     columns=["i (зөв бодсон)", "j (дараагийн)", "J·M"])
edges
""")

md(r"""
### Нэг сурагчийн мэдлэгийн явц (өгүүллийн Зураг 1-тэй адил)

Test-ийн нэг сурагчийн эхний 50 хариулт. Мөр бүр нэг чадвар, өнгө нь тухайн алхмын дараах таамагласан магадлал. ● зөв, ○ буруу.
""")

code(r"""
@torch.no_grad()
def trajectory(model, q, a, steps=50):
    model.eval(); q, a = q[:steps], a[:steps]
    x = torch.from_numpy(q + model.M * a).unsqueeze(0).to(DEVICE)
    return torch.sigmoid(model(x)[0])[0].cpu().numpy(), q, a

cand = [s for s in B_te if len(s[0]) >= 50 and 4 <= len(np.unique(s[0][:50])) <= 6]
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for ax, (name, m) in zip(axes, [("DKT", model_B), ("DKT+", model_plus)]):
    P, q, a = trajectory(m, *cand[0])
    skills = list(dict.fromkeys(q.tolist()))
    im = ax.imshow(P[:, skills].T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    for t in range(len(q)):
        ax.scatter(t, skills.index(q[t]), s=28, facecolors="k" if a[t] else "none", edgecolors="k")
    ax.set_yticks(range(len(skills))); ax.set_yticklabels([SKILL[s][:30] for s in skills], fontsize=8); ax.set_title(name)
axes[1].set_xlabel("алхам t"); fig.colorbar(im, ax=axes, label="P(зөв)"); savefig("trajectory")
""")

md(r"""
## 4. Загвар ба үр дүнг хадгалах

`dkt_demo.pt` — demo notebook ачаална. `dkt_web.json` — презентацийн хуудсанд загварыг хөтөч дээр ажиллуулах жин. `results.json` — бүх хүснэгт.
""")

code(r"""
demo = model_plus
torch.save({"state": demo.state_dict(), "M": B_M, "hidden": HID, "skills": SKILL,
            "skill_count": cnt.tolist(), "skill_acc": acc.tolist()}, "dkt_demo.pt")

sd = {k: v.cpu().numpy().astype(np.float32) for k, v in demo.state_dict().items()}
b64 = lambda arr: base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()
web = {"M": B_M, "H": HID, "skills": SKILL, "count": cnt.tolist(), "acc": np.round(acc, 4).tolist(),
       "w_ih": b64(sd["rnn.weight_ih_l0"].T),            # (2M, 4H): one-hot оролт тул багана сонгоно
       "w_hh": b64(sd["rnn.weight_hh_l0"]),              # (4H, H)
       "b": b64(sd["rnn.bias_ih_l0"] + sd["rnn.bias_hh_l0"]),
       "w_out": b64(sd["out.weight"]), "b_out": b64(sd["out.bias"])}
P, q, a = trajectory(demo, *cand[0], steps=12)            # хөтөч дээрх хэрэгжүүлэлтийг тулгах жишээ
web["check"] = {"q": q.tolist(), "a": a.tolist(), "p_last": np.round(P[-1], 5).tolist()}
json.dump(web, open("dkt_web.json", "w"))

results = {"data": data_stats.to_dict(), "A": res_A, "B": res_B, "B_sorted": res_S, "paper": paper,
           "B_dkt_seeds": aucs, "grid": grid_df.to_dict("records"), "best": {"hidden": HID, "dropout": DROP},
           "plus": plus_tab.to_dict("index"), "cv": cv_tab.to_dict("index"), "curve": curve.to_dict("records"),
           "edges": edges.to_dict("records"), "params": sum(p.numel() for p in demo.parameters()),
           "split": {"B_train": [len(B_tr), n_ans(B_tr)], "B_val": [len(B_va), n_ans(B_va)], "B_test": [len(B_te), n_ans(B_te)]}}
json.dump(results, open("results.json", "w"), ensure_ascii=False, indent=1, default=lambda o: o.item())
print({f: f"{os.path.getsize(f) / 1e6:.2f} MB" for f in ["dkt_demo.pt", "dkt_web.json", "results.json"]})
""")

md(r"""
## 5. Дүгнэлт

__CONCLUSION__
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells")
