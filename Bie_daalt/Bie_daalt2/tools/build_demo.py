"""Demo notebook-ийг үүсгэнэ: сургасан DKT-г ачаалж шууд ашиглана. Аргумент: гаралтын .ipynb зам."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# DKT загварыг шууд ашиглах (demo)

**F.CSM308 Машин сургалт · Бие даалт 2** · B231910012, Б. Өсөхбаяр

`CS308_BD2_DKT_B231910012.ipynb`-д сургасан **DKT+** загварыг `dkt_demo.pt`-ээс ачаалж, зохиомол сурагчийн хариултаар мэдлэгийн төлөв хэрхэн өөрчлөгдөхийг харуулна. Сургалт хийхгүй тул бүх нүд секундийн дотор ажиллана. Нүд бүрийг дарааллаар нь **Shift+Enter** дарж ажиллуулна.
""")

md(r"""
## 1. Сургасан загварыг ачаалах

Загварын бүтэц сургалтын notebook-ийнхтэй яг ижил. Жинг `dkt_demo.pt` файлаас уншина.
""")

code(r"""
import json, time, difflib
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


class DKT(nn.Module):
    def __init__(self, M, hidden):
        super().__init__()
        self.M = M                                        # чадварын тоо (112)
        self.rnn = nn.LSTM(2 * M, hidden, batch_first=True)
        self.out = nn.Linear(hidden, M)                   # чадвар бүрт нэг гаралт

    def forward(self, x, state=None):
        h, state = self.rnn(F.one_hot(x, 2 * self.M).float(), state)
        return self.out(h), state                         # logit, хэмжээ (B, T, M)


t0 = time.time()
ck = torch.load("dkt_demo.pt", weights_only=True)
SKILL, M = ck["skills"], ck["M"]
model = DKT(M, ck["hidden"])
model.load_state_dict(ck["state"])
model.eval()                                              # dropout унтарна

BASE = np.array(ck["skill_acc"])                          # чадвар бүрийн дундаж зөв хувь
R = json.load(open("results.json", encoding="utf-8"))

print(f"Загвар ачааллаа: {(time.time() - t0) * 1000:.0f} мс")
print(f"{M} чадвар · LSTM {ck['hidden']} нэгж · {sum(p.numel() for p in model.parameters()):,} параметр")
print(f"Test AUC: DKT {R['B']['DKT-LSTM']:.3f} · DKT+ {R['B']['DKT+']:.3f} · "
      f"PFA {R['B']['PFA']:.3f} · BKT {R['B']['BKT']:.3f}")
""")

md(r"""
## 2. Гол функц: `knowledge(history)`

Сурагчийн түүхийг `[(чадварын нэр, 1 эсвэл 0), ...]` хэлбэрээр авна. Хариулт бүрийн дараа **бүх 112 чадварыг** зөв бодох магадлалыг буцаана. Гурван алхамтай:
1. (чадвар, зөв/буруу) хосыг нэг тоо болгох: `x = q + M·a`
2. LSTM-ээр гүйлгэх
3. sigmoid-оор магадлал болгох
""")

code(r"""
def idx(name):
    # чадварын нэр → дугаар; нэр буруу бол ойролцоо нэрсийг санал болгоно
    if name not in SKILL:
        near = difflib.get_close_matches(name, SKILL, n=3, cutoff=0.4)
        raise KeyError(f"'{name}' гэх чадвар алга. Ойролцоо нэрс: {near}")
    return SKILL.index(name)


@torch.no_grad()
def knowledge(history):
    q = torch.tensor([idx(name) for name, _ in history])   # бодлогын чадвар
    a = torch.tensor([ok for _, ok in history])            # 1 = зөв, 0 = буруу
    x = q + M * a                                          # 1. хосыг нэг тоо болгох
    logits, _ = model(x.unsqueeze(0))                      # 2. LSTM
    return torch.sigmoid(logits)[0].numpy()                # 3. P[t, j]: t-р хариултын дараа j-г зөв бодох магадлал
""")

md(r"""
### Зураг зурах туслах код

Matplotlib-ийн код тул нуусан. Нээж харахын тулд нүдний зүүн талын зураасыг дарна.
""")

code(r"""
MN = {"Addition and Subtraction Fractions": "Бутархай нэмэх, хасах",
      "Multiplication Fractions": "Бутархай үржүүлэх",
      "Division Fractions": "Бутархай хуваах",
      "Ordering Fractions": "Бутархай эрэмбэлэх",
      "Conversion of Fraction Decimals Percents": "Бутархай ↔ аравтын ↔ хувь",
      "Addition and Subtraction Integers": "Бүхэл тоо нэмэх, хасах",
      "Multiplication and Division Integers": "Бүхэл тоо үржих, хуваах",
      "Equation Solving Two or Fewer Steps": "Тэгшитгэл (2 хүртэл алхам)",
      "Equation Solving More Than Two Steps": "Тэгшитгэл (2-оос олон алхам)",
      "Proportion": "Пропорц",
      "Finding Percents": "Хувь олох",
      "Pythagorean Theorem": "Пифагорын теорем"}
WATCH = list(MN)                                  # графикт харуулах 12 чадвар


def show(history, watch=WATCH, title=""):
    P = knowledge(history)
    w = [idx(n) for n in watch]
    fig, ax = plt.subplots(1, 2, figsize=(15, 0.42 * len(watch) + 1.6), gridspec_kw={"width_ratios": [2.2, 1]})
    im = ax[0].imshow(P[:, w].T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    for t, (n, c) in enumerate(history):
        if n in watch:
            ax[0].scatter(t, watch.index(n), s=70, facecolors="k" if c else "none", edgecolors="k", linewidths=1.5)
    ax[0].set_yticks(range(len(watch)))
    ax[0].set_yticklabels([MN.get(n, n) for n in watch])
    ax[0].set_xticks(range(len(history)))
    ax[0].set_xticklabels(range(1, len(history) + 1))
    ax[0].set_xlabel("хариултын дугаар   (● зөв, ○ буруу)")
    ax[0].set_title(title or "Мэдлэгийн төлөв: хариулт бүрийн дараа")
    fig.colorbar(im, ax=ax[0], label="P(зөв)", pad=0.01)
    y = np.arange(len(watch))
    ax[1].barh(y, P[-1, w], color=plt.cm.RdYlGn(P[-1, w]), edgecolor="k")
    ax[1].scatter(BASE[w], y, marker="|", s=260, color="k", label="бүх сурагчийн дундаж")
    for yy, p in zip(y, P[-1, w]):
        ax[1].text(p + 0.02, yy, f"{p:.2f}", va="center", fontsize=9)
    ax[1].set_xlim(0, 1.12)
    ax[1].set_yticks([])
    ax[1].invert_yaxis()
    ax[1].legend(loc="lower right", fontsize=8)
    ax[1].set_title("Одоогийн таамаглал")
    plt.tight_layout()
    plt.show()
    return P
""")
cells[-1].metadata["jupyter"] = {"source_hidden": True}

md(r"""
## 3. Жишээ 1: бүхэл тоонд сайн, бутархайд муу сурагч

Бүхэл тооны 3 бодлогыг зөв, бутархайн 3 бодлогыг буруу бодлоо. Бутархайн мөр улаан болж байгааг, мөн **бодоогүй** бутархайн чадварууд (үржүүлэх, хуваах) хамт буурч байгааг харна уу. Загвар чадвар хоорондын холбоог өгөгдлөөс өөрөө сурсан.
""")

code(r"""
student = [("Addition and Subtraction Integers", 1)] * 3 + [("Addition and Subtraction Fractions", 0)] * 3
P1 = show(student)
""")

md(r"""
## 4. Жишээ 2: тэр сурагч бутархайг сурлаа

Дээрх түүхийн ард бутархайн 4 зөв хариулт нэмнэ.
""")

code(r"""
student2 = student + [("Addition and Subtraction Fractions", 1)] * 4
P2 = show(student2)
f = idx("Addition and Subtraction Fractions")
print(f"Бутархай нэмэх, хасах: 3 буруугийн дараа {P1[-1, f]:.2f}  →  4 зөвийн дараа {P2[-1, f]:.2f}")
""")

md(r"""
## 5. Дараа нь аль бодлогыг өгөх вэ?

Адаптив системийн энгийн дүрэм: хэт хялбар ч биш, хэт хэцүү ч биш бодлого өгөх. Энд таамагласан магадлал нь 0.7-д хамгийн ойр чадварыг санал болгоно. Босго 0.7 нь миний сонгосон жишээ утга.
""")

code(r"""
def recommend(history, target=0.7, k=3):
    p = knowledge(history)[-1]
    w = [idx(n) for n in WATCH]
    order = sorted(range(len(WATCH)), key=lambda i: abs(p[w[i]] - target))
    return [(MN[WATCH[i]], round(float(p[w[i]]), 2)) for i in order[:k]]

print("Жишээ 1-ийн сурагчид:", recommend(student))
print("Жишээ 2-ын сурагчид:", recommend(student2))
""")

md(r"""
## 6. Өөрөө туршаад үзээрэй

Доорх жагсаалтыг өөрчлөөд нүдийг дахин ажиллуулна. Чадварын нэрс: `list(MN)` эсвэл бүх 112 нэрийг `SKILL`-ээс харна. `1` = зөв, `0` = буруу.
""")

code(r"""
mine = [
    ("Proportion", 1),
    ("Proportion", 1),
    ("Finding Percents", 0),
    ("Finding Percents", 0),
    ("Pythagorean Theorem", 1),
]
_ = show(mine)
print("Санал болгох:", recommend(mine))
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells")
