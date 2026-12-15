"""Презентацийг нэг бие даасан HTML файл болгоно (интернэтгүй нээгдэнэ).

    python build_deck.py            # ../results.json, ../dkt_web.json, ../figs/trajectory.png-г уншина

deck.html (загвар) + фонт + үр дүн + загварын жин  →  DKT_presentation.html
Слайдын дүгнэлтийн өгүүлбэрүүд TEXT-д байгаа. Тоонуудыг results.json-оос авна.
"""
import base64
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..")
R = json.load(open(os.path.join(SRC, "results.json"), encoding="utf-8"))
W = json.load(open(os.path.join(SRC, "dkt_web.json"), encoding="utf-8"))

A, B, S, P = R["A"], R["B"], R["B_sorted"], R["plus"]
f3 = lambda v: f"{v:.3f}"
sg = lambda v: "±0.000" if abs(v) < 0.0005 else f"{v:+.3f}"   # тэмдэгтэй зөрүү
curve = R["curve"]
# DKT нь PFA-г анх давсан сургалтын хэмжээ (байхгүй бол None)
cross = next((r for r in curve if r["DKT-LSTM"] >= r["PFA"]), None)
best_base = max(("BKT", "PFA"), key=lambda k: B[k])

TEXT = {
    "E1": (f"Миний DKT <b>{f3(A['DKT-LSTM'])}</b>, өгүүлэлд 0.86.<br>"
           f"Харин BKT <b>{f3(A['BKT'])}</b> гарсан нь өгүүллийн 0.67-оос хол өндөр.<br>"
           f"«Сүүлийн хариултаа давтах» дүрэм ч <b>{f3(A['Сүүлийн хариулт'])}</b>."),
    "E23": (f"Жинхэнэ дарааллаар DKT <b>{f3(B['DKT-LSTM'])}</b>, {best_base} <b>{f3(B[best_base])}</b>.<br>"
            f"Ижил өгөгдлийг чадвараар эрэмбэлэхэд DKT <b>{sg(S['DKT-LSTM'] - B['DKT-LSTM'])}</b>, "
            f"BKT <b>{sg(S['BKT'] - B['BKT'])}</b>, PFA <b>{sg(S['PFA'] - B['PFA'])}</b>."),
    "PLUS": (f"AUC {f3(P['DKT']['test AUC'])} → <b>{f3(P['DKT+']['test AUC'])}</b> · "
             f"долгионтолт {P['DKT']['долгионтолт w1']:.4f} → <b>{P['DKT+']['долгионтолт w1']:.4f}</b> · "
             f"нийцэл {P['DKT']['нийцэл']:.1%} → <b>{P['DKT+']['нийцэл']:.1%}</b>. "
             f"Нийцэл: зөв бодсоны дараа тухайн чадварын таамаглал өсөж, буруу бодсоны дараа буурсан алхмын хувь."),
    "SIZE": "",       # доор бөглөнө
    "PIMATH": "",
    "TRAJ": "Дээд зураг: энгийн DKT. Доод зураг: DKT+. Хоёулаа ижил сурагчийн ижил хариултууд.",
    "CONCL": "",
}
TEXT.update(json.load(open(os.path.join(HERE, "text.json"), encoding="utf-8")))


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


faces = json.load(open(os.path.join(HERE, "fonts", "faces.json"), encoding="utf-8"))
font_css = "\n".join(
    f"@font-face{{font-family:'{f['family']}';font-weight:{f['weight']};font-display:block;"
    f"src:url(data:font/woff2;base64,{b64(os.path.join(HERE, 'fonts', f['file']))}) format('woff2');"
    f"unicode-range:{f['range']}}}" for f in faces)

html = open(os.path.join(HERE, "deck.html"), encoding="utf-8").read()
subs = {"/*__FONTS__*/": font_css,
        "__DATA__": json.dumps(R, ensure_ascii=False, allow_nan=False),
        "__WEB__": json.dumps(W, ensure_ascii=False, allow_nan=False),
        "__IMG_TRAJ__": "data:image/png;base64," + b64(os.path.join(SRC, "figs", "trajectory.png"))}
subs.update({f"__T_{k}__": v for k, v in TEXT.items()})
for k, v in subs.items():
    assert html.count(k) == 1, f"{k}: {html.count(k)} удаа"
    html = html.replace(k, v)
assert "__T_" not in html and html.lstrip().lower().startswith("<!doctype html>") and '<meta charset="utf-8">' in html[:1024]

out = os.path.join(HERE, "DKT_presentation.html")
open(out, "w", encoding="utf-8").write(html)
print(f"{out}  {os.path.getsize(out) / 1e6:.2f} MB")
