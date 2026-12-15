"""Презентацийн PPTX-ийг үүсгэнэ. Canva руу оруулахад засварлах боломжтой дизайн болно.

    pip install python-pptx
    python make_pptx.py            # → DKT_presentation.pptx

Нүүр слайд: багшийн шалгасан шалгалтын хуудас. Сүүлийн бодлого хоосон: «дараагийнхыг зөв бодох уу?»
Фонт: Montserrat (хэвлэсэн бичвэр), Caveat (гараар бичсэн; Canva-ийн Caveat-д ө, ү байхгүй тул тэр бичвэрт хэрэглэхгүй). Улаан үзгийн тэмдэг нь icons/pen_*.png.
"""
import os

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ICONS = os.path.join(HERE, "icons")

INK, GREY = RGBColor(0x1B, 0x20, 0x2C), RGBColor(0x6E, 0x72, 0x7A)
DESK, PAPER, SHADOW = RGBColor(0xEE, 0xE7, 0xDB), RGBColor(0xFF, 0xFE, 0xFB), RGBColor(0xD8, 0xCF, 0xC0)
PEN, RED, RULE = RGBColor(0x26, 0x46, 0xA6), RGBColor(0xD6, 0x30, 0x28), RGBColor(0xDD, 0xE6, 0xF1)
STICKY = RGBColor(0xFF, 0xE2, 0x76)
SANS, HAND = "Montserrat", "Caveat"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def text(shapes, x, y, w, h, s, size, color=INK, font=SANS, bold=False, align=PP_ALIGN.LEFT, rot=0, spacing=None):
    box = shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.line_spacing = spacing
        r = p.add_run()
        r.text = line
        r.font.name, r.font.size, r.font.bold = font, Pt(size), bold
        r.font.color.rgb = color
    box.rotation = rot
    return box


def shape(shapes, kind, x, y, w, h, fill=None, line=None, width=1.5, rot=0):
    sh = shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.shadow.inherit = False
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(width)
    sh.rotation = rot
    return sh


def rule(shapes, x1, y1, x2, y2, color, width=1.0):
    c = shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    return c


def arrow(shapes, x1, y1, x2, y2, color, width=2.25):
    c = shapes.add_connector(MSO_CONNECTOR.CURVE, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(etree.SubElement(ln, qn("a:tailEnd"), type="triangle", w="med", len="med"))
    return c


def cover(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shape(s.shapes, MSO_SHAPE.RECTANGLE, 0, 0, 13.333, 7.5, fill=DESK)

    # --- зүүн тал: гарчиг ---
    text(s.shapes, 0.8, 0.78, 5.8, 0.3, "F.CSM308 Машин сургалт · Бие даалт 2", 13, GREY)
    text(s.shapes, 0.8, 1.5, 6.6, 1.6, "Deep Knowledge\nTracing", 44, INK, bold=True, spacing=0.95)
    text(s.shapes, 0.8, 3.3, 5.5, 1.0,
         "Сурагчийн өмнөх хариултуудаас дараагийн бодлогыг зөв бодох магадлалыг LSTM-ээр таамаглах", 18, GREY)
    text(s.shapes, 0.8, 4.95, 5.6, 0.9, "Энэ сурагч 7-р бодлогыг\nбодож чадах уу?", 30, PEN, font=HAND, rot=-2)
    arrow(s.shapes, 4.15, 5.55, 10.05, 6.05, PEN)
    text(s.shapes, 0.8, 6.7, 6, 0.3, "Б. Өсөхбаяр · B231910012", 14, INK, bold=True)
    text(s.shapes, 0.8, 6.98, 6, 0.3, "ШУТИС · МХТС · Компьютерын ухааны салбар", 12, GREY)

    # --- баруун тал: шалгалтын хуудас (бүхэлдээ 3° хазайсан бүлэг) ---
    shape(s.shapes, MSO_SHAPE.RECTANGLE, 7.17, 0.74, 5.35, 6.35, fill=SHADOW, rot=3.4)
    g = s.shapes.add_group_shape()
    gs = g.shapes
    X, Y, W, H = 7.05, 0.6, 5.35, 6.35
    shape(gs, MSO_SHAPE.RECTANGLE, X, Y, W, H, fill=PAPER, line=RGBColor(0xE4, 0xDE, 0xD2), width=0.75)
    text(gs, X + 0.45, Y + 0.38, 3.6, 0.25, "МАТЕМАТИК · ЯВЦЫН ШАЛГАЛТ", 10.5, GREY, bold=True)
    text(gs, X + 0.45, Y + 0.78, 0.6, 0.3, "Нэр:", 12, GREY)
    text(gs, X + 1.0, Y + 0.62, 2.6, 0.45, "Сурагч №17", 24, PEN, font=HAND, rot=-1.5)
    shape(gs, MSO_SHAPE.OVAL, X + 4.05, Y + 0.32, 0.95, 0.7, line=RED, width=2.25, rot=-8)
    text(gs, X + 4.05, Y + 0.38, 0.95, 0.55, "4/6", 26, RED, font=HAND, align=PP_ALIGN.CENTER, rot=-8)
    rule(gs, X + 0.45, Y + 1.25, X + W - 0.45, Y + 1.25, RGBColor(0xC9, 0xC3, 0xB8), 1.0)

    rows = [("1.", "3/4 + 1/8 = ?", "7/8", 1),
            ("2.", "2x + 5 = 11,   x = ?", "x = 4", 0),
            ("3.", "15% = ?  (аравтын)", "0.15", 1),
            ("4.", "3² + 4² = ?", "25", 1),
            ("5.", "2/3 : 4 = ?", "8/3", 0),
            ("6.", "0.6 = ?  %", "60%", 1),
            ("7.", "3x − 7 = 8,   x = ?", None, None)]
    y = Y + 1.5
    for i, (num, q, ans, ok) in enumerate(rows):
        text(gs, X + 0.45, y + 0.06, 0.35, 0.3, num, 14, GREY, bold=True)
        text(gs, X + 0.85, y + 0.06, 2.4, 0.3, q, 14, INK)
        if ans:
            text(gs, X + 3.2, y - 0.08, 1.3, 0.45, ans, 25, PEN, font=HAND, rot=(-2, 1, -1, 2, -1, 1)[i])
            img, w = ("pen_ok.png", 0.5) if ok else ("pen_no.png", 0.34)
            gs.add_picture(os.path.join(ICONS, img), Inches(X + 4.35), Inches(y - 0.07), Inches(w))
        else:
            rule(gs, X + 3.2, y + 0.33, X + 4.3, y + 0.33, PEN, 1.0).line.dash_style = 4   # тасархай: хоосон хариулт
        if i < len(rows) - 1:
            rule(gs, X + 0.45, y + 0.56, X + W - 0.45, y + 0.56, RULE, 0.75)
        y += 0.66
    g.rotation = 3.4

    # --- наалт цаас: DKT-ийн асуулт ---
    shape(s.shapes, MSO_SHAPE.RECTANGLE, 10.83, 6.38, 2.2, 0.98, fill=SHADOW, rot=-5)
    shape(s.shapes, MSO_SHAPE.RECTANGLE, 10.75, 6.3, 2.2, 0.98, fill=STICKY, rot=-5)
    text(s.shapes, 10.85, 6.4, 2.0, 0.8, "Магадлал = ?\nDKT таамаглана", 22, INK, font=HAND, align=PP_ALIGN.CENTER, rot=-5)


cover(prs)
out = os.path.join(HERE, "DKT_presentation.pptx")
prs.save(out)
print(out, f"{os.path.getsize(out) / 1024:.0f} KB")
