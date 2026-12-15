"""Презентацийн PPTX-ийг үүсгэнэ. Canva руу оруулахад засварлах боломжтой дизайн болно.

    pip install python-pptx
    python make_pptx.py            # → DKT_presentation.pptx

Одоогоор зөвхөн нүүр слайд. Загвар батлагдсаны дараа бусад слайдыг нэмнэ.
"""
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

INK, GREY, BLUE = RGBColor(0x14, 0x18, 0x26), RGBColor(0x6B, 0x72, 0x80), RGBColor(0x1F, 0x4F, 0xD8)
GREEN, RED, LINE = RGBColor(0x1E, 0x9E, 0x62), RGBColor(0xD9, 0x3A, 0x3A), RGBColor(0xD5, 0xD9, 0xE0)
FONT = "Montserrat"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def text(slide, x, y, w, h, s, size, color=INK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = s
    r.font.name, r.font.size, r.font.bold = FONT, Pt(size), bold
    r.font.color.rgb = color
    return box


def rect(slide, x, y, w, h, fill=None, line=None, width=2.0):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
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
    return sh


def stroke(slide, x1, y1, x2, y2, color, width):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)


def cover(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])          # хоосон layout
    rect(s, 0.8, 0.72, 0.16, 0.16, fill=BLUE)
    text(s, 1.08, 0.66, 6, 0.3, "ШУТИС · МХТС · Компьютерын ухаан", 13, GREY)
    text(s, 10.5, 0.66, 2.03, 0.3, "2026", 13, GREY, align=PP_ALIGN.RIGHT)

    text(s, 0.8, 2.0, 11.6, 1.0, "Deep Knowledge Tracing", 58, INK, bold=True)
    text(s, 0.8, 3.12, 10.5, 0.9, "Сурагч дараагийн бодлогоо зөв бодох уу? LSTM-ээр таамаглах нь", 22, GREY)

    # Нэг сурагчийн хариултууд: зөв, буруу, ... дараагийнх нь?
    x, y, a = 0.8, 4.45, 0.66
    for i, ok in enumerate([1, 0, 1, 1, 0, 1]):
        rect(s, x, y, a, a, line=INK, width=1.75)
        if ok:
            stroke(s, x + 0.17, y + 0.35, x + 0.29, y + 0.47, GREEN, 3.5)
            stroke(s, x + 0.29, y + 0.47, x + 0.50, y + 0.20, GREEN, 3.5)
        else:
            stroke(s, x + 0.20, y + 0.20, x + 0.46, y + 0.46, RED, 3.5)
            stroke(s, x + 0.46, y + 0.20, x + 0.20, y + 0.46, RED, 3.5)
        x += a + (0.17 if i == 2 else 0.14)                  # гараар байрлуулсан мэт бага зэрэг жигд бус
    q = rect(s, x, y, a, a, fill=BLUE)
    tf = q.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "?"
    r.font.name, r.font.size, r.font.bold = FONT, Pt(26), True
    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    text(s, x + a + 0.25, y + 0.19, 4, 0.3, "дараагийн хариулт", 14, GREY)

    stroke(s, 0.8, 6.42, 12.53, 6.42, LINE, 1.0)
    text(s, 0.8, 6.6, 6, 0.3, "Б. Өсөхбаяр · B231910012", 14, INK)
    text(s, 6.53, 6.62, 6, 0.3, "F.CSM308 Машин сургалт · Бие даалт 2", 14, GREY, align=PP_ALIGN.RIGHT)


cover(prs)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DKT_presentation.pptx")
prs.save(out)
print(out, f"{os.path.getsize(out) / 1024:.0f} KB", len(prs.slides.__iter__.__self__._sldIdLst), "слайд")
