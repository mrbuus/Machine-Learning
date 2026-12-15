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
    # нэр зураг болгон: Canva-гийн Caveat-д «ү» байхгүй
    nm = gs.add_picture(os.path.join(ICONS, "name.png"), Inches(X + 1.0), Inches(Y + 0.66), height=Inches(0.42))
    nm.rotation = -1.5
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


# ---------------------------------------------------------------- нийтлэг хэсгүүд
BLUE_PALE, MINT, PINK = RGBColor(0xDB, 0xE5, 0xF7), RGBColor(0xCF, 0xEB, 0xD9), RGBColor(0xF9, 0xD3, 0xCC)
SKILL_COL = [RGBColor(0x2C, 0x6B, 0xCF), RGBColor(0xE0, 0x8A, 0x1E), RGBColor(0x2A, 0x94, 0x60),
             RGBColor(0xC2, 0x3B, 0x33), RGBColor(0x7E, 0x57, 0xC2)]


def hand(shapes, x, y, w, h, s, size, color=PEN, rot=-2, align=PP_ALIGN.LEFT):
    # Canva-ийн Caveat-д ө, ү байхгүй: гар бичмэл бичвэрт тэдгээрийг хэрэглэхгүй
    assert not set(s) & set("өүӨҮ"), s
    return text(shapes, x, y, w, h, s, size, color, font=HAND, rot=rot, align=align)


def new_slide(kicker, title):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shape(s.shapes, MSO_SHAPE.RECTANGLE, 0, 0, 13.333, 7.5, fill=DESK)
    text(s.shapes, 0.8, 0.55, 8, 0.3, kicker.upper(), 12, GREY, bold=True)
    text(s.shapes, 0.8, 0.85, 11.7, 0.8, title, 32, INK, bold=True)
    return s


def paper(shapes, x, y, w, h, rot=0.0, fill=PAPER):
    shape(shapes, MSO_SHAPE.RECTANGLE, x + 0.08, y + 0.09, w, h, fill=SHADOW, rot=rot)
    return shape(shapes, MSO_SHAPE.RECTANGLE, x, y, w, h, fill=fill, line=RGBColor(0xE4, 0xDE, 0xD2), width=0.75, rot=rot)


def note(shapes, x, y, w, h, s, size=17, rot=-3, fill=STICKY, bold_first=False):
    paper(shapes, x, y, w, h, rot, fill)
    box = text(shapes, x + 0.2, y + 0.18, w - 0.4, h - 0.3, s, size, INK, rot=rot)
    if bold_first:
        box.text_frame.paragraphs[0].runs[0].font.bold = True
    return box


def block_arrow(shapes, x, y, w, h, rot=0, color=PEN):
    return shape(shapes, MSO_SHAPE.RIGHT_ARROW, x, y, w, h, fill=color, rot=rot)


def mark(shapes, ok, x, y, h=0.42):
    img = "pen_ok.png" if ok else "pen_no.png"
    return shapes.add_picture(os.path.join(ICONS, img), Inches(x), Inches(y), height=Inches(h))


# ---------------------------------------------------------------- 2. асуудал
def problem(prs):
    s = new_slide("Асуудал", "Knowledge tracing гэж юу вэ?")
    text(s.shapes, 0.8, 1.65, 11.5, 0.5,
         "Сурагчийн өмнөх хариултуудаас дараагийн бодлогыг зөв бодох магадлалыг таамаглах.", 19, GREY)
    seq = [("Бутархай", 0), ("Бутархай", 0), ("Бутархай", 1), ("Пропорц", 1), ("Бутархай", 1), ("Пропорц", 0)]
    x = 0.85
    for i, (skill, ok) in enumerate(seq):
        rot = (-3, 2, -1, 3, -2, 1)[i]
        paper(s.shapes, x, 2.65, 1.45, 1.45, rot)
        text(s.shapes, x, 2.82, 1.45, 0.3, skill, 13, INK, bold=True, align=PP_ALIGN.CENTER, rot=rot)
        mark(s.shapes, ok, x + 0.48, 3.25, 0.55)
        text(s.shapes, x, 4.25, 1.45, 0.3, f"t = {i + 1}", 12, GREY, align=PP_ALIGN.CENTER)
        x += 1.66
    note(s.shapes, x + 0.05, 2.6, 1.6, 1.55, "Тэгшитгэл", 13, rot=4, bold_first=True)
    hand(s.shapes, x + 0.15, 2.95, 1.4, 1.0, "?", 66, RED, rot=4, align=PP_ALIGN.CENTER)
    hand(s.shapes, x - 0.05, 4.3, 2.4, 0.5, "магадлал = ?", 26, RED, rot=-3)
    rule(s.shapes, 0.9, 4.75, x - 0.25, 4.75, PEN, 1.5)
    hand(s.shapes, 3.2, 4.78, 5.4, 0.5, "сурагчийн хариултууд (оролт)", 24, PEN, rot=-1)

    note(s.shapes, 0.85, 5.55, 3.7, 1.45, "Хэт хялбар ч биш, хэт хэцүү ч биш бодлого санал болгох", 18, rot=-2, fill=PAPER)
    note(s.shapes, 4.85, 5.5, 3.7, 1.45, "Шалгалтгүйгээр сэдвийг эзэмшсэн эсэхийг мэдэх", 18, rot=1.5, fill=PAPER)
    note(s.shapes, 8.85, 5.45, 3.7, 1.5, "pimath.mn: сурагчийн оролдлогыг яг ийм хэлбэрээр хадгалдаг", 18, rot=-1.5, fill=MINT)


# ---------------------------------------------------------------- 3. загвар
def model(prs):
    s = new_slide("Загвар", "DKT дотроо юу хийдэг вэ?")
    xs = [1.4, 4.4, 7.4]
    for i, x in enumerate(xs):
        # оролт
        paper(s.shapes, x - 0.15, 5.55, 1.9, 0.75, (-2, 1, -1)[i])
        text(s.shapes, x - 0.15, 5.75, 1.9, 0.35, f"(q{'₁₂₃'[i]}, a{'₁₂₃'[i]})", 18, INK, align=PP_ALIGN.CENTER)
        block_arrow(s.shapes, x + 0.6, 5.08, 0.42, 0.22, rot=-90)
        # LSTM
        shape(s.shapes, MSO_SHAPE.ROUNDED_RECTANGLE, x, 3.95, 1.6, 0.85, fill=BLUE_PALE, line=PEN, width=2)
        hand(s.shapes, x, 4.0, 1.6, 0.7, "LSTM", 34, PEN, rot=0, align=PP_ALIGN.CENTER)
        if i < 2:
            block_arrow(s.shapes, x + 1.78, 4.27, 1.05, 0.24)
            text(s.shapes, x + 2.05, 3.85, 0.6, 0.3, f"h{'₁₂'[i]}", 16, PEN)
        block_arrow(s.shapes, x + 0.6, 3.42, 0.42, 0.22, rot=-90)
        # гаралт: бодлого бүрийн магадлал
        hs = [(.55, .8, .35, .65, .45), (.45, .85, .3, .75, .55), (.6, .9, .25, .8, .4)][i]
        hi = (1, 3, 0)[i]
        for k, v in enumerate(hs):
            bx = x + 0.05 + k * 0.31
            shape(s.shapes, MSO_SHAPE.RECTANGLE, bx, 3.1 - v * 1.05, 0.24, v * 1.05,
                  fill=STICKY if k == hi else PAPER, line=RED if k == hi else INK, width=2 if k == hi else 1)
        hand(s.shapes, x - 0.2, 1.55, 2.0, 0.45, f"q{'₂₃₄'[i]} ?", 24, RED, rot=-3, align=PP_ALIGN.CENTER)
    hand(s.shapes, 0.55, 4.12, 0.8, 0.5, "h₀", 24, PEN, rot=0)
    block_arrow(s.shapes, 9.18, 4.27, 0.7, 0.24)
    text(s.shapes, 10.0, 4.1, 0.6, 0.5, "…", 28, INK, bold=True)

    note(s.shapes, 10.45, 1.6, 2.35, 1.9, "Оролт\n(бодлого, зөв/буруу) хосыг нэг one-hot вектор болгоно", 14, rot=3, bold_first=True)
    note(s.shapes, 10.45, 3.95, 2.35, 2.3, "Гаралт\nбодлого бүрийг зөв бодох магадлал; зөвхөн дараагийн бодлогынх нь алдагдалд орно", 14,
         rot=-2, fill=PINK, bold_first=True)


# ---------------------------------------------------------------- өгөгдлийн эх сурвалж
def data_source(prs):
    s = new_slide("Өгөгдөл", "ASSISTments 2009–2010 · skill builder")
    text(s.shapes, 0.8, 1.6, 11.7, 0.5, "АНУ-ын Worcester Polytechnic Institute-ийн онлайн математикийн систем. "
         "Дунд сургуулийн сурагчид нэг чадварын бодлогыг эзэмших хүртлээ дараалан боддог.", 15, GREY)
    # хэвлэсэн хүснэгт: түүхий өгөгдлийн жишээ мөрүүд
    paper(s.shapes, 0.85, 2.45, 7.7, 3.35, -0.8)
    cols = [("order_id", 1.25), ("user_id", 1.0), ("skill_name", 2.0), ("correct", 0.95), ("attempts", 1.0), ("hints", 0.8)]
    rows = [("35450204", "70363", "Box and Whisker", "0", "2", "0"),
            ("35450295", "70363", "Box and Whisker", "1", "1", "0"),
            ("35450311", "70363", "Box and Whisker", "0", "14", "3"),
            ("35450555", "70363", "Box and Whisker", "1", "1", "0")]
    y = 2.7
    x = 1.1
    for name, w in cols:
        text(s.shapes, x, y, w, 0.3, name, 12, INK, font=MONO, bold=True)
        x += w
    rule(s.shapes, 1.1, y + 0.38, 8.2, y + 0.38, INK, 1)
    for r in rows:
        y += 0.5
        x = 1.1
        for (name, w), v in zip(cols, r):
            text(s.shapes, x, y, w, 0.3, v, 12, RED if name == "correct" else INK, font=MONO)
            x += w
    hand(s.shapes, 4.4, 5.2, 4.0, 0.45, "correct = таамаглах зорилт", 20, RED, rot=-2)
    text(s.shapes, 1.1, 5.25, 4.2, 0.3, "Нэг мөр = нэг бодлогын хариулт", 12, GREY)

    note(s.shapes, 9.0, 2.4, 3.55, 1.65, "A · зохиогчдын файл\nGitHub: chrispiech/DeepKnowledgeTracing\n4 217 сурагч · 525 534 хариулт", 13,
         rot=2, bold_first=True)
    note(s.shapes, 9.0, 4.35, 3.55, 1.65, "B · түүхий өгөгдөл\nskill_builder_data_corrected.csv\n401 756 мөр · 30 багана", 13,
         rot=-2, fill=MINT, bold_first=True)
    note(s.shapes, 0.85, 6.15, 11.7, 0.95, "B-г цэвэрлэсний дараа: 4 027 сурагч · 282 969 хариулт · 112 чадвар · 75 сургууль · 153 багш",
         14, rot=-0.5, fill=PAPER)


# ---------------------------------------------------------------- 4. өгөгдлийн олдвор
def data_finding(prs):
    s = new_slide("Олдвор", "Зохиогчдын файл дараалалгүй")
    chrono = [0, 0, 1, 0, 1, 1, 2, 0, 2, 2, 3, 1, 3, 3, 2, 4, 4, 3, 4, 0, 4, 1]
    rows = [("A · зохиогчдын файл", sorted(chrono), 2.15), ("B · жинхэнэ дараалал (order_id)", chrono, 3.45)]
    for label, seq, y in rows:
        text(s.shapes, 0.85, y - 0.42, 7, 0.3, label, 15, INK, bold=True)
        for i, k in enumerate(seq):
            shape(s.shapes, MSO_SHAPE.RECTANGLE, 0.85 + i * 0.52, y, 0.44, 0.44, fill=SKILL_COL[k], rot=(i * 7 % 5 - 2) * 0.8)
    hand(s.shapes, 6.9, 1.62, 5, 0.5, "чадвараар эрэмбэлсэн!", 28, RED, rot=-4)
    text(s.shapes, 0.85, 4.05, 11, 0.3, "Нэг сурагчийн хариултууд. Нэг өнгө = нэг чадвар (дүрслэл).", 13, GREY)

    note(s.shapes, 0.85, 4.75, 3.6, 2.15, "100%\nсурагчийн хариулт чадварын дугаараар эрэмбэлэгдсэн (A)", 15, rot=-2.5)
    note(s.shapes, 4.85, 4.7, 3.6, 2.15, "14.5%\nжинхэнэ дараалалд (B) ийм сурагч", 15, rot=1.5, fill=MINT)
    note(s.shapes, 8.85, 4.75, 3.6, 2.15, "4 217\nсурагч байна, өгүүлэлд 15 931 гэж бичсэн", 15, rot=-1, fill=PINK)


def big_first_line(slide, size=40):
    # наалт цаасны эхний мөрийг том тоо болгоно
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text[:1].isdigit() and "\n" in sh.text_frame.text:
            r = sh.text_frame.paragraphs[0].runs[0]
            r.font.size, r.font.bold = Pt(size), True


# ---------------------------------------------------------------- 5. туршилтууд
EXPERIMENTS = [("E1", "Давталт", "Зохиогчдын файл дээр 0.86 гарах уу?"),
               ("E2", "Цэвэр өгөгдөл", "Давхардалгүй, цаг хугацааны дараалалтай"),
               ("E3", "Эрэмбийн нөлөө", "Ижил хариултыг чадвараар эрэмбэлбэл?"),
               ("E4", "DKT+", "Тогтворгүй таамаглалыг засах регуляризац"),
               ("E5", "5-fold CV", "Өгүүллийн үнэлгээний арга"),
               ("E6", "Өгөгдлийн хэмжээ", "Хэдэн хариултаас DKT давуу болох вэ?"),
               ("E7", "Тайлбар", "Нэг сурагчийн мэдлэгийн явц")]


def experiments(prs):
    s = new_slide("Хийсэн ажил", "Долоон туршилт")
    paper(s.shapes, 0.85, 1.75, 7.4, 5.3, -1)
    y = 2.05
    for code, name, q in EXPERIMENTS:
        text(s.shapes, 1.2, y, 0.6, 0.35, code, 15, RED, bold=True)
        text(s.shapes, 1.85, y, 2.4, 0.35, name, 15, INK, bold=True)
        text(s.shapes, 4.15, y + 0.02, 3.6, 0.35, q, 12.5, GREY)
        rule(s.shapes, 1.15, y + 0.56, 7.9, y + 0.56, RULE, 0.75)
        y += 0.7
    note(s.shapes, 8.75, 1.8, 3.75, 2.25, "DKT-г PyTorch-оор эхнээс нь бичсэн\nLSTM · RNN · DKT+", 18, rot=2.5, bold_first=True)
    note(s.shapes, 8.75, 4.45, 3.75, 2.45, "4 суурь загвартай харьцуулсан\nMarginal · сүүлийн хариулт · BKT · PFA", 16,
         rot=-2, fill=MINT, bold_first=True)


# ---------------------------------------------------------------- төгсгөл
def closing(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shape(s.shapes, MSO_SHAPE.RECTANGLE, 0, 0, 13.333, 7.5, fill=DESK)
    text(s.shapes, 0.8, 2.55, 11.7, 1.0, "Асуулт байна уу?", 54, INK, bold=True, align=PP_ALIGN.CENTER)
    hand(s.shapes, 4.4, 3.75, 4.5, 0.7, "Анхаарал тавьсанд баярлалаа", 32, PEN, rot=-2, align=PP_ALIGN.CENTER)
    note(s.shapes, 3.3, 5.05, 6.7, 1.35,
         "Код: CS308_BD2_DKT_B231910012.ipynb\nDemo: CS308_BD2_demo_B231910012.ipynb\ngithub.com/mrbuus/Machine-Learning", 14, rot=-1.5,
         fill=PAPER)


# ---------------------------------------------------------------- кодын карт
import re

MONO = "Roboto Mono"
CODE_BG, TAPE = RGBColor(0x1E, 0x22, 0x30), RGBColor(0xF3, 0xEC, 0xD2)
C_TXT, C_KW, C_STR = RGBColor(0xE6, 0xE8, 0xEE), RGBColor(0xC7, 0x92, 0xEA), RGBColor(0xC3, 0xE8, 0x8D)
C_COM, C_NUM, C_FN = RGBColor(0x7F, 0x8C, 0x98), RGBColor(0xF7, 0x8C, 0x6C), RGBColor(0x82, 0xAA, 0xFF)
TOKEN = re.compile(r"(?P<com>#.*)|(?P<str>\"[^\"]*\"|'[^']*')|(?P<kw>\b(?:def|class|return|for|in|if|else|import|from|"
                   r"with|lambda|not|and|or|None|True|False|self|super)\b)|(?P<num>\b\d+(?:\.\d+)?\b)|(?P<fn>\b\w+(?=\())")
LINE = 0.27      # мөрийн өндөр, инч (Pt(19.5))


def code_card(s, x, y, w, code, size=13):
    """Хар өнгийн кодын карт, дээрээ туузтай. Мөр бүрийн y-г буцаана."""
    lines = code.strip("\n").split("\n")
    h = 0.5 + LINE * len(lines)
    shape(s.shapes, MSO_SHAPE.RECTANGLE, x + 0.08, y + 0.09, w, h, fill=SHADOW, rot=-0.6)
    shape(s.shapes, MSO_SHAPE.RECTANGLE, x, y, w, h, fill=CODE_BG, rot=-0.6)
    for tx in (x + 0.35, x + w - 1.35):
        shape(s.shapes, MSO_SHAPE.RECTANGLE, tx, y - 0.16, 1.0, 0.32, fill=TAPE, rot=(-6, 5)[tx > x + 1])
    box = s.shapes.add_textbox(Inches(x + 0.3), Inches(y + 0.25), Inches(w - 0.5), Inches(h - 0.4))
    tf = box.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = Pt(LINE * 72)
        pos = 0
        for m in TOKEN.finditer(line):
            if m.start() > pos:
                run(p, line[pos:m.start()], C_TXT, size)
            col = {"com": C_COM, "str": C_STR, "kw": C_KW, "num": C_NUM, "fn": C_FN}[m.lastgroup]
            run(p, m.group(), col, size)
            pos = m.end()
        run(p, line[pos:] or " ", C_TXT, size)
    box.rotation = -0.6
    return lambda i: y + 0.25 + LINE * i + LINE / 2


def run(p, s, color, size):
    r = p.add_run()
    r.text = s
    r.font.name, r.font.size, r.font.color.rgb = MONO, Pt(size), color


def pin(s, ly, x_from, x_note, note_txt, color=RED, size=21, w=3.3):
    """Улаан сум кодын мөр рүү заана, хажууд нь гар бичмэл тайлбар (нэг мөр)."""
    block_arrow(s.shapes, x_note - 0.62, ly - 0.08, 0.5, 0.16, rot=180, color=color)
    box = hand(s.shapes, x_note, ly - 0.2, w, 0.4, note_txt, size, color, rot=-1)
    box.text_frame.word_wrap = False


def code_data(prs):
    s = new_slide("Код · 1", "Өгөгдлийг цэвэрлэх")
    ly = code_card(s, 0.85, 1.85, 8.2, """
raw = pd.read_csv(B_CSV, usecols=["order_id", "user_id",
                  "skill_id", "skill_name", "correct"])

clean = (raw.dropna(subset=["skill_id"])
            .drop_duplicates("order_id")
            .sort_values(["user_id", "order_id"]))

clean["q"] = clean.skill_id.map(sid2idx)
B_all = [(g.q.values, g.correct.values)
         for _, g in clean.groupby("user_id")]
""")
    pin(s, ly(4), 9.05, 9.55, "чадвар хоосон: 63 755")
    pin(s, ly(5), 9.05, 9.55, "давхардал: 54 896")
    pin(s, ly(6), 9.05, 9.55, "жинхэнэ цагийн дараалал!")
    pin(s, ly(9), 9.05, 9.55, "сурагч болгонд (q, a)", PEN)
    note(s.shapes, 0.85, 5.6, 5.4, 1.4, "Эх файлд 401 756 мөр · 4 217 сурагч\nЦэвэрлэсний дараа 4 027 сурагч · 282 969 хариулт · 112 чадвар",
         15, rot=-1.5, fill=PAPER, bold_first=True)
    note(s.shapes, 6.65, 5.65, 5.9, 1.35, "order_id нь систем хариултыг хадгалсан дараалал тул түүгээр эрэмбэлбэл цаг хугацааны дараалал сэргэнэ",
         15, rot=1.2, fill=MINT)


def code_input(prs):
    s = new_slide("Код · 2", "(бодлого, зөв/буруу) хосыг тоо болгох")
    ly = code_card(s, 0.85, 1.85, 7.6, """
x = q + M * a               # M = 112

x[i, :n]      = q[:-1] + M * a[:-1]
q_next[i, :n] = q[1:]
a_next[i, :n] = a[1:]
mask[i, :n]   = True

one_hot = F.one_hot(x, 2 * M)    # (B, T, 224)
""")
    pin(s, ly(0), 8.45, 8.95, "хос = нэг индекс")
    pin(s, ly(2), 8.45, 8.95, "оролт: t = 1 ... T-1", PEN)
    pin(s, ly(3), 8.45, 8.95, "зорилт: дараагийн бодлого", PEN)
    pin(s, ly(5), 8.45, 8.95, "padding-ийг алгасна")

    paper(s.shapes, 0.85, 4.85, 11.7, 2.2, 0.5)
    text(s.shapes, 1.15, 5.05, 11.2, 0.35, "Жишээ: «Бутархай нэмэх, хасах» (q = 73) бодлогыг зөв (a = 1) бодсон", 15, INK, bold=True)
    text(s.shapes, 1.15, 5.42, 11.2, 0.35, "x = 73 + 112 · 1 = 185  →  224 урттай вектор, зөвхөн 185-р байрлал нь 1", 15, GREY)
    n, x0, cw = 32, 1.15, 0.34
    for i in range(n):
        lit = i == 26
        shape(s.shapes, MSO_SHAPE.RECTANGLE, x0 + i * cw, 5.95, cw - 0.05, 0.42, fill=RED if lit else PAPER,
              line=INK if not lit else RED, width=0.75)
        text(s.shapes, x0 + i * cw, 6.02, cw - 0.05, 0.3, "1" if lit else "0", 11, PAPER if lit else GREY, align=PP_ALIGN.CENTER)
    text(s.shapes, x0, 6.45, 2.0, 0.25, "0 (зөв, q=0)", 10.5, GREY)
    text(s.shapes, x0 + 24 * cw, 6.45, 2.2, 0.25, "185", 11, RED, bold=True)
    text(s.shapes, x0 + n * cw - 1.9, 6.45, 1.9, 0.25, "223", 10.5, GREY, align=PP_ALIGN.RIGHT)


def code_model(prs, params=None):
    s = new_slide("Код · 3", "DKT загвар: 10 мөр PyTorch")
    ly = code_card(s, 0.85, 1.85, 8.6, """
class DKT(nn.Module):
    def __init__(self, M, hidden=200, dropout=0.2):
        super().__init__()
        self.M = M
        self.rnn  = nn.LSTM(2 * M, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out  = nn.Linear(hidden, M)

    def forward(self, x, state=None):
        h, state = self.rnn(F.one_hot(x, 2 * self.M).float(), state)
        return self.out(self.drop(h)), state
""")
    pin(s, ly(4), 9.45, 9.95, "мэдлэгийн вектор h", PEN, w=2.7)
    pin(s, ly(5), 9.45, 9.95, "гаралт руу л", RED, w=2.7)
    pin(s, ly(6), 9.45, 9.95, "чадвар болгонд 1 logit", RED, w=2.7)
    pin(s, ly(10), 9.45, 9.95, "(B, T, M) logit", PEN, w=2.7)
    txt = "Dropout-ийг зөвхөн h → y замд хэрэглэнэ; рекуррент холбоос эвдрэхгүй (өгүүллийн 3.3)"
    note(s.shapes, 0.85, 5.55, 6.3, 1.45, txt, 15, rot=-1.2, fill=PAPER)
    note(s.shapes, 7.55, 5.55, 5.0, 1.45, f"{params:,} параметр".replace(",", " ") + "\nBKT-д 448" if params else
         "Параметрийн тоо\nBKT-д 448", 17, rot=1.5, bold_first=True)


def code_loss(prs):
    s = new_slide("Код · 4", "Алдагдлын функц: DKT-ийн гол санаа")
    text(s.shapes, 0.8, 1.65, 11.7, 0.5, "Загвар алхам бүрт 112 таамаглал гаргадаг ч бид зөвхөн дараагийн бодлогын хариултыг мэднэ.", 17, GREY)
    ly = code_card(s, 0.85, 2.4, 8.9, """
def dkt_loss(logits, q_next, a_next, mask):
    z = logits.gather(2, q_next.unsqueeze(-1)).squeeze(-1)
    z = z[mask]
    loss = F.binary_cross_entropy_with_logits(
               z, a_next[mask].float())
    return loss, z
""")
    pin(s, ly(1), 9.75, 10.25, "дараагийн бодлогынх л", w=2.4)
    pin(s, ly(2), 9.75, 10.25, "padding-ийг хаяна", w=2.4)
    pin(s, ly(3), 9.75, 10.25, "sigmoid + BCE", PEN, w=2.4)
    paper(s.shapes, 0.85, 4.95, 6.0, 2.05, -1)
    text(s.shapes, 1.15, 5.15, 5.5, 0.35, "Өгүүллийн (3) тэгшитгэл", 14, GREY, bold=True)
    text(s.shapes, 1.15, 5.55, 5.5, 0.6, "L = Σ  ℓ( yₜᵀ δ(qₜ₊₁),  aₜ₊₁ )", 24, INK)
    text(s.shapes, 1.15, 6.25, 5.5, 0.6, "gather нь yₜᵀ δ(qₜ₊₁) буюу M элементээс нэгийг сонгоно", 13, GREY)
    note(s.shapes, 7.25, 5.0, 5.3, 2.0, "Өөрийгөө шалгах\nгараар бодсон BCE-тэй assert-оор тулгасан: padding алхам алдагдалд нөлөөлөхгүй",
         15, rot=1.5, fill=MINT, bold_first=True)


def code_train(prs):
    s = new_slide("Код · 5", "Сургалт ба үнэлгээ")
    ly = code_card(s, 0.85, 1.85, 8.9, """
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for x, q, a, mask in batches(chunk(train), bs=100):
    logits, _ = model(x)
    loss, _ = dkt_loss(logits, q, a, mask)
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

auc = roc_auc_score(*dkt_predict(model, val))
if auc > best: best, best_state = auc, model.state_dict()
""")
    pin(s, ly(1), 9.75, 10.25, "200 алхмын цонх", PEN, w=2.4)
    pin(s, ly(5), 9.75, 10.25, "градиент тэсрэхээс хамгаална", w=2.6)
    pin(s, ly(8), 9.75, 10.25, "early stopping", PEN, w=2.4)
    note(s.shapes, 0.85, 5.5, 5.6, 1.5, "Сургалтад урт дарааллыг 200 алхмаар хуваана", 15, rot=-1.5, fill=PAPER)
    note(s.shapes, 6.85, 5.5, 5.7, 1.5, "Үнэлгээнд далд төлөвийг цонхноос цонх руу дамжуулна: суурь загваруудтай ижил зорилт",
         15, rot=1.2, fill=MINT)


def code_bkt(prs):
    s = new_slide("Код · 6", "Суурь загвар BKT ба олдсон алдаа")
    ly = code_card(s, 0.85, 1.85, 8.3, """
def bkt_update(L, o, G, S):
    p = L * (1 - S) + (1 - L) * G      # P(correct)
    q = (1 - L) * (1 - G) + L * S      # P(wrong), not 1 - p
    post = L * (1 - S) / p if o else L * S / q
    return (p if o else q), post

L = np.clip(post + (1 - post) * T, EPS, 1 - EPS)
""")
    pin(s, ly(2), 9.15, 9.65, "1 - p-г шууд тооцно", w=3.0)
    pin(s, ly(6), 9.15, 9.65, "P(L) > 1 болохоос сэргийлнэ", w=3.0)
    note(s.shapes, 0.85, 4.6, 5.8, 2.4,
         "Олдсон алдаа\nP(L) ≈ 1 ба сурагч дараалан буруу бодоход бөөрөнхийлөлтийн алдаа алхам бүрт ~18 дахин өсч, P(L) > 1, p < 0 болж байсан",
         15, rot=-1.5, fill=PINK, bold_first=True)
    note(s.shapes, 7.05, 4.65, 5.5, 2.35, "Бусад суурь загвар\nMarginal: чадварын дундаж\nСүүлийн хариулт: параметргүй дүрэм\nPFA: логистик регресс",
         15, rot=1.2, bold_first=True)


# ---------------------------------------------------------------- үр дүнгийн слайдууд (results.json-оос)
import json
import math
import sys

RES_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results.json")
R = json.load(open(RES_PATH, encoding="utf-8")) if os.path.exists(RES_PATH) else None
ORANGE, LGREY = RGBColor(0xE0, 0x8A, 0x1E), RGBColor(0xA9, 0xAD, 0xB4)
MODELS = ["Marginal", "Сүүлийн хариулт", "PFA", "BKT", "DKT-LSTM"]
LABEL = {"Сүүлийн хариулт": "Сүүлийн\nхариулт", "DKT-LSTM": "DKT"}


def bars(shapes, x, y, w, h, cats, series, y0=0.5, y1=0.9, step=0.1):
    """series: [(нэр, өнгө, [утга...])]. Тэнхлэг, туслах шугам, багана, утгын шошго зурна."""
    Y = lambda v: y + h - h * (v - y0) / (y1 - y0)
    v = y0
    while v <= y1 + 1e-9:
        rule(shapes, x, Y(v), x + w, Y(v), RGBColor(0xD9, 0xD3, 0xC7), 0.75)
        text(shapes, x - 0.55, Y(v) - 0.12, 0.45, 0.25, f"{v:.1f}", 11, GREY, align=PP_ALIGN.RIGHT)
        v += step
    gw = w / len(cats)
    bw = min(0.62, (gw - 0.3) / len(series))
    for i, c in enumerate(cats):
        x0 = x + i * gw + (gw - bw * len(series)) / 2
        for k, (_, col, vals) in enumerate(series):
            val = vals[i]
            if val is None:
                continue
            shape(shapes, MSO_SHAPE.RECTANGLE, x0 + k * bw + 0.03, Y(val), bw - 0.06, Y(y0) - Y(val), fill=col)
            if k == 0:   # олон цуваатай үед зөвхөн эхнийх нь шошготой: бусад нь давхацна
                text(shapes, x0 + k * bw - 0.2, Y(val) - 0.3, bw + 0.4, 0.25, f"{val:.3f}", 12.5,
                     INK, bold=True, align=PP_ALIGN.CENTER)
        text(shapes, x + i * gw, y + h + 0.1, gw, 0.5, LABEL.get(c, c), 13, INK, align=PP_ALIGN.CENTER)
    rule(shapes, x, Y(y0), x + w, Y(y0), INK, 1.25)
    return Y


def legend(shapes, x, y, items):
    for name, col in items:
        shape(shapes, MSO_SHAPE.RECTANGLE, x, y + 0.05, 0.22, 0.22, fill=col)
        text(shapes, x + 0.3, y, 3.2, 0.3, name, 12.5, INK)
        x += 0.55 + len(name) * 0.105


def result_e1(prs):
    s = new_slide("Туршилт 1 · Давталт", "Зохиогчдын файл дээр давтахад")
    paper(s.shapes, 0.85, 1.75, 7.6, 5.3, -0.8)
    A = R["A"]
    Y = bars(s.shapes, 1.65, 2.2, 6.5, 3.9, MODELS, [("", LGREY, [A[m] for m in MODELS])])
    gw = 6.5 / len(MODELS)
    for m, pv in R["paper"].items():
        i = MODELS.index(m)
        rule(s.shapes, 1.65 + i * gw + 0.12, Y(pv), 1.65 + (i + 1) * gw - 0.12, Y(pv), RED, 2.5)
        hand(s.shapes, 1.65 + (i + 1) * gw - 0.2, Y(pv) - 0.3, 0.8, 0.4, f"{pv:.2f}", 22, RED, rot=-3)
    text(s.shapes, 1.25, 6.62, 7, 0.3, "Саарал = миний test AUC · улаан зураас = өгүүлэлд мэдээлсэн", 11.5, GREY)
    note(s.shapes, 8.95, 1.8, 3.6, 2.3, f"DKT {A['DKT-LSTM']:.3f}\nөгүүлэлд 0.86. Давталт амжилттай.", 18, rot=2.5, bold_first=True)
    note(s.shapes, 8.95, 4.45, 3.6, 2.45,
         f"BKT {A['BKT']:.3f}\nөгүүлэлд 0.67. Энгийн «сүүлийн хариултаа давтах» дүрэм ч {A['Сүүлийн хариулт']:.3f}",
         16, rot=-2, fill=PINK, bold_first=True)


def result_e23(prs):
    s = new_slide("Туршилт 2–3 · Цэвэр өгөгдөл ба эрэмбэ", "Жинхэнэ дарааллаар сургахад")
    paper(s.shapes, 0.85, 1.75, 8.2, 5.3, 0.6)
    B, S_, A = R["B"], R["B_sorted"], R["A"]
    bars(s.shapes, 1.65, 2.45, 7.1, 3.65, MODELS, [("B", PEN, [B[m] for m in MODELS]),
                                                  ("S", ORANGE, [S_[m] for m in MODELS]),
                                                  ("A", LGREY, [A[m] for m in MODELS])])
    legend(s.shapes, 1.3, 1.98, [("B: цаг хугацааны", PEN), ("B: чадвараар эрэмбэлсэн", ORANGE), ("A: зохиогчдын файл", LGREY)])
    best = max(("BKT", "PFA"), key=lambda k: B[k])
    d = lambda k: S_[k] - B[k]
    sg = lambda v: "±0.000" if abs(v) < 5e-4 else f"{v:+.3f}"
    note(s.shapes, 9.5, 1.8, 3.1, 2.45, f"DKT {B['DKT-LSTM']:.3f}\nжинхэнэ дараалалд; {best} {B[best]:.3f}", 18, rot=2.5,
         bold_first=True, fill=BLUE_PALE)
    note(s.shapes, 9.5, 4.6, 3.1, 2.3, f"Эрэмбэлэхэд\nDKT {sg(d('DKT-LSTM'))}, BKT {sg(d('BKT'))}, PFA {sg(d('PFA'))}", 16,
         rot=-2, bold_first=True)


def result_plus(prs):
    s = new_slide("Туршилт 4 · Сайжруулалт", "DKT+: таамаглалыг тогтворжуулах")
    ly = code_card(s, 0.85, 1.7, 9.4, """
loss += lam_r * bce(y[t, q_t], a_t)               # recall the current answer
d = y[:, 1:] - y[:, :-1]
loss += lam_1 * d.abs().mean() + lam_2 * d.pow(2).mean()   # smooth
""", size=12.5)
    pin(s, ly(0), 10.25, 10.75, "саяхны хариулт", w=2.0)
    pin(s, ly(2), 10.25, 10.75, "жигд таамаглал", PEN, w=2.0)
    P = R["plus"]
    specs = [("test AUC", "AUC", "их = сайн", 3), ("долгионтолт w1", "Долгионтолт", "бага = сайн", 4), ("нийцэл", "Нийцэл", "их = сайн", 3)]
    for j, (key, name, hint, dp) in enumerate(specs):
        x = 0.9 + j * 4.15
        paper(s.shapes, x, 3.15, 3.75, 3.85, (-1.5, 1, -0.8)[j])
        text(s.shapes, x, 3.3, 3.75, 0.4, name, 20, INK, bold=True, align=PP_ALIGN.CENTER)
        text(s.shapes, x, 3.7, 3.75, 0.3, hint, 12, GREY, align=PP_ALIGN.CENTER)
        a, b = P["DKT"][key], P["DKT+"][key]
        top = max(a, b) * 1.1
        for k, (lab, v, col) in enumerate([("DKT", a, LGREY), ("DKT+", b, RGBColor(0x2A, 0x94, 0x60))]):
            bh = 1.9 * v / top
            bx = x + 0.75 + k * 1.3
            shape(s.shapes, MSO_SHAPE.RECTANGLE, bx, 6.2 - bh, 0.95, bh, fill=col)
            text(s.shapes, bx - 0.2, 6.2 - bh - 0.32, 1.35, 0.3, f"{v:.{dp}f}", 13, INK, bold=True, align=PP_ALIGN.CENTER)
            text(s.shapes, bx - 0.2, 6.3, 1.35, 0.3, lab, 13, INK, align=PP_ALIGN.CENTER)
        rule(s.shapes, x + 0.5, 6.2, x + 3.25, 6.2, INK, 1.25)


def result_size(prs):
    s = new_slide("Туршилт 6 · Өгөгдлийн хэмжээ", "DKT-д хэр их өгөгдөл хэрэгтэй вэ?")
    paper(s.shapes, 0.85, 1.75, 8.3, 5.3, -0.6)
    C = R["curve"]
    xs = [c["хариулт"] for c in C]
    series = [("Marginal", LGREY), ("Сүүлийн хариулт", RGBColor(0x7E, 0x57, 0xC2)), ("BKT", ORANGE),
              ("PFA", RGBColor(0x2A, 0x94, 0x60)), ("DKT-LSTM", RED)]
    vals = [c[n] for c in C for n, _ in series]
    y0, y1 = math.floor(min(vals) * 20) / 20, math.ceil(max(vals) * 20) / 20
    X0, Yt, W, H = 1.75, 2.15, 5.6, 4.0
    X = lambda v: X0 + W * (math.log10(v) - math.log10(xs[0])) / (math.log10(xs[-1]) - math.log10(xs[0]))
    Y = lambda v: Yt + H - H * (v - y0) / (y1 - y0)
    v = y0
    while v <= y1 + 1e-9:
        rule(s.shapes, X0, Y(v), X0 + W, Y(v), RGBColor(0xD9, 0xD3, 0xC7), 0.75)
        text(s.shapes, X0 - 0.6, Y(v) - 0.12, 0.5, 0.25, f"{v:.2f}", 11, GREY, align=PP_ALIGN.RIGHT)
        v += 0.05
    for xv in xs:
        text(s.shapes, X(xv) - 0.4, Yt + H + 0.08, 0.8, 0.25, f"{xv / 1000:.0f}K", 11, GREY, align=PP_ALIGN.CENTER)
    text(s.shapes, X0, Yt + H + 0.38, W, 0.3, "сургалтын хариултын тоо (log)", 12, GREY, align=PP_ALIGN.CENTER)
    ends = []
    for name, col in series:
        ys = [c[name] for c in C]
        bold = name == "DKT-LSTM"
        for a, b, ya, yb in zip(xs, xs[1:], ys, ys[1:]):
            rule(s.shapes, X(a), Y(ya), X(b), Y(yb), col, 4 if bold else 2.25)
        for xv, yv in zip(xs, ys):
            r = 0.09 if bold else 0.07
            shape(s.shapes, MSO_SHAPE.OVAL, X(xv) - r, Y(yv) - r, 2 * r, 2 * r, fill=PAPER, line=col, width=2)
        ends.append([Y(ys[-1]), name, col, bold])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.3)
    for yy, name, col, bold in ends:
        text(s.shapes, X0 + W + 0.15, yy - 0.14, 1.6, 0.3, "DKT" if bold else name, 13 if bold else 11.5, col, bold=bold)
    cross = next((c for c in C if c["DKT-LSTM"] >= max(c["BKT"], c["PFA"])), None)
    msg = (f"{cross['хариулт'] / 1000:.0f} мянган хариултаас\nDKT нь BKT, PFA-г давсан" if cross
           else "Энэ өгөгдөлд DKT\nBKT, PFA-г давсангүй")
    note(s.shapes, 9.6, 1.8, 3.0, 2.45, msg, 18, rot=2.5, bold_first=True)
    note(s.shapes, 9.6, 4.6, 3.0, 2.3, "pimath.mn\nэхлээд BKT/PFA, өгөгдөл хуримтлагдсаны дараа DKT", 17, rot=-2,
         fill=MINT, bold_first=True)


def demo_slide(prs, img=os.path.join(HERE, "demo_shot.png")):
    s = new_slide("Амьд demo", "Загвараа яг одоо ажиллуулъя")
    ly = code_card(s, 0.85, 1.75, 6.3, """
ck = torch.load("dkt_demo.pt")
model.load_state_dict(ck["state"])

def knowledge(history):
    q = torch.tensor([idx(n) for n, _ in history])
    a = torch.tensor([c for _, c in history])
    logits, _ = model((q + M * a).unsqueeze(0))
    return torch.sigmoid(logits)[0]

student = [("Addition and Subtraction Integers", 1)] * 3 \
        + [("Addition and Subtraction Fractions", 0)] * 3
show(student)
""", size=11.5)
    paper(s.shapes, 7.45, 1.7, 5.1, 3.6, 1.2)
    if os.path.exists(img):
        s.shapes.add_picture(img, Inches(7.6), Inches(1.85), width=Inches(4.8))
    else:
        text(s.shapes, 7.6, 3.3, 4.8, 0.5, "[demo-ийн гаралт]", 16, GREY, align=PP_ALIGN.CENTER)
    note(s.shapes, 7.45, 5.6, 5.1, 1.4, "Сургалтгүй, секундэд ажиллана. Чадвар, 1/0-ийг өөрчлөөд дахин ажиллуулахад таамаглал шууд өөрчлөгдөнө",
         14, rot=-1.5, fill=MINT)


def conclusion(prs, items):
    s = new_slide("Дүгнэлт", "Юу сурсан бэ?")
    paper(s.shapes, 0.85, 1.75, 11.6, 5.3, -0.5)
    y = 2.15
    for item in items:
        mark(s.shapes, True, 1.2, y - 0.02, 0.42)
        text(s.shapes, 1.85, y, 10.3, 1.0, item, 17, INK)
        y += 1.2


cover(prs)
problem(prs)
model(prs)
data_source(prs)
data_finding(prs)
big_first_line(prs.slides[-1])
code_data(prs)
code_input(prs)
code_model(prs, R["params"] if R else None)
code_loss(prs)
code_train(prs)
code_bkt(prs)
experiments(prs)
if R:
    result_e1(prs)
    result_e23(prs)
    result_plus(prs)
    result_size(prs)
    demo_slide(prs)
    CONCL = os.path.join(HERE, "conclusion.json")
    conclusion(prs, json.load(open(CONCL, encoding="utf-8")) if os.path.exists(CONCL) else ["[дүгнэлт]"])
closing(prs)
out = os.path.join(HERE, "DKT_presentation.pptx")
prs.save(out)
print(out, f"{os.path.getsize(out) / 1024:.0f} KB")
