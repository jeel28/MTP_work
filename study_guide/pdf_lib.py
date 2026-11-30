"""reportlab helpers for the study guide (fonts, styles, tables, callouts, figures, TOC + PDF outline)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / '_pylibs'))

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

SYS = Path('/System/Library/Fonts/Supplemental')
pdfmetrics.registerFont(TTFont('Body', str(SYS / 'Arial.ttf')))
pdfmetrics.registerFont(TTFont('Body-Bold', str(SYS / 'Arial Bold.ttf')))
pdfmetrics.registerFont(TTFont('Body-Italic', str(SYS / 'Arial Italic.ttf')))
pdfmetrics.registerFont(TTFont('Body-BoldItalic', str(SYS / 'Arial Bold Italic.ttf')))
pdfmetrics.registerFont(TTFont('Mono', str(SYS / 'Courier New.ttf')))
pdfmetrics.registerFont(TTFont('Mono-Bold', str(SYS / 'Courier New Bold.ttf')))
pdfmetrics.registerFontFamily('Body', normal='Body', bold='Body-Bold', italic='Body-Italic', boldItalic='Body-BoldItalic')
pdfmetrics.registerFontFamily('Mono', normal='Mono', bold='Mono-Bold', italic='Mono', boldItalic='Mono-Bold')

INK = colors.HexColor('#17252E')
BODYC = colors.HexColor('#2E3E48')
MUTED = colors.HexColor('#5F707B')
TEAL = colors.HexColor('#0E7C86')
TEAL_L = colors.HexColor('#E3F1F2')
BLUE = colors.HexColor('#2F5D8A')
BLUE_L = colors.HexColor('#E4EDF6')
AMBER = colors.HexColor('#E8A33D')
AMBER_L = colors.HexColor('#FFF4DC')
CORAL = colors.HexColor('#C8553D')
CORAL_L = colors.HexColor('#FBE9E4')
GREEN = colors.HexColor('#3E8E5A')
GREEN_L = colors.HexColor('#E5F3EA')
GREY_L = colors.HexColor('#F2F5F6')
LINE = colors.HexColor('#D5DDE1')

PAGE_W, PAGE_H = A4
LM = RM = 18 * mm
TM, BM = 20 * mm, 18 * mm
CW = PAGE_W - LM - RM

S = {
    'body': ParagraphStyle('body', fontName='Body', fontSize=9.6, leading=13.8, textColor=BODYC, spaceAfter=5.5, alignment=TA_LEFT),
    'h1': ParagraphStyle('H1', fontName='Body-Bold', fontSize=19, leading=23, textColor=TEAL, spaceBefore=0, spaceAfter=10),
    'h2': ParagraphStyle('H2', fontName='Body-Bold', fontSize=13, leading=17, textColor=INK, spaceBefore=10, spaceAfter=5),
    'h3': ParagraphStyle('H3', fontName='Body-Bold', fontSize=10.5, leading=14, textColor=TEAL, spaceBefore=6, spaceAfter=3),
    'bullet': ParagraphStyle('bullet', fontName='Body', fontSize=9.6, leading=13.6, textColor=BODYC, leftIndent=14, bulletIndent=3, spaceAfter=3),
    'cell': ParagraphStyle('cell', fontName='Body', fontSize=8.3, leading=10.6, textColor=INK),
    'cellb': ParagraphStyle('cellb', fontName='Body-Bold', fontSize=8.3, leading=10.6, textColor=INK),
    'cellh': ParagraphStyle('cellh', fontName='Body-Bold', fontSize=8.3, leading=10.6, textColor=colors.white),
    'cap': ParagraphStyle('cap', fontName='Body-Italic', fontSize=8.4, leading=11, textColor=MUTED, spaceBefore=2, spaceAfter=8),
    'code': ParagraphStyle('code', fontName='Mono', fontSize=8.4, leading=11, textColor=INK),
    'toc1': ParagraphStyle('toc1', fontName='Body-Bold', fontSize=10.5, leading=15, textColor=INK, leftIndent=0, spaceBefore=3),
    'toc2': ParagraphStyle('toc2', fontName='Body', fontSize=9, leading=12.5, textColor=BODYC, leftIndent=14),
    'cover_t': ParagraphStyle('cover_t', fontName='Body-Bold', fontSize=30, leading=36, textColor=INK, spaceAfter=10),
    'cover_s': ParagraphStyle('cover_s', fontName='Body', fontSize=13, leading=19, textColor=MUTED, spaceAfter=6),
}


def P(text, style='body'):
    return Paragraph(text, S[style])


def H1(text):
    return Paragraph(text, S['h1'])


def H2(text):
    return Paragraph(text, S['h2'])


def H3(text):
    return Paragraph(text, S['h3'])


def B(items, style='bullet'):
    return [Paragraph(t, S[style], bulletText='\u2022') for t in items]


def N(items):
    return [Paragraph(t, S['bullet'], bulletText=f'{i}.') for i, t in enumerate(items, 1)]


def sp(h=4):
    return Spacer(1, h)


def callout(title, paras, kind='note'):
    pal = {'note': (TEAL_L, TEAL), 'warn': (AMBER_L, AMBER), 'bad': (CORAL_L, CORAL), 'good': (GREEN_L, GREEN), 'info': (BLUE_L, BLUE)}[kind]
    head = ParagraphStyle('ch', fontName='Body-Bold', fontSize=8.6, leading=11, textColor=pal[1], spaceAfter=2)
    inner = [Paragraph(title.upper(), head)]
    for t in paras:
        inner.append(Paragraph(t, ParagraphStyle('cb', fontName='Body', fontSize=9.2, leading=13, textColor=INK, spaceAfter=3)))
    t = Table([[inner]], colWidths=[CW])
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), pal[0]), ('BOX', (0, 0), (-1, -1), 1, pal[1]),
                           ('LEFTPADDING', (0, 0), (-1, -1), 9), ('RIGHTPADDING', (0, 0), (-1, -1), 9),
                           ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
    return [t, sp(7)]


def code(text):
    lines = text.strip('\n').split('\n')
    para = Paragraph('<br/>'.join(l.replace(' ', '&nbsp;').replace('<', '&lt;') for l in lines), S['code'])
    t = Table([[para]], colWidths=[CW])
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), GREY_L), ('BOX', (0, 0), (-1, -1), 0.6, LINE),
                           ('LEFTPADDING', (0, 0), (-1, -1), 8), ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
    return [t, sp(7)]


def table(rows, widths, header=True, bold_first=True, zebra=True, align=None, hl_rows=None, size=None):
    """rows: list of list of str (markup allowed). widths: fractions of CW."""
    data = []
    for ri, row in enumerate(rows):
        out = []
        for ci, c in enumerate(row):
            if header and ri == 0:
                st = S['cellh']
            elif ci == 0 and bold_first:
                st = S['cellb']
            else:
                st = S['cell']
            if align and align[ci] != 'l':
                st = ParagraphStyle('x', parent=st, alignment={'c': 1, 'r': 2}[align[ci]])
            out.append(Paragraph(str(c), st))
        data.append(out)
    t = Table(data, colWidths=[w * CW for w in widths], repeatRows=1 if header else 0)
    cmds = [('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('LEFTPADDING', (0, 0), (-1, -1), 5), ('RIGHTPADDING', (0, 0), (-1, -1), 5),
            ('TOPPADDING', (0, 0), (-1, -1), 3.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
            ('LINEBELOW', (0, 0), (-1, -1), 0.4, LINE), ('BOX', (0, 0), (-1, -1), 0.6, LINE)]
    if header:
        cmds.append(('BACKGROUND', (0, 0), (-1, 0), INK))
    if zebra:
        for r in range(1 if header else 0, len(rows)):
            if (r % 2) == 0:
                cmds.append(('BACKGROUND', (0, r), (-1, r), GREY_L))
    for r, col in (hl_rows or {}).items():
        cmds.append(('BACKGROUND', (0, r), (-1, r), col))
    t.setStyle(TableStyle(cmds))
    return [t, sp(8)]


def fig(path, caption, width=1.0, max_h=None):
    p = Path(path)
    w0, h0 = PILImage.open(p).size
    w = CW * width
    h = w * h0 / w0
    if max_h and h > max_h:
        w, h = w * max_h / h, max_h
    img = Image(str(p), width=w, height=h)
    img.hAlign = 'CENTER'
    return KeepTogether([img, Paragraph(caption, S['cap'])])


class Doc(BaseDocTemplate):
    def __init__(self, fn, title):
        super().__init__(fn, pagesize=A4, leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM,
                         title=title, author='MTP study guide')
        fr = Frame(LM, BM, CW, PAGE_H - TM - BM, id='f', leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate(id='main', frames=[fr], onPage=self._page)])
        self._n = 0
        self.entries = []
        self.title_short = title

    def _page(self, canv, doc):
        if doc.page == 1:
            return
        canv.saveState()
        canv.setFont('Body', 8)
        canv.setFillColor(MUTED)
        canv.drawString(LM, 10 * mm, self.title_short)
        canv.drawRightString(PAGE_W - RM, 10 * mm, f'Page {doc.page}')
        canv.setStrokeColor(LINE)
        canv.line(LM, 13 * mm, PAGE_W - RM, 13 * mm)
        canv.restoreState()

    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name in ('H1', 'H2'):
            lvl = 0 if fl.style.name == 'H1' else 1
            text = fl.getPlainText()
            key = f'h{self._n}'
            self._n += 1
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, lvl, closed=(lvl == 1))
            self.entries.append((lvl, text, self.page))


def make_toc():
    toc = TableOfContents()
    toc.levelStyles = [S['toc1'], S['toc2']]
    toc.dotsMinLevel = 0
    return toc
