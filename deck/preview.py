"""Rough layout preview (no LibreOffice available): draws shapes, tables and text of the .pptx to PNGs.
Charts are drawn as labelled placeholders. Use only to catch overlaps and overflow, not for final looks.
Usage: python3 deck/preview.py [slide numbers...]
"""
import os
import sys
from pptx import Presentation
from pptx.util import Emu
from pptx.enum.shapes import MSO_SHAPE_TYPE
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(__file__)
SRC = os.environ.get('PREVIEW_SRC', os.path.join(HERE, '..', 'MTP_PhD_Guide_Review.pptx'))
OUTD = os.path.join(HERE, 'preview')
os.makedirs(OUTD, exist_ok=True)
DPI = 96
FR = '/System/Library/Fonts/Supplemental/Arial.ttf'
FB = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
_c = {}


def font(sz, bold):
    k = (round(sz * DPI / 72), bold)
    if k not in _c:
        _c[k] = ImageFont.truetype(FB if bold else FR, k[0])
    return _c[k]


def px(emu):
    return int(Emu(emu).inches * DPI)


def color(c, default=None):
    try:
        return '#' + str(c.rgb)
    except Exception:
        return default


def draw_text(d, tf, x, y, w, h, ml, mt, anchor=None):
    lines = []   # (text, font, color, x_off)
    total = 0
    for p in tf.paragraphs:
        runs = [(r.text, r.font.size.pt if r.font.size else 14, bool(r.font.bold), color(r.font.color, '#000000')) for r in p.runs]
        if not runs:
            continue
        pPr = p._p.pPr
        bullet = pPr is not None and (pPr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}buChar') is not None or
                                      pPr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}buAutoNum') is not None)
        indent = 0.24 * DPI if bullet else 0
        size = max(r[1] for r in runs)
        avail = w - 2 * ml - indent
        words = []
        for t, sz, b, col in runs:
            for wd in t.split(' '):
                words.append((wd, sz, b, col))
        cur, curw = [], 0
        rows = []
        for wd, sz, b, col in words:
            ww = font(sz, b).getlength(wd + ' ')
            if cur and curw + ww > avail:
                rows.append(cur)
                cur, curw = [], 0
            cur.append((wd, sz, b, col, ww))
            curw += ww
        if cur:
            rows.append(cur)
        after = (p.space_after.pt if p.space_after is not None else 0) * DPI / 72
        for ri, row in enumerate(rows):
            lines.append((row, indent, p.alignment, bullet and ri == 0, size, after if ri == len(rows) - 1 else 0))
            total += size * 1.2 * DPI / 72 + (after if ri == len(rows) - 1 else 0)
    ty = y + mt
    if anchor == 'm':
        ty = y + (h - total) / 2
    elif anchor == 'b':
        ty = y + h - total - mt
    for row, indent, al, bl, size, after in lines:
        lw = sum(r[4] for r in row)
        tx = x + ml + indent
        if al is not None and int(al) == 2:
            tx = x + (w - lw) / 2
        elif al is not None and int(al) == 3:
            tx = x + w - ml - lw
        if bl:
            d.text((x + ml, ty), '\u2022', font=font(size, False), fill=row[0][3])
        cx = tx
        for wd, sz, b, col, ww in row:
            d.text((cx, ty), wd, font=font(sz, b), fill=col)
            cx += ww
        ty += size * 1.2 * DPI / 72 + after
    return ty - (y + mt)


def render(slide, idx):
    W, H = int(13.333 * DPI), int(7.5 * DPI)
    bg = '#FFFFFF'
    try:
        if slide.background.fill.type == 1:
            bg = '#' + str(slide.background.fill.fore_color.rgb)
    except Exception:
        pass
    im = Image.new('RGB', (W, H), bg)
    d = ImageDraw.Draw(im)
    for sh in slide.shapes:
        x, y, w, h = px(sh.left), px(sh.top), px(sh.width), px(sh.height)
        if sh.shape_type == MSO_SHAPE_TYPE.TABLE:
            tbl = sh.table
            cy = y
            for ri, row in enumerate(tbl.rows):
                rh = px(row.height)
                cx = x
                for ci, col in enumerate(tbl.columns):
                    cw = px(col.width)
                    c = tbl.cell(ri, ci)
                    fill = color(c.fill.fore_color, '#FFFFFF') if c.fill.type == 1 else '#FFFFFF'
                    d.rectangle([cx, cy, cx + cw, cy + rh], fill=fill, outline='#FFFFFF')
                    used = draw_text(d, c.text_frame, cx, cy, cw, rh, 0.1 * DPI, 0.07 * DPI, 'm')
                    if used > rh:
                        d.rectangle([cx, cy, cx + cw, cy + rh], outline='#FF0000', width=2)
                    cx += cw
                cy += rh
            continue
        if sh.has_chart if hasattr(sh, 'has_chart') else False:
            d.rectangle([x, y, x + w, y + h], fill='#EEF3F5', outline='#9FB3BD')
            ch = sh.chart
            t = ch.chart_title.text_frame.text if ch.has_title else ''
            d.text((x + 10, y + 8), 'CHART: ' + t, font=font(12, True), fill='#2F5D8A')
            ncat = len(list(ch.plots[0].categories))
            nser = len(list(ch.plots[0].series))
            d.text((x + 10, y + 28), f'{ncat} categories x {nser} series', font=font(11, False), fill='#5F707B')
            continue
        if sh.shape_type == MSO_SHAPE_TYPE.LINE or sh.shape.__class__.__name__ == 'Connector' if hasattr(sh, 'shape') else sh.__class__.__name__ == 'Connector':
            pass
        if sh.__class__.__name__ == 'Connector':
            d.line([sh.begin_x * DPI / 914400, sh.begin_y * DPI / 914400, sh.end_x * DPI / 914400, sh.end_y * DPI / 914400],
                   fill='#5F707B', width=2)
            continue
        fill = None
        try:
            if sh.fill.type == 1:
                fill = '#' + str(sh.fill.fore_color.rgb)
        except Exception:
            pass
        outline = None
        try:
            if sh.line.fill.type == 1:
                outline = '#' + str(sh.line.color.rgb)
        except Exception:
            pass
        if fill or outline:
            d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=fill, outline=outline, width=2)
        if sh.has_text_frame and sh.text_frame.text.strip():
            tf = sh.text_frame
            from pptx.enum.text import MSO_ANCHOR
            an = {MSO_ANCHOR.MIDDLE: 'm', MSO_ANCHOR.BOTTOM: 'b'}.get(tf.vertical_anchor, None)
            used = draw_text(d, tf, x, y, w, h, px(tf.margin_left), px(tf.margin_top), an)
            if used + 2 * px(tf.margin_top) > h + 3:
                d.rectangle([x, y, x + w, y + h], outline='#FF0000', width=2)
    im.save(os.path.join(OUTD, f'slide_{idx:02d}.png'))


prs = Presentation(SRC)
want = [int(a) for a in sys.argv[1:]]
for i, s in enumerate(prs.slides, 1):
    if not want or i in want:
        render(s, i)
print('preview written to', os.path.abspath(OUTD))
