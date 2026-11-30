"""Small helper library on top of python-pptx for the MTP review deck.

Everything is drawn with native PowerPoint objects (text boxes, tables, charts),
so the user can edit it. Every text box, table and chart is registered so that
`run_checks()` can report text overflow, off-slide shapes and overlaps without
needing a renderer.
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_MARKER_STYLE
from pptx.oxml.ns import qn
from lxml import etree
from PIL import ImageFont

# ---------------------------------------------------------------- theme
FONT = 'Arial'
INK = '17252E'      # dark slate: text, dark backgrounds, table headers
BODY = '2E3E48'
MUTED = '5F707B'
TEAL = '0E7C86'
TEAL_L = 'E3F1F2'
TEAL_M = '7FC4C9'
BLUE = '2F5D8A'
AMBER = 'E8A33D'
AMBER_L = 'FFF4DC'
AMBER_D = '8A5A0A'
CORAL = 'C8553D'
CORAL_M = 'E8A090'
CORAL_L = 'FBE9E4'
GREY_L = 'F2F5F6'
LINE = 'D5DDE1'
SLATE = '5B6B77'
WHITE = 'FFFFFF'

SLIDE_W, SLIDE_H = 13.333, 7.5
LM, CW = 0.6, 12.13          # left margin, content width
BACKLINKS = []   # 'Agenda' buttons; linked to the agenda slide after the build
TAG_COLORS = {'A': SLATE, 'B': TEAL, 'C': BLUE, 'R': INK, 'X': '8A98A3'}


def rgb(h):
    return RGBColor.from_string(h)


# ---------------------------------------------------------------- text measurement
_FONTS = {}


def _font(bold):
    key = bool(bold)
    if key not in _FONTS:
        p = '/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf'
        _FONTS[key] = ImageFont.truetype(p, 100)
    return _FONTS[key]


def fw(text, size, bold=False):
    """Width of text in points."""
    return _font(bold).getlength(text) * size / 100.0


def count_lines(runs, size, width_pt):
    words = []
    for text, bold in runs:
        for w in text.split(' '):
            words.append((w, bold))
    space = fw(' ', size)
    lines, cur = 1, 0.0
    for w, b in words:
        ww = fw(w, size, b)
        if cur == 0:
            cur = ww
        elif cur + space + ww <= width_pt:
            cur += space + ww
        else:
            lines += 1
            cur = ww
    return lines


# ---------------------------------------------------------------- registry + checks
REG = []     # dicts: slide, kind, x, y, w, h, need, name
WARN = []
CUR = {'slide': 0}


def _reg(kind, x, y, w, h, need=None, name=''):
    REG.append(dict(slide=CUR['slide'], kind=kind, x=x, y=y, w=w, h=h, need=need, name=name))


def run_checks():
    msgs = []
    for r in REG:
        s = r['slide']
        if r['x'] < -0.01 or r['y'] < -0.01 or r['x'] + r['w'] > SLIDE_W + 0.01 or r['y'] + r['h'] > SLIDE_H + 0.01:
            msgs.append(f"slide {s}: {r['kind']} '{r['name']}' extends off the slide ({r['x']:.2f},{r['y']:.2f},{r['w']:.2f},{r['h']:.2f})")
        if r['need'] is not None and r['need'] > r['h'] + 0.02:
            msgs.append(f"slide {s}: {r['kind']} '{r['name']}' text needs {r['need']:.2f} in but box is {r['h']:.2f} in")
    by = {}
    for r in REG:
        by.setdefault(r['slide'], []).append(r)
    for s, items in by.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                ox = min(a['x'] + a['w'], b['x'] + b['w']) - max(a['x'], b['x'])
                oy = min(a['y'] + a['h'], b['y'] + b['h']) - max(a['y'], b['y'])
                if ox > 0.03 and oy > 0.03:
                    msgs.append(f"slide {s}: overlap between '{a['name']}' and '{b['name']}' ({ox:.2f} x {oy:.2f} in)")
    return msgs + WARN


# ---------------------------------------------------------------- low-level shape helpers
def _no_effects(shape):
    spPr = shape._element.spPr
    for e in spPr.findall(qn('a:effectLst')):
        spPr.remove(e)
    spPr.append(etree.SubElement(spPr, qn('a:effectLst')))


def card(slide, x, y, w, h, fill=GREY_L, line=None, line_w=1.0, radius=0.04, dash=False):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(line_w)
        if dash:
            shp.line.dash_style = MSO_LINE.DASH
    else:
        shp.line.fill.background()
    _no_effects(shp)
    shp.text_frame.text = ''
    return shp


def arrow(slide, x1, y1, x2, y2, color=MUTED, w=2.0, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(w)
    if dash:
        c.line.dash_style = MSO_LINE.DASH
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn('a:tailEnd'))
    tail.set('type', 'triangle')
    tail.set('w', 'med')
    tail.set('len', 'med')
    return c


def _style_run(run, size, bold, color, italic=False):
    f = run.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bool(bold)
    f.italic = bool(italic)
    f.color.rgb = rgb(color)


def _bullet(p, kind):
    pPr = p._p.get_or_add_pPr()
    ind = int(Inches(0.24))
    pPr.set('marL', str(ind))
    pPr.set('indent', str(-ind))
    if kind == 'num':
        bu = etree.SubElement(pPr, qn('a:buAutoNum'))
        bu.set('type', 'arabicPeriod')
    else:
        bf = etree.SubElement(pPr, qn('a:buFont'))
        bf.set('typeface', 'Arial')
        bu = etree.SubElement(pPr, qn('a:buChar'))
        bu.set('char', '\u2022')


def tb(slide, x, y, w, h, paras, size=14, color=BODY, bold=False, align='l', anchor='t',
       fill=None, line=None, line_w=1.0, inset=(0.08, 0.05), name='text', radius=None, check=True):
    """Add a text box. paras: list of str | dict(t|runs, size, bold, color, bullet, after, align, italic)."""
    if radius is not None:
        shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shp.adjustments[0] = radius
        if fill:
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(fill)
        else:
            shp.fill.background()
        if line:
            shp.line.color.rgb = rgb(line)
            shp.line.width = Pt(line_w)
        else:
            shp.line.fill.background()
        _no_effects(shp)
    else:
        shp = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if fill:
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(fill)
        if line:
            shp.line.color.rgb = rgb(line)
            shp.line.width = Pt(line_w)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = Inches(inset[0])
    tf.margin_top = tf.margin_bottom = Inches(inset[1])
    tf.vertical_anchor = {'t': MSO_ANCHOR.TOP, 'm': MSO_ANCHOR.MIDDLE, 'b': MSO_ANCHOR.BOTTOM}[anchor]

    need_pt = 0.0
    first = True
    for item in paras:
        if isinstance(item, str):
            item = {'t': item}
        d = dict(size=size, bold=bold, color=color, bullet=None, after=None, align=align, italic=False)
        d.update(item)
        runs = d.get('runs') or [(d['t'], d['bold'], d['color'])]
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = {'l': PP_ALIGN.LEFT, 'c': PP_ALIGN.CENTER, 'r': PP_ALIGN.RIGHT}[d['align']]
        after = d['after'] if d['after'] is not None else (6 if d['bullet'] else 4)
        p.space_after = Pt(after)
        p.space_before = Pt(0)
        mruns = []
        for r in runs:
            text, rb, rc = (r + (None, None))[:3] if isinstance(r, tuple) else (r, None, None)
            rb = d['bold'] if rb is None else rb
            rc = d['color'] if rc is None else rc
            run = p.add_run()
            run.text = text
            _style_run(run, d['size'], rb, rc, d['italic'])
            mruns.append((text, rb))
        if d['bullet']:
            _bullet(p, d['bullet'])
        avail = (w - 2 * inset[0]) * 72 - (0.24 * 72 if d['bullet'] else 0)
        n = count_lines(mruns, d['size'], avail)
        need_pt += n * d['size'] * 1.2 + after
    need_pt -= after            # space after the last paragraph is not drawn
    need_in = need_pt / 72 + 2 * inset[1]
    if check:
        _reg('text', x, y, w, h, need_in, name)
    else:
        _reg('text', x, y, w, h, None, name)
    return shp


# ---------------------------------------------------------------- composite helpers
def new_slide(prs, title, tag=None, part='B', notes='', dark=False, footer=True, title_size=30, title_box=None,
              backlink=True):
    layout = prs.slide_layouts[5]    # Title Only
    s = prs.slides.add_slide(layout)
    CUR['slide'] = len(prs.slides)
    if dark:
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(INK)
    tx, ty, tw, th = title_box or (LM, 0.72, CW, 0.8)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(tx), Inches(ty), Inches(tw), Inches(th)
    tf = t.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.text = ''
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    _style_run(r, title_size, True, WHITE if dark else INK)
    n = count_lines([(title, True)], title_size, (tw - 0.16) * 72)
    _reg('title', tx, ty, tw, th, n * title_size * 1.2 / 72 + 0.1, 'title')
    if n > 1 and title_box is None:
        WARN.append(f"slide {CUR['slide']}: title wraps to {n} lines")
    if tag:
        label = tag.upper()
        wtag = fw(label, 11, True) / 72 + 0.34
        tb(s, LM, 0.33, wtag, 0.3, [{'t': label, 'size': 11, 'bold': True, 'color': WHITE, 'align': 'c'}],
           anchor='m', fill=TAG_COLORS[part], radius=0.5, inset=(0.05, 0.0), name='tag', check=False)
    if backlink and not dark:
        pill = tb(s, SLIDE_W - LM - 1.5, 0.33, 1.5, 0.3,
                  [{'t': 'Agenda', 'size': 11, 'bold': True, 'color': TEAL, 'align': 'c'}], anchor='m',
                  fill=TEAL_L, line=TEAL, line_w=1.0, radius=0.5, inset=(0.05, 0.0), name='backlink', check=False)
        BACKLINKS.append(pill)
    if footer and not dark:
        tb(s, LM, 7.02, 8, 0.3, [{'t': 'MTP review: graph augmentation and CLIP distillation', 'size': 10, 'color': MUTED}],
           name='footer', check=False)
        tb(s, SLIDE_W - LM - 1.0, 7.02, 1.0, 0.3, [{'t': str(CUR['slide']), 'size': 10, 'color': MUTED, 'align': 'r'}],
           name='pageno', check=False)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def callout(slide, text, y=6.0, h=0.85, label='QUESTION FOR YOU'):
    return tb(slide, LM, y, CW, h,
              [{'t': label, 'size': 11, 'bold': True, 'color': AMBER_D, 'after': 2},
               {'t': text, 'size': 14, 'color': INK, 'after': 0}],
              fill=AMBER_L, line=AMBER, line_w=1.25, radius=0.08, inset=(0.18, 0.08), name='callout')


def takeaway(slide, text, y=6.0, h=0.85, label='TAKEAWAY'):
    return tb(slide, LM, y, CW, h,
              [{'t': label, 'size': 11, 'bold': True, 'color': TEAL, 'after': 2},
               {'t': text, 'size': 14, 'color': INK, 'after': 0}],
              fill=TEAL_L, line=TEAL, line_w=1.25, radius=0.08, inset=(0.18, 0.08), name='takeaway')


def table(slide, x, y, col_w, rows, size=13, pad_v=0.07, min_h=0.4, bold_cols=(0,), aligns=None,
          fills=None, header=True, name='table', header_fill=INK):
    nrows, ncols = len(rows), len(col_w)
    heights = []
    for ri, row in enumerate(rows):
        need = 0
        for ci, cell in enumerate(row):
            b = (ri == 0 and header) or ci in bold_cols
            n = count_lines([(str(cell), b)], size, col_w[ci] * 72 - 0.2 * 72)
            need = max(need, n * size * 1.2 / 72 + 2 * pad_v)
        heights.append(max(min_h, need))
    total_h = sum(heights)
    gf = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(sum(col_w)), Inches(total_h))
    tbl = gf.table
    tbl.horz_banding = False
    tbl.first_row = False
    for ci, w in enumerate(col_w):
        tbl.columns[ci].width = Inches(w)
    for ri in range(nrows):
        tbl.rows[ri].height = Inches(heights[ri])
        for ci in range(ncols):
            c = tbl.cell(ri, ci)
            c.margin_left = c.margin_right = Inches(0.1)
            c.margin_top = c.margin_bottom = Inches(pad_v)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            is_h = header and ri == 0
            if is_h:
                fill = header_fill
            elif fills and ri in fills:
                fill = fills[ri]
            else:
                fill = GREY_L if ri % 2 == 0 else WHITE
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(fill)
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = ''
            p = tf.paragraphs[0]
            al = (aligns[ci] if aligns else 'l')
            p.alignment = {'l': PP_ALIGN.LEFT, 'c': PP_ALIGN.CENTER, 'r': PP_ALIGN.RIGHT}[al]
            r = p.add_run()
            r.text = str(rows[ri][ci])
            _style_run(r, size, is_h or ci in bold_cols, WHITE if is_h else INK)
    _reg('table', x, y, sum(col_w), total_h, None, name)
    return total_h


def _chart_base(chart, size=12):
    chart.font.size = Pt(size)
    chart.font.name = FONT
    chart.font.color.rgb = rgb(BODY)


def _axis_style(chart, vmin, vmax, unit, ytitle, size=12, fmt='0'):
    va = chart.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = vmin, vmax, unit
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(LINE)
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    if ytitle:
        va.has_title = True
        va.axis_title.text_frame.text = ytitle
        for r in va.axis_title.text_frame.paragraphs[0].runs:
            r.font.size = Pt(size)
            r.font.bold = False
            r.font.name = FONT
            r.font.color.rgb = rgb(MUTED)
    ca = chart.category_axis
    ca.has_major_gridlines = False
    ca.format.line.color.rgb = rgb(LINE)
    ca.tick_labels.font.size = Pt(size)


def _chart_title(chart, title, size=14):
    if title:
        chart.has_title = True
        chart.chart_title.text_frame.text = title
        for r in chart.chart_title.text_frame.paragraphs[0].runs:
            r.font.size = Pt(size)
            r.font.bold = True
            r.font.name = FONT
            r.font.color.rgb = rgb(INK)
    else:
        chart.has_title = False


def bar_chart(slide, x, y, w, h, cats, series, colors, vmin=0, vmax=100, unit=20, ytitle=None,
              title=None, fmt='0', label_fmt='0', legend=True, size=12, gap=70, label_size=11, name='chart',
              point_colors=None):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, vals in series:
        cd.add_series(nm, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    _chart_base(ch, size)
    _chart_title(ch, title)
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.overlap = -5
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.font.size = Pt(label_size)
    dl.number_format = label_fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for ser, col in zip(plot.series, colors):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
        ser.invert_if_negative = False
    if point_colors:
        ser0 = plot.series[0]
        for i, c in enumerate(point_colors):
            pt = ser0.points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(c)
    _axis_style(ch, vmin, vmax, unit, ytitle, size, fmt)
    _reg('chart', x, y, w, h, None, name)
    return ch


def line_chart(slide, x, y, w, h, cats, series, colors, label_pos, vmin=0, vmax=100, unit=20, ytitle=None,
               title=None, fmt='0', label_fmt='0', size=12, label_size=11, name='chart', xtitle=None):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, vals in series:
        cd.add_series(nm, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    _chart_base(ch, size)
    _chart_title(ch, title)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(size)
    plot = ch.plots[0]
    for ser, col, lp in zip(plot.series, colors, label_pos):
        ser.smooth = False
        ser.format.line.color.rgb = rgb(col)
        ser.format.line.width = Pt(2.75)
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 8
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(col)
        ser.marker.format.line.color.rgb = rgb(col)
        dls = ser.data_labels
        dls.show_value = True
        dls.font.size = Pt(label_size)
        dls.font.color.rgb = rgb(col if col not in (TEAL_M, CORAL_M) else BODY)
        dls.number_format = label_fmt
        dls.number_format_is_linked = False
        dls.position = XL_LABEL_POSITION.ABOVE if lp == 'a' else XL_LABEL_POSITION.BELOW
    _axis_style(ch, vmin, vmax, unit, ytitle, size, fmt)
    if xtitle:
        ca = ch.category_axis
        ca.has_title = True
        ca.axis_title.text_frame.text = xtitle
        for r in ca.axis_title.text_frame.paragraphs[0].runs:
            r.font.size = Pt(size)
            r.font.bold = False
            r.font.name = FONT
            r.font.color.rgb = rgb(MUTED)
    _reg('chart', x, y, w, h, None, name)
    return ch


def new_presentation():
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    return prs
