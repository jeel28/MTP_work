"""Generate the explanatory figures used in the study-guide PDF (all from real result files / real samples).

Run:  MPLCONFIGDIR=study_guide/_mpl python3 study_guide/make_figs.py
Output: study_guide/figs/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Rectangle

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'phase_1_5k_poc' / 'results'
DIST = RES / 'distill'
OUT = Path(__file__).resolve().parent / 'figs'
OUT.mkdir(exist_ok=True)

INK, TEAL, TEAL_L, BLUE, BLUE_L = '#17252E', '#0E7C86', '#E3F1F2', '#2F5D8A', '#E4EDF6'
AMBER, AMBER_L, CORAL, CORAL_L, GREY, GREY_L, MUTED = '#E8A33D', '#FFF4DC', '#C8553D', '#FBE9E4', '#9AA7B0', '#F2F5F6', '#5F707B'
GREEN, GREEN_L = '#3E8E5A', '#E5F3EA'


def canvas(w, h, units_h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, units_h)
    ax.set_aspect('auto')
    ax.axis('off')
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def box(ax, x, y, w, h, txt, fc=TEAL_L, ec=TEAL, fs=9, bold=False, tc=INK, lw=1.3, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=1.2', fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=tc,
            fontweight='bold' if bold else 'normal', linespacing=1.25)


def arr(ax, x1, y1, x2, y2, color=MUTED, lw=1.6, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=13, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def label(ax, x, y, txt, fs=8.5, color=MUTED, ha='center', bold=False, va='center', style='normal'):
    ax.text(x, y, txt, ha=ha, va=va, fontsize=fs, color=color, fontweight='bold' if bold else 'normal',
            fontstyle=style, linespacing=1.25)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor='white')
    plt.close(fig)
    print('saved', name)


# ---------------------------------------------------------------------------------------------- 1. roadmap
def fig_roadmap():
    fig, ax = canvas(7.2, 4.1, 57)
    label(ax, 50, 54, 'The whole project on one page', fs=12, color=INK, bold=True)
    box(ax, 33, 43, 34, 8, 'Question\nCan image-text retrieval be made better\nand cheaper?', fc=GREY_L, ec=GREY, fs=9, bold=True)
    box(ax, 3, 27, 41, 11, 'PART A: graph augmentation\nAdd knowledge graphs to CLIP features.\n3 benchmarks, 6-7 conditions, 10 seeds',
        fc=BLUE_L, ec=BLUE, fs=8.8)
    box(ax, 56, 27, 41, 11, 'PART B: distillation\nShrink CLIP\'s image tower into\nMobileNetV3-S / EfficientNet-B0',
        fc=TEAL_L, ec=TEAL, fs=8.8)
    arr(ax, 42, 43, 24, 38.5)
    arr(ax, 58, 43, 76, 38.5)
    box(ax, 3, 13, 41, 9, 'Result: no reliable gain from graphs\n(retrieved graph = random graph)\n-> 82K run not done', fc=CORAL_L, ec=CORAL, fs=8.6)
    arr(ax, 23.5, 27, 23.5, 22.2, color=CORAL)
    box(ax, 56, 13, 41, 9, 'Result: EfficientNet-B0 keeps 75-88% of CLIP,\nMobileNetV3-S keeps 59-66% (COCO)\nwith 15x / 43x fewer image-tower params',
        fc=GREEN_L, ec=GREEN, fs=8.6)
    arr(ax, 76.5, 27, 76.5, 22.2, color=GREEN)
    arr(ax, 44.5, 17.5, 55.5, 17.5, color=MUTED, ls='--')
    label(ax, 50, 20.3, 'pivot', fs=8, style='italic')
    box(ax, 56, 1, 41, 9, 'Stress tests and extensions:\n5-caption, TinyCLIP, Flickr30k, data scaling,\nCC3M variety, cascade, small text tower',
        fc=AMBER_L, ec=AMBER, fs=8.4)
    arr(ax, 76.5, 13, 76.5, 10.2)
    box(ax, 3, 1, 41, 9, 'Honest status: graphs = negative,\ndistillation = positive in-domain,\ntransfer to Flickr30k = weak', fc=GREY_L, ec=GREY, fs=8.6, bold=True)
    save(fig, 'f01_roadmap.png')


# ---------------------------------------------------------------------------------------------- 2. retrieval basics
def fig_retrieval():
    fig, ax = canvas(7.2, 3.9, 54)
    label(ax, 50, 51.5, 'Image-text retrieval with a "two-tower" model like CLIP', fs=12, color=INK, bold=True)
    box(ax, 2, 33, 17, 10, 'Image\n(a photo)', fc=BLUE_L, ec=BLUE)
    box(ax, 24, 33, 22, 10, 'IMAGE TOWER\nViT-B/32\n87.8M params', fc=BLUE_L, ec=BLUE, bold=True, fs=8.2)
    box(ax, 51, 33, 19, 10, 'vector z_i\n(512 numbers)', fc=GREY_L, ec=GREY, fs=8.4)
    arr(ax, 19, 38, 24, 38)
    arr(ax, 46, 38, 51, 38)
    box(ax, 2, 14, 17, 10, 'Caption\n"a dog on grass"', fc=AMBER_L, ec=AMBER, fs=7.8)
    box(ax, 24, 14, 22, 10, 'TEXT TOWER\ntransformer\n63.4M params', fc=AMBER_L, ec=AMBER, bold=True, fs=8.2)
    box(ax, 51, 14, 19, 10, 'vector z_t\n(512 numbers)', fc=GREY_L, ec=GREY, fs=8.4)
    arr(ax, 19, 19, 24, 19)
    arr(ax, 46, 19, 51, 19)
    arr(ax, 60.5, 33, 60.5, 24.4, color=TEAL)
    arr(ax, 60.5, 24, 60.5, 32.6, color=TEAL)
    label(ax, 61.5, 28.5, 'similarity\n= z_i . z_t', fs=7.8, color=TEAL, bold=True, ha='left')
    ax.text(84.5, 47.5, 'Score matrix', fontsize=8.4, color=INK, va='center', ha='center', fontweight='bold')
    ax.text(84.5, 44.3, 'rows = images\ncolumns = captions', fontsize=7.2, color=MUTED, va='center', ha='center', linespacing=1.2)
    for r in range(3):
        for c in range(3):
            diag = r == c
            ax.add_patch(Rectangle((75 + c * 6.5, 22 + (2 - r) * 5.5), 6.5, 5.5, fc=TEAL if diag else GREY_L, ec='white', lw=1.5))
            label(ax, 78.25 + c * 6.5, 24.75 + (2 - r) * 5.5, 'high' if diag else 'low', fs=7, color='white' if diag else MUTED)
    label(ax, 84.5, 18.3, 'correct pairs sit\non the diagonal', fs=7.2, color=TEAL)
    label(ax, 2, 9.5, 'i2t (image -> text): given a photo, rank all captions; hit if a correct caption is in the top K.', fs=7.6, color=INK, ha='left')
    label(ax, 2, 5.5, 't2i (text -> image): given a caption, rank all photos; hit if the right photo is in the top K.', fs=7.6, color=INK, ha='left')
    label(ax, 2, 1.5, 'R@1 = % of queries whose correct answer is ranked first; R@5 / R@10 = within the top 5 / 10.', fs=7.6, color=INK, ha='left')
    save(fig, 'f02_retrieval.png')


# ---------------------------------------------------------------------------------------------- 3. graph examples
def node(ax, x, y, txt, fc=BLUE_L, ec=BLUE, w=None, fs=7.6):
    w = w or (len(txt) * 0.95 + 3)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - 2.1), w, 4.2, boxstyle='round,pad=0,rounding_size=1.8', fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, txt, ha='center', va='center', fontsize=fs, color=INK)


def edge(ax, p, q, txt, rad=0.0, fs=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=10, color=MUTED, lw=1.2,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=13, shrinkB=13))
    label(ax, (p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 2.2, txt, fs=fs, color=CORAL, bold=True)


def fig_graph_examples():
    fig, ax = canvas(7.2, 5.4, 78)
    label(ax, 50, 75.5, 'The two kinds of graph used in Part A (real examples from the data)', fs=11.5, color=INK, bold=True)
    # panel boundaries
    ax.add_patch(FancyBboxPatch((1, 38), 48, 34, boxstyle='round,pad=0,rounding_size=1.5', fc='white', ec=BLUE, lw=1.2))
    ax.add_patch(FancyBboxPatch((51, 38), 48, 34, boxstyle='round,pad=0,rounding_size=1.5', fc='white', ec=TEAL, lw=1.2))
    label(ax, 25, 69.5, 'Caption graph (built from a caption by spaCy)', fs=9, color=BLUE, bold=True)
    label(ax, 75, 69.5, 'Visual Genome scene graph (human-annotated)', fs=9, color=TEAL, bold=True)
    label(ax, 25, 65.3, 'Caption: "...bathroom with a border of butterflies on the walls above it"', fs=6.6, style='italic')
    # caption graph
    pos = {'bathroom': (14, 55), 'border': (33, 55), 'butterflies': (40, 44), 'walls': (23, 44), 'it': (6, 44)}
    for k, (x, y) in pos.items():
        node(ax, x, y, k)
    edge(ax, pos['bathroom'], pos['border'], 'with')
    edge(ax, pos['bathroom'], pos['it'], 'with')
    edge(ax, pos['border'], pos['butterflies'], 'of')
    edge(ax, pos['border'], pos['walls'], 'on')
    edge(ax, pos['walls'], pos['it'], 'above')
    # VG graph
    label(ax, 75, 65.3, 'Real image of a zebra; triples = (subject, predicate, object)', fs=6.6, style='italic')
    c = (75, 53)
    node(ax, *c, 'zebra', fc=TEAL_L, ec=TEAL, fs=8.4)
    others = [('grass', (92, 59), 'eating'), ('shadow', (92, 46), 'has'), ('leg', (58, 59), 'of'), ('mane', (58, 46), 'of'), ('hoof', (75, 41), 'of')]
    for name, p, rel in others:
        node(ax, *p, name, fc=TEAL_L, ec=TEAL)
        if rel == 'eating' or rel == 'has':
            edge(ax, c, p, rel)
        else:
            edge(ax, p, c, rel)
    # facts panel
    box(ax, 1, 2, 98, 32, '', fc=GREY_L, ec=GREY, lw=1.0)
    label(ax, 3, 31, 'What is different', fs=9.2, color=INK, bold=True, ha='left')
    lines = [
        ('Caption graph (script 10, knowledge_base.pkl)', BLUE),
        ('  - 5,000 graphs from the first 5,000 unique COCO train2014 captions; nodes = noun phrases.', INK),
        ('  - Average 2.95 nodes and 0.38 edges per graph; only 27.5% of graphs have any edge at all.', INK),
        ('  - So most "graphs" are really just a bag of 2-4 noun phrases (weak structure).', INK),
        ('Visual Genome graph (script 12, 42,732 graphs in the KB)', TEAL),
        ('  - Objects with labelled relations such as (shadow, of, zebra). Up to 20 nodes and 20 triples per graph.', INK),
        ('  - Much richer, but each graph describes ANOTHER image: the model must retrieve graphs, not receive its own.', INK),
        ('  - "Oracle" = the evaluation image\'s own graph (cheating upper bound, never a valid method).', INK),
    ]
    y = 27
    for t, col in lines:
        label(ax, 3, y, t, fs=7.8, color=col, ha='left', bold=not t.startswith('  '))
        y -= 3.3
    save(fig, 'f03_graph_examples.png')


# ---------------------------------------------------------------------------------------------- 4. graph model
def fig_graph_model():
    fig, ax = canvas(7.2, 4.3, 60)
    label(ax, 50, 57.5, 'How the graph-augmented model works (scripts 11 / 13 / 16)', fs=11.5, color=INK, bold=True)
    box(ax, 1, 40, 13, 9, 'Image', fc=BLUE_L, ec=BLUE)
    box(ax, 18, 40, 17, 9, 'Frozen CLIP\nimage encoder', fc=BLUE_L, ec=BLUE, fs=8.4)
    box(ax, 39, 40, 12, 9, 'x\n(512-d)', fc=GREY_L, ec=GREY)
    arr(ax, 14, 44.5, 18, 44.5)
    arr(ax, 35, 44.5, 39, 44.5)
    box(ax, 56, 40, 20, 9, 'Knowledge base\n5,000 or 42,732\ngraphs', fc=AMBER_L, ec=AMBER, fs=7.8)
    arr(ax, 51, 44.5, 56, 44.5, color=AMBER)
    label(ax, 53.5, 51.5, 'cosine\nsearch', fs=7.2, color=AMBER)
    box(ax, 80, 40, 19, 9, 'Top-5 graphs\nweights =\nsoftmax(sim/0.05)', fc=AMBER_L, ec=AMBER, fs=7.4)
    arr(ax, 76, 44.5, 80, 44.5, color=AMBER)
    box(ax, 62, 22, 37, 11, 'Graph encoder (trained)\nnode MLP + 1 message-passing round\n(VG: encodes subject-predicate-object triples)\n-> graph vector g (256-d)', fc=AMBER_L, ec=AMBER, fs=7.6)
    arr(ax, 89.5, 40, 89.5, 33.2, color=AMBER)
    box(ax, 28, 22, 28, 11, 'Fusion MLP (trained)\ninput [x ; g] -> 512-d\nlast layer starts at zero', fc=TEAL_L, ec=TEAL, fs=8)
    arr(ax, 62, 27.5, 56.2, 27.5, color=AMBER)
    arr(ax, 45, 40, 42, 33.2, color=TEAL)
    box(ax, 1, 22, 21, 11, 'Output image vector\n= normalise(\nimg_proj(x) + fusion(x, g))', fc=GREEN_L, ec=GREEN, fs=7.8)
    arr(ax, 28, 27.5, 22.2, 27.5, color=TEAL)
    box(ax, 1, 4, 21, 9, 'Caption -> frozen CLIP text\n-> txt_proj -> vector', fc=AMBER_L, ec=AMBER, fs=7.6)
    box(ax, 28, 4, 28, 9, 'Contrastive loss (InfoNCE)\ntrains ONLY heads, fusion\nand graph encoder', fc=GREY_L, ec=GREY, fs=7.6)
    arr(ax, 11.5, 22, 11.5, 13.2, color=GREEN)
    arr(ax, 22.2, 8.5, 28, 8.5)
    box(ax, 62, 4, 37, 12, 'CLIP itself never changes.\nThe test: does feeding retrieved graph\ninformation into the image vector improve\nR@1 beyond all the control conditions?', fc=CORAL_L, ec=CORAL, fs=7.8)
    save(fig, 'f04_graph_model.png')


# ---------------------------------------------------------------------------------------------- 5. conditions
def fig_conditions():
    rows = [
        ('zero_shot', 'Raw CLIP, nothing trained', 'Reference point', GREY_L),
        ('baseline_head', 'Only 2 trained linear heads\n(no fusion MLP, no graphs)', 'What does light fine-tuning alone do?', GREY_L),
        ('baseline_mlp', 'Fusion MLP, graph input = zeros', 'Capacity control: is the extra MLP the cause\nof any change?', BLUE_L),
        ('graph_random', 'Fusion MLP + RANDOM KB graphs', 'Is any extra input enough (noise / regulariser)?', BLUE_L),
        ('graph_flat', 'Fusion MLP + mean text embedding of the\nretrieved graphs (no structure)', 'Does graph STRUCTURE matter, or just\nretrieved text?', BLUE_L),
        ('graph_retrieved', 'Fusion MLP + retrieved graphs through\nthe graph encoder', 'THE REAL METHOD. Must beat the controls above.', TEAL_L),
        ('graph_oracle', 'Fusion MLP + the image\'s OWN scene graph\n(Visual Genome tests only)', 'Upper bound: could graphs help even if\nretrieval were perfect? Not a valid method.', AMBER_L),
        ('graph_retrieved_clip', 'Same as retrieved, retrieval uses CLIP\nimage embedding (weak-backbone test)', 'Does a better retrieval key change anything?', BLUE_L),
    ]
    fig, ax = canvas(7.2, 5.3, 80)
    label(ax, 50, 77, 'The graph conditions: what each one feeds the model and why it exists', fs=11, color=INK, bold=True)
    hx = [1, 22, 58]
    hw = [20, 35, 41]
    for x, w, t in zip(hx, hw, ['Condition', 'What the model receives', 'Question it answers']):
        box(ax, x, 69, w, 5, t, fc=INK, ec=INK, tc='white', fs=8.6, bold=True)
    y = 65
    for name, recv, q, fc in rows:
        h = 7.4
        box(ax, hx[0], y - h + 3, hw[0], h - 1, name, fc=fc, ec=GREY, fs=8, bold=True)
        box(ax, hx[1], y - h + 3, hw[1], h - 1, recv, fc=fc, ec=GREY, fs=7.4)
        box(ax, hx[2], y - h + 3, hw[2], h - 1, q, fc=fc, ec=GREY, fs=7.4)
        y -= h + 0.2
    save(fig, 'f05_conditions.png')


# ---------------------------------------------------------------------------------------------- 6. graph results chart
def fig_graph_results():
    def load(f):
        return json.load(open(RES / f))
    g5 = load('graph_test_5k.json')['summary']
    gv = load('graph_test_vg_5k.json')['summary']
    wk = load('graph_test_weak_backbones_5k.json')['results']
    panels = [
        ('A. CLIP + caption graphs (5K COCO)', g5, ['zero_shot', 'baseline_head', 'baseline_mlp', 'graph_random', 'graph_flat', 'graph_retrieved'], (44, 56)),
        ('B. CLIP + Visual Genome graphs', gv, ['zero_shot', 'baseline_head', 'baseline_mlp', 'graph_random', 'graph_flat', 'graph_retrieved', 'graph_oracle'], (44, 56)),
        ('C. MobileNetV3-S + VG graphs', wk['mobilenet_v3_small']['summary'], ['baseline_head', 'baseline_mlp', 'graph_random', 'graph_flat', 'graph_retrieved', 'graph_oracle'], (14, 21)),
        ('D. EfficientNet-B0 + VG graphs', wk['efficientnet_b0']['summary'], ['baseline_head', 'baseline_mlp', 'graph_random', 'graph_flat', 'graph_retrieved', 'graph_oracle'], (17, 24)),
    ]
    short = {'zero_shot': 'zero-\nshot', 'baseline_head': 'head', 'baseline_mlp': 'MLP', 'graph_random': 'random', 'graph_flat': 'flat',
             'graph_retrieved': 'retrieved', 'graph_oracle': 'oracle'}
    col = {'zero_shot': GREY, 'baseline_head': '#7FA3C7', 'baseline_mlp': '#7FA3C7', 'graph_random': '#E8A090', 'graph_flat': '#E8A090',
           'graph_retrieved': TEAL, 'graph_oracle': AMBER}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for ax, (title, s, keys, yl) in zip(axs.ravel(), panels):
        m = [s[k]['i2t_r1']['mean'] for k in keys]
        sd = [s[k]['i2t_r1']['std'] for k in keys]
        bars = ax.bar(range(len(keys)), m, yerr=sd, capsize=3, color=[col[k] for k in keys], width=0.7, edgecolor='white')
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([short[k] for k in keys], fontsize=7.5)
        ax.set_ylim(*yl)
        ax.set_title(title, fontsize=8.8, color=INK, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='y', labelsize=8)
        for b, v in zip(bars, m):
            ax.text(b.get_x() + b.get_width() / 2, yl[0] + (yl[1] - yl[0]) * 0.03, f'{v:.1f}', ha='center', fontsize=7.3, color='white', fontweight='bold')
    axs[0, 0].set_ylabel('image-to-text R@1 (%)', fontsize=8.5)
    axs[1, 0].set_ylabel('image-to-text R@1 (%)', fontsize=8.5)
    fig.suptitle('Part A: image-to-text R@1, mean over 10 seeds (error bar = std across seeds)', fontsize=9.5, color=INK, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, 'f06_graph_results.png')


# ---------------------------------------------------------------------------------------------- 7. distillation overview
def fig_distill():
    fig, ax = canvas(7.2, 4.6, 64)
    label(ax, 50, 61.5, 'Distillation as done here: cache the teacher once, train on the cache', fs=10, color=INK, bold=True)
    ax.add_patch(FancyBboxPatch((1, 36), 98, 22, boxstyle='round,pad=0,rounding_size=1.5', fc='white', ec=BLUE, lw=1.2, ls='--'))
    label(ax, 3, 55.5, 'STEP 1 (once, script 18): run frozen CLIP on 20K COCO train2014 images + their captions, save the outputs', fs=8, color=BLUE, bold=True, ha='left')
    box(ax, 3, 39, 15, 11, 'COCO photo', fc=BLUE_L, ec=BLUE)
    box(ax, 23, 39, 22, 11, 'CLIP image tower\n(teacher, frozen)', fc=BLUE_L, ec=BLUE)
    box(ax, 50, 39, 22, 11, 'teacher image\nembedding t_img (512)', fc=GREY_L, ec=GREY, fs=8)
    box(ax, 76, 46, 22, 7, '5 captions per photo ->\nCLIP text tower (frozen)', fc=AMBER_L, ec=AMBER, fs=7.4)
    box(ax, 76, 37.5, 22, 7, 'caption embeddings\nt_txt (5 x 512)', fc=GREY_L, ec=GREY, fs=7.6)
    arr(ax, 18, 44.5, 23, 44.5)
    arr(ax, 45, 44.5, 50, 44.5)
    arr(ax, 87, 46, 87, 44.6, color=AMBER)
    ax.add_patch(FancyBboxPatch((1, 4), 98, 29, boxstyle='round,pad=0,rounding_size=1.5', fc='white', ec=TEAL, lw=1.2, ls='--'))
    label(ax, 3, 30.5, 'STEP 2 (script 19): train the small student; CLIP is NOT run during training', fs=8, color=TEAL, bold=True, ha='left')
    box(ax, 3, 11, 13, 13, 'photo\n(224x224,\nflip aug.)', fc=BLUE_L, ec=BLUE, fs=7.6)
    box(ax, 21, 11, 28, 13, 'STUDENT\nMobileNetV3-S or EfficientNet-B0\n(ImageNet-pretrained) + MLP head\n576/1280 -> 1024 -> 512', fc=TEAL_L, ec=TEAL, fs=7.4, bold=False)
    box(ax, 54, 11, 14, 13, 'student\nvector s\n(512)', fc=GREY_L, ec=GREY, fs=8)
    arr(ax, 16, 17.5, 21, 17.5)
    arr(ax, 49, 17.5, 54, 17.5)
    box(ax, 73, 22, 25, 6.5, 'cos: match t_img', fc=GREEN_L, ec=GREEN, fs=7.8)
    box(ax, 73, 14.7, 25, 6.5, 'con: InfoNCE vs t_txt', fc=GREEN_L, ec=GREEN, fs=7.8)
    box(ax, 73, 7.4, 25, 6.5, 'sim: match similarity dist.', fc=GREEN_L, ec=GREEN, fs=7.8)
    for yy in (25.2, 18, 10.6):
        arr(ax, 68, 17.5, 73, yy, color=GREEN, lw=1.2)
    label(ax, 3, 6.3, 'Test time: student vector vs frozen CLIP caption vectors (the text tower is NOT replaced here).', fs=7.8, color=INK, ha='left')
    save(fig, 'f07_distillation.png')


# ---------------------------------------------------------------------------------------------- 8. losses
def fig_losses():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    # cos
    ax = axs[0]
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.75, 1.5); ax.axis('off')
    ax.annotate('', xy=(0.2, 1.1), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=2))
    ax.annotate('', xy=(0.85, 0.75), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=TEAL, lw=2))
    ax.text(0.05, 1.18, 'teacher image\nvector', fontsize=7.5, color=BLUE, ha='center')
    ax.text(0.95, 0.72, 'student', fontsize=7.5, color=TEAL, ha='left')
    ax.text(0, -0.55, 'cos = 1 - cosine(s, t_img)\nPull the vectors into the same direction', fontsize=7.6, color=INK, ha='center')
    ax.set_title('cos (imitate)', fontsize=9, color=INK, fontweight='bold')
    # con
    ax = axs[1]
    n = 5
    M = np.eye(n)
    ax.imshow(1 - M, cmap='Greys', vmin=-0.4, vmax=1.6)
    for i in range(n):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fc=TEAL, ec='white'))
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([f'c{i+1}' for i in range(n)], fontsize=7)
    ax.set_yticklabels([f'img{i+1}' for i in range(n)], fontsize=7)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_xlabel('con = InfoNCE: in a batch, each student\nvector must pick its OWN caption\nvector (green) over the others', fontsize=7.6, color=INK)
    ax.set_title('\ncon (align to text)', fontsize=9, color=INK, fontweight='bold', pad=12)
    # sim
    ax = axs[2]
    x = np.arange(6)
    t = np.array([0.55, 0.2, 0.1, 0.07, 0.05, 0.03])
    s_ = np.array([0.35, 0.28, 0.14, 0.1, 0.08, 0.05])
    ax.bar(x - 0.2, t, 0.4, color=BLUE, label='teacher')
    ax.bar(x + 0.2, s_, 0.4, color=TEAL, label='student')
    ax.set_xticks(x); ax.set_xticklabels([f'c{i+1}' for i in x], fontsize=7)
    ax.set_yticks([])
    ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel('sim = KL(teacher || student) of the\nsoftmax over in-batch captions:\ncopy how CLIP spreads its scores', fontsize=7.6, color=INK)
    ax.set_title('sim (copy the shape)', fontsize=9, color=INK, fontweight='bold')
    for a in axs[2:]:
        for sp in ('top', 'right', 'left'):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, 'f08_losses.png')


# ---------------------------------------------------------------------------------------------- 9. cascade
def fig_cascade():
    fig, ax = canvas(7.2, 3.3, 45)
    label(ax, 50, 42.5, 'Cascade retrieval (text -> image): cheap student shortlists, CLIP re-ranks', fs=11, color=INK, bold=True)
    box(ax, 1, 26, 15, 10, 'Text query\n"a red bus"', fc=AMBER_L, ec=AMBER, fs=8.4)
    box(ax, 21, 26, 25, 10, 'STUDENT scores ALL N = 1000\ngallery images\n(0.11 GFLOPs each)', fc=TEAL_L, ec=TEAL, fs=8)
    box(ax, 51, 26, 20, 10, 'keep top K\n(K = 20 on COCO)', fc=GREY_L, ec=GREY, fs=8.4)
    box(ax, 76, 26, 23, 10, 'CLIP image tower re-scores\nonly those K images\n(8.73 GFLOPs each)', fc=BLUE_L, ec=BLUE, fs=7.8)
    arr(ax, 16, 31, 21, 31); arr(ax, 46, 31, 51, 31); arr(ax, 71, 31, 76, 31)
    box(ax, 21, 8, 78, 13, 'Cost per query, nothing precomputed:  N x F_student + K x F_CLIP\n'
        'CLIP only: 1000 x 8.73 = 8,725 GFLOPs.   MobileNetV3-S cascade K=20: 287 GFLOPs (0.03x).\n'
        'COCO t2i R@1: CLIP 48.8 -> cascade 48.3 (99%).   Student alone: 32.4.', fc=GREY_L, ec=GREY, fs=8)
    arr(ax, 87.5, 26, 87.5, 21.2)
    box(ax, 1, 8, 16, 13, 'Final ranking\nuses CLIP\nscores', fc=GREEN_L, ec=GREEN, fs=8)
    arr(ax, 21, 14.5, 17.2, 14.5, color=GREEN)
    save(fig, 'f09_cascade.png')


# ---------------------------------------------------------------------------------------------- 10. text student
def fig_text_student():
    fig = plt.figure(figsize=(7.2, 3.5))
    ax = fig.add_axes([0, 0, 0.62, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis('off')
    label(ax, 50, 57, 'Text-tower student (script 33)', fs=10.5, color=INK, bold=True)
    steps = [('caption tokens (CLIP tokenizer, up to 77)', GREY_L, GREY),
             ('token embedding table 49,408 x 256 (init: PCA of CLIP\'s own)', AMBER_L, AMBER),
             ('+ position embedding', AMBER_L, AMBER),
             ('6 causal transformer layers, width 256, 4 heads, FFN 1024', TEAL_L, TEAL),
             ('LayerNorm; read the end-of-text token (EOT)', TEAL_L, TEAL),
             ('linear 256 -> 512, L2-normalise', GREEN_L, GREEN)]
    y = 48
    for i, (t, fc, ec) in enumerate(steps):
        box(ax, 4, y, 92, 6, t, fc=fc, ec=ec, fs=7.9)
        if i < len(steps) - 1:
            arr(ax, 50, y, 50, y - 2.8)
        y -= 8.6
    label(ax, 50, 2.5, 'Loss: cos to CLIP text vector + InfoNCE vs CLIP image vectors', fs=7.6, color=INK)
    ax2 = fig.add_axes([0.70, 0.18, 0.28, 0.66])
    names = ['CLIP text\ntower', 'text\nstudent']
    emb = [49408 * 512 / 1e6, 49408 * 256 / 1e6]
    layers = [63.4 - 49408 * 512 / 1e6 - 77 * 512 / 1e6 - 0.26, 4.74]
    other = [77 * 512 / 1e6 + 0.26, 17.54 - 12.65 - 4.74]
    ax2.bar(names, emb, color=AMBER, label='token embeddings')
    ax2.bar(names, layers, bottom=emb, color=TEAL, label='transformer layers')
    ax2.bar(names, other, bottom=[a + b for a, b in zip(emb, layers)], color=GREY, label='position + projection')
    ax2.set_ylabel('parameters (millions)', fontsize=8)
    ax2.tick_params(labelsize=8)
    ax2.text(0, 63.4 + 1.5, '63.4M', ha='center', fontsize=8.5, fontweight='bold')
    ax2.text(1, 17.54 + 1.5, '17.5M', ha='center', fontsize=8.5, fontweight='bold')
    ax2.set_ylim(0, 100)
    ax2.legend(fontsize=6.5, frameon=False, loc='upper right')
    for sp in ('top', 'right'):
        ax2.spines[sp].set_visible(False)
    save(fig, 'f10_text_student.png')


# ---------------------------------------------------------------------------------------------- 11. small model results
def fig_small_model():
    d = json.load(open(DIST / 'small_model_results.json'))
    ref = d['CLIP / CLIP']
    rows = [('CLIP image +\ntext student', 'CLIP image / text student'),
            ('MobileNetV3-S +\nCLIP text', 'MobileNetV3-S, COCO 20K / CLIP text'),
            ('MobileNetV3-S +\ntext student', 'MobileNetV3-S, COCO 20K / text student')]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, (ds, title) in zip(axs, (('coco', 'COCO (in-domain)'), ('flickr', 'Flickr30k (transfer)'))):
        x = np.arange(len(rows))
        for off, k, c, lab in ((-0.19, 'i2t_r1', BLUE, 'image-to-text'), (0.19, 't2i_r1', AMBER, 'text-to-image')):
            vals = [100 * d[r][ds][k] / ref[ds][k] for _, r in rows]
            b = ax.bar(x + off, vals, 0.38, color=c, label=lab)
            for xi, v in zip(x + off, vals):
                ax.text(xi, v + 1.5, f'{v:.0f}', ha='center', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([r for r, _ in rows], fontsize=7.4)
        ax.set_title(title, fontsize=9.5, color=INK, fontweight='bold')
        ax.set_ylim(0, 110)
        ax.grid(axis='y', alpha=0.3)
        ax.axhline(100, color=GREY, ls='--', lw=1)
    axs[0].set_ylabel('% of CLIP R@1 retained', fontsize=8.5)
    axs[1].legend(fontsize=7.5, frameon=False, loc='upper right')
    fig.suptitle('Small text tower: in-domain it is fine, under transfer it costs a lot (single seed)', fontsize=9.3, color=INK, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, 'f11_small_model.png')


if __name__ == '__main__':
    for f in (fig_roadmap, fig_retrieval, fig_graph_examples, fig_graph_model, fig_conditions, fig_graph_results,
              fig_distill, fig_losses, fig_cascade, fig_text_student, fig_small_model):
        f()
