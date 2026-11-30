"""Build MTP_Guide_Presentation.pptx: the full presentation for the PhD-guide meeting, in a teaching flow.

Run:  python3 deck/build_presentation.py
Numbers come from FINAL_RESULTS.md, phase_1_5k_poc/results/ and the new small-model results (SMALL_MODEL_TABLE.md).
"""
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from deck_lib import *   # noqa
from deck_lib import _reg, CUR   # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
FIG = os.path.join(ROOT, 'study_guide', 'figs')
DIST = os.path.join(ROOT, 'phase_1_5k_poc', 'results', 'distill')
OUT = os.path.join(ROOT, 'MTP_Guide_Presentation.pptx')
prs = new_presentation()


def pic(slide, path, bx, by, bw, bh, name='picture'):
    """Place a picture fitted (centred) inside the box (bx, by, bw, bh)."""
    iw, ih = Image.open(path).size
    sc = min(bw / iw, bh / ih)
    w, h = iw * sc, ih * sc
    x, y = bx + (bw - w) / 2, by + (bh - h) / 2
    slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    _reg('picture', x, y, w, h, None, name)


def bl(items, size=15, after=8, color=BODY):
    return [{'t': t, 'bullet': True, 'size': size, 'after': after, 'color': color} for t in items]


# =====================================================================  1. TITLE
def s_title():
    s = new_slide(prs, 'Graph Augmentation and Knowledge Distillation for Efficient Image\u2013Text Retrieval',
                  dark=True, footer=False, title_size=38, title_box=(0.9, 1.5, 10.8, 2.1),
                  notes=("Opening, about one minute. This is a progress review. The project started as: can knowledge graphs improve "
                         "CLIP-style image-text retrieval? That answer was negative. I then redirected the work to making retrieval cheaper: "
                         "distilling CLIP into small networks, stress-testing the result, building a cascade, and compressing the text tower. "
                         "I will show everything, including what did not work. Fill in your name, guide, department and date on this slide first."))
    tb(s, 0.9, 0.85, 8, 0.4, [{'t': 'MTP PROGRESS REVIEW  \u00b7  FOR DISCUSSION AND FEEDBACK', 'size': 13, 'bold': True, 'color': TEAL_M}],
       name='kicker', check=False)
    tb(s, 0.9, 3.75, 10.8, 0.5, [{'t': 'What I tested, what worked, what did not, and where I need your advice', 'size': 20, 'color': 'C9D6DC'}],
       name='subtitle')
    chips = [('Part A: graph augmentation', 'No reliable gain over strong controls', CORAL),
             ("Part B: distilling CLIP", 'Strong in-domain, weak transfer', TEAL_M),
             ('Extensions', 'Cascade and a small text tower', AMBER)]
    for i, (h1, h2, col) in enumerate(chips):
        x = 0.9 + i * 3.95
        card(s, x, 4.75, 3.75, 1.15, fill='22343F', line=col, line_w=1.5)
        tb(s, x + 0.1, 4.85, 3.55, 0.95, [{'t': h1, 'size': 16, 'bold': True, 'color': WHITE, 'after': 2},
                                           {'t': h2, 'size': 14, 'color': 'C9D6DC', 'after': 0}], name=f'chip{i}')
    tb(s, 0.9, 6.55, 10, 0.4, [{'t': '[Your name]  \u00b7  [Guide]  \u00b7  [Department]  \u00b7  [Date]', 'size': 14, 'color': '9FB3BD'}], name='byline')


# =====================================================================  2. STORY
def s_story():
    s = new_slide(prs, 'The whole project in one picture', 'Overview', 'R',
                  notes=("Use this slide to give the whole story in about 90 seconds. Top: one question. Left branch: graphs, negative result, so the planned "
                         "82K run was not done. Right branch: distillation, positive in-domain. Bottom right: the stress tests and extensions I added because "
                         "the first results looked good and I wanted to see if they survived. Bottom left is the honest status in one line."))
    pic(s, os.path.join(FIG, 'f01_roadmap.png'), LM, 1.55, 7.7, 5.2, name='roadmap')
    tb(s, 8.55, 1.65, 4.2, 5.0,
       [{'t': 'HONEST STATUS', 'size': 11, 'bold': True, 'color': TEAL, 'after': 6}] +
       bl(['Graphs: no reliable gain, controls matched the real method', 'Distillation: EfficientNet-B0 keeps 75\u201388% of CLIP on COCO',
           'Transfer: only 34\u201355% on Flickr30k', 'Cascade: 99% of CLIP t2i with 3% of the FLOPs (best case)',
           'Small text tower: 19.6M-parameter model, costly under transfer'], size=14, after=9),
       fill=TEAL_L, line=TEAL, line_w=1.25, radius=0.05, inset=(0.2, 0.15), name='status')


AGENDA_ROWS = []


def s_agenda():
    s = new_slide(prs, 'Agenda: what I will walk you through', 'Overview', 'R', backlink=False,
                  notes=("In slide-show mode click a row to jump to that part; the Agenda button at the top right of every slide returns here. "
                         "Order: background first so the numbers make sense; then Part A (graphs, ended negative); Part B (distillation); the stress tests "
                         "that show what Part B does and does not mean; the cascade; the small text tower; and last, the assessment and my open points."))
    rows = [('Background', 'What retrieval is, how it is measured, which datasets are used', 'Background: what is being measured'),
            ('Part A: graph augmentation', 'Which graphs, how the model works, the controls, the result', 'Part A: the question and the idea'),
            ("Part B: distilling CLIP", 'What distillation is, how it was done, losses, COCO results, cost', 'Part B: what distillation is'),
            ('Stress tests', 'TinyCLIP, Flickr30k transfer, data scaling, CC3M variety', 'Against a published small CLIP (TinyCLIP-8M)'),
            ('Cascade retrieval', 'Student shortlists, CLIP re-ranks: accuracy and cost', 'Cascade: student shortlists, CLIP re-ranks'),
            ('Small text tower', 'A fully small model and what it costs', 'Compressing the text tower too'),
            ('Assessment and open points', 'What holds up, limits, next steps, my questions', 'What holds up and what does not')]
    for i, (h1, h2, target) in enumerate(rows):
        shp = tb(s, LM, 1.56 + i * 0.73, CW, 0.65, [{'t': h1, 'size': 17, 'bold': True, 'color': INK, 'after': 0},
                                                     {'t': h2, 'size': 13, 'color': BODY, 'after': 0}],
                 fill=GREY_L, radius=0.12, inset=(0.25, 0.04), name=f'agenda{i}')
        AGENDA_ROWS.append((shp, target))
    tb(s, LM, 6.67, CW, 0.28, [{'t': 'Click a row in slide-show mode to jump to that part.', 'size': 11, 'color': MUTED}], name='agenda_hint', check=False)


# =====================================================================  BACKGROUND
def s_background():
    s = new_slide(prs, 'Background: what is being measured', 'Background', 'R',
                  notes=("Keep this short; it sets vocabulary. A two-tower model embeds an image and a caption into the same 512-number space; retrieval ranks by "
                         "dot product. Image-to-text and text-to-image are the two directions. R@1 is how often the correct answer is ranked first. CLIP ViT-B/32 "
                         "has an image tower of 87.8M parameters and a text tower of 63.4M, 151.3M in total. Everything later is about shrinking the image tower, "
                         "and in the last part, the text tower too."))
    pic(s, os.path.join(FIG, 'f02_retrieval.png'), LM, 1.55, 7.6, 4.2, name='retrieval')
    tb(s, 8.4, 1.6, 4.35, 4.3,
       [{'t': 'KEY FACTS', 'size': 11, 'bold': True, 'color': TEAL, 'after': 6}] +
       bl(['CLIP ViT-B/32: image tower 87.8M, text tower 63.4M, total 151.3M parameters',
           'Same 512-number space for photos and captions',
           'i2t: photo to caption. t2i: caption to photo',
           'R@1: correct answer ranked first'], size=14, after=9),
       fill=GREY_L, radius=0.05, inset=(0.2, 0.14), name='facts')
    takeaway(s, 'Everything in this talk is a question about how well a smaller or modified model reproduces CLIP\'s ranking, measured by R@K on 1,000-image galleries (chance = 0.1%).',
             y=6.0, h=0.85)


def s_metrics():
    s = new_slide(prs, 'Metrics, protocols and datasets', 'Background', 'R',
                  notes=("Two protocols appear. The 1-caption protocol uses the first caption of each image; the 5-caption protocol is the standard COCO way: all five "
                         "captions, and an i2t hit counts if any of the five is in the top K. So 5-caption i2t numbers are higher than 1-caption ones and must not be mixed. "
                         "Retention is student R@1 divided by CLIP R@1 on the same protocol. Datasets: COCO for training and in-domain test; Flickr30k is a pure transfer "
                         "test, never trained on; CC3M adds web-style training data; Visual Genome provides scene graphs for Part A."))
    rows = [['Term', 'Meaning'],
            ['1-caption', 'Each image paired with its first caption. COCO CLIP: i2t 51.9, t2i 47.9'],
            ['5-caption (standard)', 'All 5 captions; i2t hit if any is in the top K. COCO CLIP: i2t 69.0, t2i 48.8'],
            ['Retention', 'Student R@1 / CLIP R@1 on the same protocol, e.g. 40.5 / 69.0 = 59%'],
            ['Test sets', '5K COCO val2014 images in 10 random 1K splits; Flickr30k Karpathy test (1K images)']]
    table(s, LM, 1.6, [2.4, 9.73], rows, size=13, min_h=0.45, name='metrics')
    rows2 = [['Dataset', 'Role'],
             ['COCO', 'Part A graph tests; Part B training (20K train2014) and in-domain test'],
             ['Visual Genome', 'Part A: scene graphs (42,732 in the knowledge base)'],
             ['Flickr30k', 'Transfer test only; never trained on'],
             ['CC3M', 'Web-style images added to training to test variety']]
    table(s, LM, 4.15, [2.4, 9.73], rows2, size=13, min_h=0.45, name='datasets')


# =====================================================================  PART A
def s_a_question():
    s = new_slide(prs, 'Part A: the question and the idea', 'Part A', 'A',
                  notes=("The idea: a caption has structure, objects and relations. Giving the model retrieved knowledge graphs, in the spirit of retrieval-augmented "
                         "generation, might add context that one CLIP vector misses. The plan had a stop rule: test at 5K images with strong controls and only scale to "
                         "82K if a real gain appears. I want to be clear that this was a deliberate, conservative design, so a negative result is a finding, not a failure."))
    cards = [('THE QUESTION', 'Do retrieved knowledge graphs improve image\u2013text retrieval over frozen CLIP features?', TEAL),
             ('THE DESIGN', 'Retrieve 5 graphs per image from a knowledge base, encode them, fuse into the image vector, train small heads on 3,600 images. CLIP stays frozen.', BLUE),
             ('THE STOP RULE', 'Scale to 82K images only if graph_retrieved beats every control at 5K. Otherwise stop and redirect.', CORAL)]
    for i, (lab, txt, col) in enumerate(cards):
        x = LM + i * 4.12
        card(s, x, 1.65, 3.89, 3.0, fill=GREY_L)
        tb(s, x + 0.18, 1.78, 3.55, 0.3, [{'t': lab, 'size': 11, 'bold': True, 'color': col}], name=f'alab{i}')
        tb(s, x + 0.18, 2.15, 3.55, 2.4, [{'t': txt, 'size': 15}], name=f'atxt{i}')
    tb(s, LM, 4.85, CW, 1.15,
       [{'t': 'WHAT A VALID WIN LOOKS LIKE', 'size': 11, 'bold': True, 'color': TEAL, 'after': 3},
        {'t': 'graph_retrieved must beat no-graph, random-graph and flat-text controls, across 10 seeds and 3 setups. A gain over only one of them is not enough.', 'size': 14, 'after': 0}],
       fill=TEAL_L, line=TEAL, line_w=1.25, radius=0.06, inset=(0.2, 0.1), name='valid')


def s_a_graphs():
    s = new_slide(prs, 'Part A: which graphs were used', 'Part A', 'A',
                  notes=("Two graph sources. Caption graphs: spaCy noun phrases from 5,000 COCO train2014 captions. Measured on the stored file they average 2.95 nodes "
                         "and 0.38 edges, and only 27.5% have any edge, so this is a weak test of structure. Visual Genome scene graphs: human-annotated objects and "
                         "relations, up to 20 nodes and 20 triples, 42,732 graphs in the knowledge base. Each evaluation image's own graph is never in the knowledge "
                         "base. The oracle condition is the exception: it deliberately gives the image its own graph as an upper bound."))
    pic(s, os.path.join(FIG, 'f03_graph_examples.png'), LM, 1.5, 8.3, 5.5, name='graph_examples')
    tb(s, 9.1, 1.6, 3.65, 5.3,
       [{'t': 'THREE THINGS TO NOTICE', 'size': 11, 'bold': True, 'color': TEAL, 'after': 6}] +
       bl(['Caption graphs are mostly bags of 2\u20134 noun phrases', 'VG graphs are richer, but describe other images',
           'Oracle = the image\'s own graph: a cheating upper bound'], size=14, after=10),
       fill=GREY_L, radius=0.05, inset=(0.18, 0.14), name='gnotes')


def s_a_model():
    s = new_slide(prs, 'Part A: how the graph model works', 'Part A', 'A',
                  notes=("Walk the diagram. CLIP is frozen. The image embedding is a search key: top-5 graphs by cosine similarity. A graph encoder turns them into one "
                         "vector. A fusion MLP combines it with the image vector; its last layer starts at zero so the model begins exactly like the no-graph baseline. "
                         "Only the small heads, the fusion MLP and the graph encoder are trained, with a contrastive loss. 10 seeds, a new 3600/400/1000 split each, best "
                         "epoch chosen on validation."))
    pic(s, os.path.join(FIG, 'f04_graph_model.png'), LM, 1.5, 12.1, 4.45, name='graph_model')
    takeaway(s, 'Only the heads, the fusion MLP and the graph encoder are trained (0.5M\u20131.9M parameters). CLIP never changes, so any difference comes from what is fed into the fusion layer.',
             y=6.0, h=0.85)


def s_a_controls():
    s = new_slide(prs, 'Part A: the controls and why they exist', 'Part A', 'A',
                  notes=("This slide is the scientific core of Part A. Each control rules out a boring explanation. baseline_mlp rules out 'extra capacity'. graph_random rules out "
                         "'any extra input'. graph_flat rules out 'structure does not matter, retrieved text is enough'. The oracle tells us whether perfect graphs could help at all. "
                         "The real method must beat all of them."))
    pic(s, os.path.join(FIG, 'f05_conditions.png'), LM, 1.5, 12.1, 5.45, name='conditions')


def s_a_results():
    s = new_slide(prs, 'Part A: results on four setups', 'Part A', 'A',
                  notes=("Panels: A is frozen CLIP with caption graphs, B is frozen CLIP with Visual Genome graphs, C and D are weak frozen ImageNet backbones with VG graphs. "
                         "Teal is the real method, amber the oracle, salmon the controls, grey zero-shot CLIP. In every panel the teal bar is inside the error bars of the controls. "
                         "Point out that zero-shot CLIP is actually the highest i2t bar in A and B: training small heads on 3,600 images shifts i2t down about 2 points and t2i up "
                         "1 to 2 points, and the graph machinery does not change that."))
    pic(s, os.path.join(FIG, 'f06_graph_results.png'), LM, 1.5, 7.0, 5.4, name='graph_results')
    tb(s, 7.9, 1.6, 4.85, 5.2,
       [{'t': 'HOW TO READ IT', 'size': 11, 'bold': True, 'color': TEAL, 'after': 6}] +
       bl(['Bars: image-to-text R@1, mean of 10 seeds; error bars: std across seeds (1\u20132 points)',
           'Teal (retrieved) is never clearly above the salmon controls or the blue baselines',
           'Even the amber oracle adds under 1 point (or less)',
           'Weak backbones (C, D) are about 17\u201320%, so the scale differs'], size=14, after=9),
       fill=GREY_L, radius=0.05, inset=(0.2, 0.14), name='gres')


def s_a_verdict():
    s = new_slide(prs, 'Part A: paired comparisons and verdict', 'Part A', 'A',
                  notes=("Paired comparisons use the same seeds and splits, so they are more sensitive than comparing means. retrieved vs random is minus 0.25, 3 of 10 wins "
                         "in the caption-graph test, and minus 0.19, 5 of 10 in the VG test. That is what no signal looks like. The oracle gives +0.63 on CLIP with VG and +0.86 on "
                         "MobileNetV3-S but minus 0.38 on EfficientNet-B0. I will not claim 'graphs can never help': the claim is no gain in this setup, with this late-fusion design."))
    rows = [['Comparison (i2t R@1)', 'Mean difference', 'Wins / 10'],
            ['Caption graphs: retrieved vs random', '\u22120.25', '3'],
            ['Caption graphs: retrieved vs no-graph MLP', '+0.65', '8'],
            ['VG graphs: retrieved vs random', '\u22120.19', '5'],
            ['VG graphs: retrieved vs no-graph MLP', '+0.27', '6'],
            ['VG graphs: oracle vs no-graph MLP', '+0.63', '7'],
            ['MobileNetV3-S + VG: oracle vs MLP', '+0.86', '7'],
            ['EfficientNet-B0 + VG: oracle vs MLP', '\u22120.38', '3']]
    table(s, LM, 1.6, [4.6, 1.7, 1.1], rows, size=13, min_h=0.46, aligns=['l', 'c', 'c'], name='paired')
    tb(s, 8.2, 1.6, 4.55, 4.1,
       [{'t': 'WHAT THIS SHOWS', 'size': 11, 'bold': True, 'color': TEAL, 'after': 5}] +
       bl(['Retrieved graphs = random graphs within noise', 'Even perfect graphs add under 1 point', 'No gain in this setup, so I did not scale to 82K'],
          size=14, after=8) +
       [{'t': 'WHAT IT DOES NOT SHOW', 'size': 11, 'bold': True, 'color': CORAL, 'after': 5}] +
       bl(['That graphs can never help (other fusion designs untested)'], size=14, after=0),
       fill=GREY_L, radius=0.05, inset=(0.2, 0.12), name='verdictA')
    takeaway(s, 'The honest conclusion is "no gain from graphs in this setup". Caption graphs are weak (27.5% have an edge); a different way of injecting structure was not tested.',
             y=6.0, h=0.85)


# =====================================================================  PART B
def s_b_what():
    s = new_slide(prs, 'Part B: what distillation is', 'Part B', 'B',
                  notes=("Plain language: a small student learns from a big teacher's outputs instead of only from labels. Analogy: study the grandmaster's moves instead of only the rules. "
                         "Here the teacher is CLIP ViT-B/32 and the student replaces only the image tower, so its output vector lands in CLIP's 512-dimensional space and the unchanged CLIP text "
                         "tower still works. Why only the image tower: in retrieval over a gallery the image tower runs on every gallery image, while the text tower runs once per query. "
                         "The key practical trick: run CLIP once, save the outputs to disk, and never run CLIP during training."))
    pic(s, os.path.join(FIG, 'f07_distillation.png'), LM, 1.5, 7.9, 5.0, name='distill_overview')
    tb(s, 8.7, 1.6, 4.05, 5.2,
       [{'t': 'IN PLAIN WORDS', 'size': 11, 'bold': True, 'color': TEAL, 'after': 6}] +
       bl(['Teacher: frozen CLIP ViT-B/32', 'Student: small CNN that outputs a 512-number vector', 'Goal: land in CLIP\'s space, so CLIP\'s text tower still works',
           'Trick: cache the teacher once, train only on the cache'], size=14, after=9),
       fill=TEAL_L, line=TEAL, line_w=1.25, radius=0.05, inset=(0.2, 0.14), name='distill_words')


def s_b_how():
    s = new_slide(prs, 'Part B: how the distillation was done', 'Part B', 'B',
                  notes=("Walk the three boxes. Data: 20K COCO train2014 images for training, 1K held-out for choosing the epoch, 5K val2014 for the final test; nothing from val2014 is used "
                         "for training. Students: MobileNetV3-Small (2.04M parameters in total) and EfficientNet-B0 (5.84M), both ImageNet-pretrained and fully fine-tuned, with an MLP head to 512. "
                         "Training: AdamW 5e-4, batch 128, 15 epochs; 16 minutes for MobileNetV3-S and about 73 minutes for EfficientNet-B0 on the laptop GPU. 3 seeds each."))
    cards = [('DATA', ['20K COCO train2014 images + 5 captions each', '1K held-out images pick the epoch', 'Test: 5K val2014, never trained on', 'Teacher outputs cached once (script 18)']),
             ('STUDENTS', ['MobileNetV3-Small: 2.04M params, 8 MB', 'EfficientNet-B0: 5.84M params, 23 MB', 'ImageNet-pretrained, fully fine-tuned', 'MLP head: features \u2192 1024 \u2192 512, normalised']),
             ('TRAINING', ['AdamW lr 5e-4, batch 128, 15 epochs', 'Warm-up then cosine, grad clip 1.0, flip aug.', '16 min (MobileNet), 73 min (EfficientNet) per run', '3 seeds per configuration'])]
    for i, (h, items) in enumerate(cards):
        x = LM + i * 4.12
        card(s, x, 1.65, 3.89, 4.15, fill=GREY_L)
        tb(s, x + 0.18, 1.75, 3.55, 0.35, [{'t': h, 'size': 13, 'bold': True, 'color': TEAL}], name=f'hh{i}')
        tb(s, x + 0.18, 2.2, 3.55, 3.55, bl(items, size=14, after=10), name=f'hi{i}')
    takeaway(s, 'CLIP is never run during training: only cached embeddings are used. That is what made a laptop-scale study possible.', y=6.0, h=0.85)


def s_b_losses():
    s = new_slide(prs, 'Part B: the three losses', 'Part B', 'B',
                  notes=("cos: pull the student vector toward the teacher image vector. con: contrastive, InfoNCE against CLIP's caption vectors, inside a batch of 128 each student vector "
                         "must score its own caption above the other 127, with CLIP's own temperature 100. sim: copy the teacher's similarity distribution, a KL divergence. "
                         "Total loss is cos plus con plus sim, equal weights. The ablation on the next slide shows which one matters."))
    pic(s, os.path.join(FIG, 'f08_losses.png'), LM, 1.5, 12.1, 3.55, name='losses')
    rows = [['Loss', 'Formula in words', 'What it teaches'],
            ['cos', '1 \u2212 cosine(student, teacher image vector)', 'Imitate the teacher\'s image embedding'],
            ['con', 'Symmetric InfoNCE, student vs CLIP caption vectors, scale 100', 'Pick the own caption among 128; aligns to the text space'],
            ['sim', 'KL(teacher similarity distribution \u2016 student\'s)', 'Rank wrong captions the way CLIP does']]
    table(s, LM, 5.1, [1.0, 6.0, 5.13], rows, size=13, min_h=0.42, name='loss_table')


def s_b_ablation():
    s = new_slide(prs, 'Part B: loss ablation', 'Part B', 'B',
                  notes=("COCO, 1-caption protocol, 1K test splits. CLIP is 51.9 and 47.9. MobileNetV3-S with cos only is 19.3 and 21.1: copying the image vector is not enough. "
                         "Adding the contrastive loss lifts it to 30-32. cos plus con plus sim gives nothing beyond cos plus con within noise. EfficientNet-B0 with all three losses "
                         "reaches 40.0 and 42.4: a bigger backbone matters more than any loss choice. Cosine to the teacher: cos-only 0.84, con-only 0.30, and yet con-only retrieves "
                         "almost as well, so the accurate description is 'align a small image tower to CLIP's text space'."))
    cats = ['CLIP', 'MB: cos', 'MB: con', 'MB: cos+con', 'MB: all 3', 'EB0: all 3']
    bar_chart(s, LM, 1.55, 7.9, 4.3, cats, [('image-to-text R@1', [51.9, 19.3, 30.4, 31.6, 31.5, 40.0]), ('text-to-image R@1', [47.9, 21.1, 31.3, 32.0, 32.2, 42.4])],
              [TEAL, AMBER], vmin=0, vmax=60, unit=10, ytitle='R@1 (%)', label_fmt='0.0', size=12, label_size=10, gap=60, name='ablation_chart')
    tb(s, 8.75, 1.6, 4.0, 4.3,
       [{'t': 'WHAT IT SHOWS', 'size': 11, 'bold': True, 'color': TEAL, 'after': 5}] +
       bl(['con is what makes retrieval work: +12 points over cos alone', 'cos adds only +1.2 / +0.7 on top of con', 'sim adds nothing on COCO',
           'Bigger backbone beats any loss: EfficientNet-B0 40.0 / 42.4'], size=14, after=8),
       fill=GREY_L, radius=0.05, inset=(0.18, 0.12), name='abl_text')
    takeaway(s, 'A con-only student is far from CLIP\'s image vectors (cosine 0.30) yet retrieves almost as well. So the method is "align a small image tower to CLIP\'s text space".', y=6.0, h=0.85)


def s_b_main():
    s = new_slide(prs, 'Part B: main result on COCO', 'Part B', 'B',
                  notes=("This is the headline in-domain result. Under the standard 5-caption protocol EfficientNet-B0 keeps 75% of CLIP's image-to-text R@1 and 88% of text-to-image, "
                         "with 15x fewer image-tower parameters. MobileNetV3-S keeps 59% and 66% with 43x fewer. TinyCLIP, a published small CLIP evaluated zero-shot, is shown as a reference: "
                         "86% and 85%. Under the 1-caption protocol the same models keep 77/89% and 61/67%. Three seeds each; seed standard deviation is under 0.7 points. "
                         "I will be clear on the next slides that this is an in-domain result."))
    cats = ['EfficientNet-B0', 'MobileNetV3-S', 'TinyCLIP-8M (zero-shot)']
    bar_chart(s, LM, 1.55, 7.4, 4.3, cats, [('image-to-text', [75, 59, 86]), ('text-to-image', [88, 66, 85])], [TEAL, AMBER], vmin=0, vmax=100, unit=20,
              ytitle='% of CLIP R@1 retained', size=12, label_size=11, gap=70, title='COCO, 5-caption protocol', name='main_chart')
    rows = [['Model', 'Params', 'i2t R@1', 't2i R@1'],
            ['CLIP (teacher)', '87.9M', '69.0', '48.8'],
            ['EfficientNet-B0', '5.84M', '51.7', '43.0'],
            ['MobileNetV3-S', '2.04M', '40.5', '32.4'],
            ['TinyCLIP-8M', '8.28M', '59.6', '41.3']]
    table(s, 8.2, 1.65, [2.0, 0.9, 0.85, 0.8], rows, size=12, min_h=0.45, aligns=['l', 'c', 'c', 'c'], name='main_table')
    tb(s, 8.2, 4.3, 4.55, 1.55, bl(['Params are the image tower only', '1-caption: 77/89% and 61/67% retained', '3 seeds, std under 0.7 points'], size=13, after=5),
       name='main_notes')
    takeaway(s, 'In-domain, a 15x smaller image tower keeps most of CLIP\'s ranking quality; the smallest keeps about 60%. TinyCLIP is a reference only (zero-shot, different data).',
             y=6.0, h=0.85)


def s_b_cost():
    s = new_slide(prs, 'Part B: cost of the models', 'Part B', 'B',
                  notes=("Image tower only; the text tower is unchanged here. Parameters and FLOPs reductions are exact: 43x and 79x for MobileNetV3-S, 15x and 11x for EfficientNet-B0. "
                         "Latency depends on the setting: on CPU at batch 1 with ONNX Runtime, MobileNetV3-S is 13x faster than CLIP, EfficientNet-B0 2.7x. At batch 32, CLIP's best CPU "
                         "number is 7.1 ms per image, so MobileNetV3-S is about 5x faster and EfficientNet-B0 only about 1.2x. All numbers are from one Apple laptop. PyTorch's own CPU "
                         "backend is slow on the students' depthwise convolutions, which is why I report ONNX Runtime."))
    rows = [['Image tower', 'Params', 'Size', 'GFLOPs / img', 'CPU b1 (ONNX)', 'CPU b32', 'GPU (MPS) b32'],
            ['CLIP ViT-B/32', '87.9M', '351 MB', '8.73', '27.1 ms', '7.1 ms', '4.28 ms'],
            ['EfficientNet-B0', '5.84M (15x less)', '23 MB', '0.77 (11x less)', '9.9 ms (2.7x)', '5.9 ms', '3.94 ms'],
            ['MobileNetV3-S', '2.04M (43x less)', '8 MB', '0.11 (79x less)', '2.1 ms (13x)', '1.3 ms', '0.88 ms']]
    table(s, LM, 1.7, [2.0, 1.9, 1.1, 1.8, 1.8, 1.3, 2.23], rows, size=13, min_h=0.62, aligns=['l', 'c', 'c', 'c', 'c', 'c', 'c'], name='cost_table')
    tb(s, LM, 4.4, CW, 1.4,
       bl(['Size and FLOPs reductions are exact; latency depends on setting (batch size, CPU or GPU)',
           'EfficientNet-B0 is mainly a size win: only about 1.1\u20131.2x faster at batch 32 or on the GPU',
           'All timings from one Apple laptop, not a phone'], size=14, after=7), name='cost_notes')
    takeaway(s, 'MobileNetV3-S: 43x fewer parameters and 13x faster at CPU batch 1. Quote the setting every time; the speed-up changes with it.', y=6.0, h=0.85)


# =====================================================================  STRESS TESTS
def s_ref():
    s = new_slide(prs, 'Against a published small CLIP (TinyCLIP-8M)', 'Stress tests', 'B',
                  notes=("TinyCLIP ViT-8M/16 has an 8.28M-parameter image tower and its own 15.2M text tower, trained on 15M YFCC pairs, evaluated zero-shot. On COCO it keeps 86/85% of CLIP. "
                         "EfficientNet-B0 beats it only at text-to-image R@1 (43.0 vs 41.3), and that is an in-domain effect, since my students were trained on COCO and TinyCLIP was not. "
                         "It is a reference point, not a competition, and its latency was measured only with PyTorch so it is not comparable with my ONNX numbers."))
    rows = [['COCO, 5-caption', 'i2t R@1', 'i2t R@5', 't2i R@1', 't2i R@5'],
            ['CLIP ViT-B/32', '69.0', '90.3', '48.8', '77.7'],
            ['TinyCLIP-8M (zero-shot)', '59.6', '85.3', '41.3', '72.3'],
            ['EfficientNet-B0 (student)', '51.7', '81.9', '43.0', '76.5'],
            ['MobileNetV3-S (student)', '40.5', '72.1', '32.4', '65.8']]
    table(s, LM, 1.65, [3.6, 1.4, 1.4, 1.4, 1.4], rows, size=14, min_h=0.52, aligns=['l', 'c', 'c', 'c', 'c'], name='ref_table')
    tb(s, 10.5, 1.65, 2.3, 3.1, [{'t': 'Image tower 8.28M params, 33 MB, 3.18 GFLOPs; own text tower 15.2M; trained on 15M YFCC pairs', 'size': 13}],
       fill=GREY_L, radius=0.06, inset=(0.15, 0.12), name='tiny_facts')
    tb(s, LM, 4.5, 9.7, 1.3, bl(['TinyCLIP is better at i2t; EfficientNet-B0 is ahead only at t2i R@1 (43.0 vs 41.3)', 'That edge is in-domain: the students trained on COCO, TinyCLIP did not'],
                                size=14, after=7), name='ref_notes')
    takeaway(s, 'TinyCLIP is a reference, not a fair competitor: zero-shot, 15M training pairs, different text tower. It sets the bar for what broader training can reach.', y=6.0, h=0.85)


def s_flickr():
    s = new_slide(prs, 'Transfer to Flickr30k is weak', 'Stress tests', 'B',
                  notes=("The students were trained only on COCO. On Flickr30k, a different photo collection, never trained on, they keep far less of CLIP's R@1: EfficientNet-B0 48 and 55%, "
                         "MobileNetV3-S 34 and 36%, while zero-shot TinyCLIP keeps 79 and 72%. This is a negative result and the single most important limitation of Part B. "
                         "The claim therefore has to be limited to in-domain retrieval."))
    cats = ['EfficientNet-B0', 'MobileNetV3-S', 'TinyCLIP-8M']
    bar_chart(s, LM, 1.55, 6.0, 4.3, cats, [('COCO (in-domain)', [75, 59, 86]), ('Flickr30k (transfer)', [48, 34, 79])], [TEAL, CORAL], vmin=0, vmax=100, unit=20,
              ytitle='% of CLIP R@1 retained', title='Image-to-text', size=12, label_size=11, gap=60, name='flickr_i2t')
    bar_chart(s, 6.85, 1.55, 6.0, 4.3, cats, [('COCO (in-domain)', [88, 66, 85]), ('Flickr30k (transfer)', [55, 36, 72])], [TEAL, CORAL], vmin=0, vmax=100, unit=20,
              ytitle=None, title='Text-to-image', size=12, label_size=11, gap=60, name='flickr_t2i')
    takeaway(s, 'The students are good COCO imitators, not general CLIP replacements. EfficientNet-B0 drops from 75/88% to 48/55%; TinyCLIP, with broader data, keeps 79/72%.',
             y=6.0, h=0.85, label='THE MAIN LIMITATION')


def s_scaling():
    s = new_slide(prs, 'Data scaling: more data helps, gap stays', 'Stress tests', 'B',
                  notes=("Obvious explanation: 20K images is too little. I trained MobileNetV3-S on 5K, 10K and 20K images, 3 seeds. Both datasets improve with more data and neither has flattened, "
                         "so the students are data-limited. But the gap between COCO and Flickr30k does not shrink, it slightly widens: in i2t from 20 to 23 to 25 points. So data quantity alone "
                         "does not explain the weak transfer, within this 4x range. Caveat: epochs were fixed at 15, so fewer images also meant fewer optimiser steps."))
    line_chart(s, LM, 1.55, 7.9, 4.3, ['5K', '10K', '20K'],
               [('COCO i2t', [42, 50, 59]), ('COCO t2i', [48, 58, 66]), ('Flickr i2t', [22, 27, 34]), ('Flickr t2i', [26, 32, 36])],
               [TEAL, TEAL_M, CORAL, CORAL_M], ['a', 'a', 'b', 'b'], vmin=0, vmax=80, unit=20, ytitle='% of CLIP R@1 retained', size=12, label_size=11,
               xtitle='training images (MobileNetV3-S, 15 epochs, 3 seeds)', name='scaling_chart')
    tb(s, 8.75, 1.6, 4.0, 4.3,
       [{'t': 'WHAT IT SHOWS', 'size': 11, 'bold': True, 'color': TEAL, 'after': 5}] +
       bl(['Both lines rise; neither has flattened: the students are data-limited', 'But the COCO\u2013Flickr gap does not close: 20 \u2192 23 \u2192 25 points (i2t)',
           'Fewer images also meant fewer optimiser steps (585 / 1170 / 2340)'], size=14, after=9),
       fill=GREY_L, radius=0.05, inset=(0.18, 0.12), name='scal_text')
    takeaway(s, 'A small training set is not the whole explanation: the transfer gap persisted as COCO data grew from 5K to 20K.', y=6.0, h=0.85)


def s_variety():
    s = new_slide(prs, 'CC3M variety: helps a little', 'Stress tests', 'B',
                  notes=("Next explanation: lack of variety. I added web-style CC3M images to COCO. COCO 10K plus CC3M 10K has the same images and steps as COCO 20K. COCO 20K plus CC3M 20K has "
                         "40K images and twice the steps; there is no COCO-only 40K control because only about 28K COCO train images are available locally, so that gain mixes variety with "
                         "more training. Flickr retention rises from 27 and 32% to 38 and 39% while COCO stays flat, but the students still keep well under half of CLIP on Flickr30k, against "
                         "72-79% for TinyCLIP. Caveat: CC3M may simply resemble Flickr30k more than COCO does."))
    cats = ['COCO 10K', 'COCO 10K + CC3M 10K', 'COCO 20K', 'COCO 20K + CC3M 20K']
    bar_chart(s, LM, 1.55, 8.4, 4.3, cats, [('Flickr i2t', [27, 32, 34, 38]), ('Flickr t2i', [32, 34, 36, 39]), ('COCO i2t', [50, 52, 59, 59]), ('COCO t2i', [58, 58, 66, 64])],
              [CORAL, CORAL_M, TEAL, TEAL_M], vmin=0, vmax=80, unit=20, ytitle='% of CLIP R@1 retained', size=11, label_size=10, gap=50, name='variety_chart')
    tb(s, 9.2, 1.6, 3.55, 4.3,
       [{'t': 'WHAT IT SHOWS', 'size': 11, 'bold': True, 'color': TEAL, 'after': 5}] +
       bl(['Web data raises Flickr retention by about 4\u20135 points', 'COCO performance is unchanged', 'No COCO-only 40K control exists'], size=14, after=9),
       fill=GREY_L, radius=0.05, inset=(0.18, 0.12), name='var_text')
    takeaway(s, 'Variety helps transfer modestly but does not close the gap: even the best group keeps only 38% / 39% of CLIP on Flickr30k (TinyCLIP: 79% / 72%).', y=6.0, h=0.85)


def s_stress_sum():
    s = new_slide(prs, 'Reading the stress tests together', 'Stress tests', 'B',
                  notes=("This slide pulls the three transfer experiments together. What is established: the in-domain result is solid and survives the 5-caption protocol and 3 seeds. "
                         "What is only partly explained: the transfer gap. More COCO data and web data each help a little. What is open: whether it is the single training dataset, small total data, "
                         "or CC3M merely resembling Flickr30k. I also started a larger run, COCO 20K plus 50K CC3M images, but stopped it before it finished, so it gives no result."))
    cols = [('ESTABLISHED', TEAL, ['In-domain result survives the 5-caption protocol', 'Seed variation is small (std under 0.7 points)', 'Contrastive loss is what matters']),
            ('PARTLY EXPLAINED', AMBER_D, ['More COCO data helps both datasets, gap stays', 'Web data (CC3M) helps Flickr by about 4\u20135 points', 'Even the best student keeps under 40% on Flickr30k']),
            ('STILL OPEN', CORAL, ['One training dataset, small data', 'Does CC3M just resemble Flickr30k?', 'A larger run (COCO + 50K CC3M) was started and stopped: no result'])]
    for i, (h, col, items) in enumerate(cols):
        x = LM + i * 4.12
        card(s, x, 1.65, 3.89, 4.1, fill=GREY_L)
        tb(s, x + 0.18, 1.75, 3.55, 0.35, [{'t': h, 'size': 13, 'bold': True, 'color': col}], name=f'sh{i}')
        tb(s, x + 0.18, 2.2, 3.55, 3.45, bl(items, size=14, after=10), name=f'si{i}')
    takeaway(s, 'The transfer weakness is real and only partly explained. It is the main open question of Part B.', y=6.0, h=0.85)


# =====================================================================  CASCADE
def s_cascade():
    s = new_slide(prs, 'Cascade: student shortlists, CLIP re-ranks', 'Cascade', 'C',
                  notes=("The students are weak at picking the single best answer but good at putting the right one near the top. So the student scores the whole gallery cheaply, keeps the top K, "
                         "and CLIP re-scores only those K. No training is needed, just the saved checkpoints. Cost per query, nothing precomputed: N times student FLOPs plus K times CLIP FLOPs, "
                         "against N times CLIP FLOPs. This is text-to-image only; image-to-text saves nothing because CLIP must embed every query image."))
    pic(s, os.path.join(FIG, 'f09_cascade.png'), LM, 1.5, 12.1, 4.3, name='cascade')
    takeaway(s, 'The student only needs to get the right image into its top K; CLIP then makes the final decision. Best case: gallery CLIP embeddings are not stored.', y=6.0, h=0.85)


def s_cascade_res():
    s = new_slide(prs, 'Cascade: accuracy and cost', 'Cascade', 'C',
                  notes=("Left: how much of CLIP's text-to-image R@1 the cascade recovers, as K grows. On COCO MobileNetV3-S reaches 99% at K=20. On Flickr30k the shortlist recall is lower, "
                         "so a larger K is needed: 86% at K=20 and 95% at K=50 for MobileNetV3-S. Right: cost. MobileNetV3-S at K=20 uses 287 GFLOPs against 8,725 for CLIP alone, 0.03x. "
                         "In time, using batch-1 CPU timings, about 10% of CLIP's per-query time. EfficientNet-B0's FLOP saving is larger than its time saving because its CPU speed-up is only 2.7x."))
    line_chart(s, LM, 1.55, 6.6, 4.3, ['K = 20', 'K = 50', 'K = 100'],
               [('COCO, MobileNetV3-S', [99, 100, 100]), ('COCO, EfficientNet-B0', [101, 100, 100]), ('Flickr30k, MobileNetV3-S', [86, 95, 98]), ('Flickr30k, EfficientNet-B0', [95, 98, 99])],
               [TEAL, TEAL_M, CORAL, CORAL_M], ['a', 'b', 'b', 'a'], vmin=70, vmax=105, unit=5, ytitle='% of CLIP t2i R@1', size=12, label_size=10,
               title='Accuracy recovered by the cascade', name='cascade_chart')
    rows = [['COCO, K = 20', 'GFLOPs / query', 'vs CLIP', 'Time vs CLIP'],
            ['CLIP only', '8,725', '1.00x', '1.00x'],
            ['MobileNetV3-S + CLIP', '287', '0.03x', '0.10x'],
            ['EfficientNet-B0 + CLIP', '947', '0.11x', '0.39x']]
    table(s, 7.45, 1.65, [2.3, 1.3, 0.85, 0.85], rows, size=12, min_h=0.5, aligns=['l', 'c', 'c', 'c'], name='cascade_table')
    tb(s, 7.45, 3.85, 5.3, 2.0, bl(['MobileNetV3-S alone: 32.4 R@1; cascade K = 20: 48.3 (CLIP 48.8)', 'Flickr30k needs a larger K: shortlist recall is 70% at K = 20'], size=13, after=6),
       name='cascade_notes')
    takeaway(s, 'MobileNetV3-S + CLIP re-rank of the top 20 recovers 99% of CLIP\'s COCO t2i R@1 at 3% of the image-encoder FLOPs (best case).', y=6.0, h=0.85)


def s_cascade_lim():
    s = new_slide(prs, 'Cascade: what it does not show', 'Cascade', 'C',
                  notes=("Be upfront. 101% for EfficientNet-B0 is within noise; I am not claiming the cascade beats CLIP. There is no saving for image-to-text. The saving vanishes if the gallery's CLIP "
                         "embeddings are already stored, and shrinks when many queries share one gallery. The cascade saves compute but not memory: both models must be loaded. "
                         "FLOPs overstate EfficientNet-B0's saving relative to measured latency, so I quote both."))
    cols = [('SUPPORTED', TEAL, ['99% of CLIP COCO t2i R@1 at K = 20 (MobileNetV3-S)', 'About 30x fewer image-encoder FLOPs, about 10x less CPU time per query', 'On Flickr30k, 95\u201398% at K = 50']),
            ('NOT SUPPORTED', CORAL, ['"The cascade beats CLIP" (101% is within noise)', 'Any saving for image-to-text', 'A saving if gallery CLIP embeddings are already stored']),
            ('QUALIFIERS', AMBER_D, ['Saves compute, not memory: both models must be loaded', 'FLOPs overstate EfficientNet-B0\'s saving (9x FLOPs, about 2.6x time)', 'COCO t2i, best-case model, one laptop'])]
    for i, (h, col, items) in enumerate(cols):
        x = LM + i * 4.12
        card(s, x, 1.65, 3.89, 4.15, fill=GREY_L)
        tb(s, x + 0.18, 1.75, 3.55, 0.35, [{'t': h, 'size': 13, 'bold': True, 'color': col}], name=f'ch{i}')
        tb(s, x + 0.18, 2.2, 3.55, 3.55, bl(items, size=14, after=10), name=f'ci{i}')
    takeaway(s, 'The cascade is a practical use of a weak-but-fast student, with a best-case cost model. It is not a claim that the student replaces CLIP.', y=6.0, h=0.85)


# =====================================================================  TEXT TOWER
def s_text():
    s = new_slide(prs, 'Compressing the text tower too', 'Small text tower', 'C',
                  notes=("To claim a fully small model, the text tower has to shrink as well. The text student is a 6-layer causal transformer, width 256, 4 heads, about 17.5M parameters against "
                         "63.4M for CLIP's text tower. About 12.65M of those are the token-embedding table, which dominates. It is initialised from a PCA projection of CLIP's own token embeddings, "
                         "and trained only on cached CLIP outputs: cosine to CLIP's text vector plus a contrastive loss against CLIP's image vectors, on 100K COCO captions plus 50K CC3M captions. "
                         "On a 1K in-domain validation set it nearly matched real CLIP text, but that check was in-domain and I picked the epoch on it, so it is optimistic."))
    pic(s, os.path.join(FIG, 'f10_text_student.png'), LM, 1.5, 7.9, 4.4, name='text_student')
    tb(s, 8.7, 1.6, 4.05, 4.3,
       [{'t': 'THE TEXT STUDENT', 'size': 11, 'bold': True, 'color': TEAL, 'after': 5}] +
       bl(['17.54M parameters vs 63.4M (CLIP text tower)', 'Trained on 150K captions (100K COCO + 50K CC3M)', 'Only cached CLIP outputs used; no images are run',
           'Validation (in-domain): R@1 50.0 / 44.7 vs 49.6 / 46.6 for real CLIP text'], size=14, after=8),
       fill=GREY_L, radius=0.05, inset=(0.18, 0.12), name='text_notes')
    takeaway(s, 'The validation check is in-domain and optimistic (the epoch was chosen on it). The real test is COCO 5K and Flickr30k, on the next slide.', y=6.0, h=0.85)


def s_small():
    s = new_slide(prs, 'The fully small model: results', 'Small text tower', 'C',
                  notes=("Three combinations. First, CLIP's own image tower with the text student: on COCO it keeps 91 and 96%, so in-domain the compression is cheap; on Flickr30k it keeps 67 and 66%, "
                         "so under transfer it is expensive. Second, the MobileNetV3-S image student with CLIP's text tower, from before. Third, both small: 19.6M parameters in total against 151.3M, "
                         "7.7 times smaller, keeping 41 and 53% of CLIP on COCO but only 20 and 23% on Flickr30k. The losses compound. Single seed. The larger 70K-image image student was "
                         "started and stopped, so it is not here."))
    cats = ['CLIP image + text student', 'MobileNetV3-S + CLIP text', 'MobileNetV3-S + text student']
    bar_chart(s, LM, 1.55, 6.0, 3.65, cats, [('image-to-text', [91, 58, 41]), ('text-to-image', [96, 67, 53])], [TEAL, AMBER], vmin=0, vmax=110, unit=20,
              ytitle='% of CLIP R@1 retained', title='COCO (in-domain)', size=11, label_size=10, gap=60, name='small_coco')
    bar_chart(s, 6.85, 1.55, 6.0, 3.65, cats, [('image-to-text', [67, 35, 20]), ('text-to-image', [66, 36, 23])], [TEAL, AMBER], vmin=0, vmax=110, unit=20,
              ytitle=None, title='Flickr30k (transfer)', size=11, label_size=10, gap=60, name='small_flickr')
    rows = [['Total parameters', 'CLIP / CLIP', 'CLIP img + text student', 'MobileNetV3-S + CLIP text', 'MobileNetV3-S + text student'],
            ['Two-tower model', '151.3M', '105.4M', '65.5M', '19.6M (7.7x smaller)']]
    table(s, LM, 5.25, [2.1, 1.9, 2.7, 2.7, 2.73], rows, size=12, min_h=0.4, aligns=['l', 'c', 'c', 'c', 'c'], name='small_params')
    takeaway(s, 'A 19.6M-parameter two-tower model exists, but under transfer the losses compound: 20% / 23% of CLIP on Flickr30k. Single seed.', y=6.15, h=0.8,
             label='HONEST READING')


# =====================================================================  WRAP-UP
def s_holds():
    s = new_slide(prs, 'What holds up and what does not', 'Assessment', 'R',
                  notes=("Left: claims I am comfortable defending. Right: claims I would not make and why. Pause here and give the guide a moment: the assessment is mine, but I want your "
                         "judgement on whether the in-domain distillation result plus two honest negative results is a sufficient thesis story."))
    left = ['No reliable gain from graphs: 3 setups, 10 seeds, 4 controls (stop at 5K by pre-set rule)', 'In-domain distillation: EfficientNet-B0 keeps 75% / 88% of CLIP R@1 (15x fewer parameters)',
            'The contrastive loss against CLIP\'s text vectors is the part that matters', 'Cascade: 99% of CLIP COCO t2i with 3% of the FLOPs (best case)',
            'A 19.6M-parameter two-tower model exists']
    right = ['"Graphs can never help" (only: no gain in this setup)', '"The students replace CLIP" (34\u201355% on Flickr30k)', '"We beat TinyCLIP" (it is better, and zero-shot)',
             '"The cascade beats CLIP" or saves anything for i2t', '"The small text tower is a general replacement" (it loses a lot under transfer)']
    for i, (head, items, col, fillc) in enumerate([('WHAT HOLDS UP', left, TEAL, TEAL_L), ('WHAT I WOULD NOT CLAIM', right, CORAL, CORAL_L)]):
        x = LM + i * 6.2
        card(s, x, 1.65, 5.93, 5.2, fill=fillc, line=col, line_w=1.25)
        tb(s, x + 0.2, 1.75, 5.5, 0.4, [{'t': head, 'size': 13, 'bold': True, 'color': col}], name=f'hold_h{i}')
        tb(s, x + 0.2, 2.25, 5.55, 4.5, bl(items, size=14, after=10), name=f'hold_i{i}')


def s_limits():
    s = new_slide(prs, 'Limitations', 'Assessment', 'R',
                  notes=("Read these plainly. One training dataset and one teacher. Some ablations have one seed, and the text-student results have one seed. Scaling and variety were MobileNetV3-S only. "
                         "TinyCLIP is a single zero-shot reference. My COCO splits are my own random 1K splits, not the Karpathy 5-fold. Latency is one laptop. And the graph test covers one "
                         "late-fusion design."))
    items = ['One training dataset (COCO), one teacher (CLIP ViT-B/32), 20K training images', 'Flickr30k transfer is weak and only partly explained',
             'Single seed: cos-only ablation and all text-student / small-model results', 'Scaling and variety experiments: MobileNetV3-S only; no COCO-only 40K control',
             'TinyCLIP reference: one zero-shot model, different data and text tower; latency measured with PyTorch only', 'COCO splits are my own random 1K splits, not the Karpathy 5-fold; Flickr30k is a single 1K gallery',
             'Latency from one laptop; ONNX vs PyTorch CPU difference must be stated', 'Graph test covers one late-fusion design; other designs untested']
    tb(s, LM, 1.65, CW, 5.2, bl(items, size=15, after=10), name='limits')


def s_next():
    s = new_slide(prs, 'Possible next steps', 'Assessment', 'R',
                  notes=("These are options, not commitments. I would put the first two first because they address the biggest open issue, transfer, directly: text-only distillation on millions of "
                         "captions needs no images and is cheap; finishing the 70K-image run with several seeds tests whether more web data closes the gap. The others strengthen the claims."))
    rows = [['Option', 'What it would test', 'Cost'],
            ['Distil the text tower on millions of captions (text only)', 'Is the text student\'s transfer loss just a data-variety problem?', 'Low: no images needed'],
            ['Finish the COCO 20K + CC3M 50K image-student run, several seeds', 'Does more web data close the Flickr30k gap?', 'About 1 hour per run'],
            ['Add a COCO-only larger-data control', 'Separate "variety" from "more data and steps"', 'Needs more COCO images'],
            ['Try another teacher or dataset', 'Does the in-domain pattern generalise?', 'Medium'],
            ['Measure real end-to-end cascade latency with caching', 'Replace the best-case cost model with measurements', 'Low']]
    table(s, LM, 1.65, [4.6, 5.0, 2.53], rows, size=13, min_h=0.62, name='next_table')


def s_questions():
    s = new_slide(prs, 'Open points for your feedback', 'Assessment', 'R',
                  notes=("This is the only place I ask questions; the rest of the talk is explanation. Take your time here. The questions are about thesis framing, the next experiment, and "
                         "whether the evidence is enough. Note the answers; they decide whether I finish the 70K run, do the text-only distillation, or move to writing."))
    qs = ['Framing: is "a negative graph result plus honest in-domain distillation" a sufficient thesis story, or do I need a new method?',
          'Graphs: is stopping at 5K by my own rule defensible, or should I try a different way of injecting structure (not late fusion)?',
          'Transfer: which first: more varied data, a different teacher or dataset, or domain adaptation?',
          'Baselines: is TinyCLIP the right reference, or should I compare with other efficient models?',
          'Text tower: should I distil it on millions of captions (text only) before claiming a fully small model?',
          'Cascade: is the best-case cost model acceptable, or do you want end-to-end measured latency with caching?',
          'Scale: finish the 70K-image run with several seeds now, or move to write-up?']
    tb(s, LM, 1.6, CW, 5.3, [{'t': q, 'bullet': 'num', 'size': 15, 'after': 11} for q in qs], fill=AMBER_L, line=AMBER, line_w=1.25, radius=0.04, inset=(0.25, 0.18), name='questions')


# =====================================================================  APPENDIX
def s_appx_a():
    s = new_slide(prs, 'Appendix A: graph result tables', 'Appendix', 'X',
                  notes="Backup: the exact Part A numbers, i2t R@1 mean +- std over 10 seeds.")
    rows = [['Condition', 'Caption graphs, CLIP', 'VG graphs, CLIP', 'VG, MobileNetV3-S', 'VG, EfficientNet-B0'],
            ['zero-shot CLIP', '52.44 \u00b1 1.39', '52.00 \u00b1 1.28', '\u2013', '\u2013'],
            ['baseline_head', '50.23 \u00b1 1.43', '49.59 \u00b1 1.64', '17.18 \u00b1 1.22', '20.33 \u00b1 0.86'],
            ['baseline_mlp', '48.96 \u00b1 1.40', '48.68 \u00b1 1.65', '17.08 \u00b1 1.34', '20.41 \u00b1 1.02'],
            ['graph_random', '49.86 \u00b1 1.88', '49.14 \u00b1 1.57', '17.12 \u00b1 1.43', '20.28 \u00b1 1.14'],
            ['graph_flat', '48.99 \u00b1 2.06', '48.45 \u00b1 1.41', '17.36 \u00b1 1.02', '20.12 \u00b1 1.05'],
            ['graph_retrieved', '49.61 \u00b1 2.04', '48.95 \u00b1 1.28', '17.20 \u00b1 1.47', '20.40 \u00b1 1.12'],
            ['graph_oracle', '\u2013', '49.31 \u00b1 1.47', '17.94 \u00b1 0.95', '20.03 \u00b1 0.84']]
    table(s, LM, 1.65, [2.6, 2.4, 2.4, 2.35, 2.38], rows, size=13, min_h=0.52, aligns=['l', 'c', 'c', 'c', 'c'], fills={6: TEAL_L}, name='appx_graph')


def s_appx_b():
    s = new_slide(prs, 'Appendix B: protocols and definitions', 'Appendix', 'X',
                  notes="Backup slide with definitions, in case of questions about how numbers were produced.")
    left = ['Train: 20K COCO train2014 images (1K held out to choose the epoch); teacher embeddings cached once', 'Test: 5,000 COCO val2014 images never used in training, 10 random 1,000-image sets',
            'Flickr30k: Karpathy test, 1,000 images x 5 captions, one gallery', 'Graph tests: 5,000 images, 10 seeds, 30 epochs, split 3600 / 400 / 1000 per seed']
    right = ['R@K: share of queries whose correct item is in the top K', '1-caption: first caption only. 5-caption: i2t hit if any of 5 captions is in the top K',
             'Retained = student R@1 / CLIP R@1 on the same protocol', 'Cascade cost = N x student FLOPs + K x CLIP FLOPs, nothing precomputed',
             'Efficiency: image tower only; ONNX Runtime CPU batch 1; MPS batch 32; one laptop']
    for i, (head, items) in enumerate([('Data and splits', left), ('Metrics', right)]):
        x = LM + i * 6.2
        card(s, x, 1.65, 5.93, 5.2, fill=GREY_L)
        tb(s, x + 0.2, 1.78, 5.5, 0.45, [{'t': head, 'size': 20, 'bold': True, 'color': INK}], name=f'bhead{i}')
        tb(s, x + 0.2, 2.35, 5.55, 4.4, bl(items, size=15, after=12), name=f'bitems{i}')


def s_appx_c():
    s = new_slide(prs, 'Appendix C: numbers cheat sheet', 'Appendix', 'X',
                  notes="Backup slide: the numbers most likely to be asked about.")
    rows = [['Quantity', 'Value'],
            ['CLIP ViT-B/32', 'Image tower 87.8M, text tower 63.4M, total 151.3M; 8.73 GFLOPs per image'],
            ['Students (image tower)', 'EfficientNet-B0 5.84M / 0.77 GFLOPs; MobileNetV3-S 2.04M / 0.11 GFLOPs'],
            ['COCO 5-caption retention', 'EfficientNet-B0 75% / 88%; MobileNetV3-S 59% / 66%; TinyCLIP 86% / 85%'],
            ['Flickr30k retention', 'EfficientNet-B0 48% / 55%; MobileNetV3-S 34% / 36%; TinyCLIP 79% / 72%'],
            ['Variety / scaling (MobileNetV3-S, Flickr)', '5K 22/26; 10K 27/32; 20K 34/36; COCO 20K + CC3M 20K 38/39'],
            ['Cascade (MobileNetV3-S, K = 20, COCO)', 'R@1 48.3 vs 48.8; 287 vs 8,725 GFLOPs (0.03x)'],
            ['Small text model', 'Text student 17.54M; two-tower total 19.6M vs 151.3M (7.7x); COCO 41/53%, Flickr 20/23%']]
    table(s, LM, 1.65, [4.1, 8.03], rows, size=13, min_h=0.55, name='appx_numbers')


def s_appx_d():
    s = new_slide(prs, 'Appendix D: files and reproducibility', 'Appendix', 'X', notes="Backup slide. All numbers in this deck trace to these files.")
    rows = [['What', 'Where'],
            ['Authoritative summary', 'FINAL_RESULTS.md (text-tower results: SMALL_MODEL_TABLE.md and the study guide PDF)'],
            ['Distillation, stress-test and cascade tables', 'phase_1_5k_poc/results/distill/*_TABLE*.md, RESULTS_TABLES.md'],
            ['Graph test results', 'phase_1_5k_poc/results/graph_test_5k.json, graph_test_vg_5k.json, graph_test_weak_backbones_5k.json'],
            ['Scripts', 'phase_1_5k_poc/scripts/: 11, 13, 16 graphs; 18\u201319 distillation; 23\u201328 stress tests; 29\u201331 cascade; 33\u201334 text student'],
            ['Detailed explanation', 'MTP_Study_Guide.pdf (for my own understanding)'],
            ['This deck', 'deck/build_presentation.py (regenerates the .pptx)']]
    table(s, LM, 1.65, [3.6, 8.53], rows, size=13, min_h=0.55, name='appx_files')


for fn in [s_title, s_story, s_agenda, s_background, s_metrics,
           s_a_question, s_a_graphs, s_a_model, s_a_controls, s_a_results, s_a_verdict,
           s_b_what, s_b_how, s_b_losses, s_b_ablation, s_b_main, s_b_cost,
           s_ref, s_flickr, s_scaling, s_variety, s_stress_sum,
           s_cascade, s_cascade_res, s_cascade_lim,
           s_text, s_small,
           s_holds, s_limits, s_next, s_questions,
           s_appx_a, s_appx_b, s_appx_c, s_appx_d]:
    fn()


def slide_by_title(t):
    for sl in prs.slides:
        if sl.shapes.title is not None and sl.shapes.title.text_frame.text == t:
            return sl
    raise KeyError(t)


agenda_slide = slide_by_title('Agenda: what I will walk you through')
for shp, target in AGENDA_ROWS:
    shp.click_action.target_slide = slide_by_title(target)
for pill in BACKLINKS:
    pill.click_action.target_slide = agenda_slide

prs.save(OUT)
print('saved', os.path.abspath(OUT), 'slides:', len(prs.slides))
msgs = run_checks()
print('\nCHECKS:', 'none' if not msgs else '')
for m in msgs:
    print(' -', m)
