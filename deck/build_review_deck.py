"""Build MTP_PhD_Guide_Review.pptx (deck for the PhD-guide review meeting).

Run:  python3 deck/build_review_deck.py
All numbers come from FINAL_RESULTS.md and phase_1_5k_poc/results/ (see appendix C of the deck).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from deck_lib import *   # noqa

OUT = os.path.join(os.path.dirname(__file__), '..', 'MTP_PhD_Guide_Review.pptx')
prs = new_presentation()


def B(text):
    return (text, True)


# =====================================================================  1. TITLE
def s_title():
    s = new_slide(prs, 'Graph Augmentation and Knowledge Distillation for Efficient Image\u2013Text Retrieval',
                  dark=True, footer=False, title_size=38, title_box=(0.9, 1.5, 10.8, 2.1),
                  notes=("Opening (about 1 minute). Say what this meeting is: a review for feedback, not a final defence. "
                         "The project began as 'can graphs improve CLIP retrieval?'. That answer was negative. I then "
                         "redirected to compressing CLIP's image tower, stress-tested the result, and found a clear "
                         "in-domain win and a clear transfer weakness. The deck shows all of it, including what did not work. "
                         "Fill in your name, guide, department and date on this slide before the meeting."))
    tb(s, 0.9, 0.85, 6, 0.4, [{'t': 'MTP PROGRESS REVIEW  \u00b7  FOR DISCUSSION AND FEEDBACK', 'size': 13, 'bold': True,
                              'color': TEAL_M}], name='kicker', check=False)
    tb(s, 0.9, 3.75, 10.8, 0.5, [{'t': 'What I tested, what worked, what did not, and where I need your advice',
                                  'size': 20, 'color': 'C9D6DC'}], name='subtitle')
    chips = [('Graph augmentation', 'No reliable gain over strong controls', CORAL),
             ('Distilling CLIP', 'Strong in-domain, weak transfer', TEAL_M),
             ('Cascade retrieval', 'Student shortlists, CLIP re-ranks', AMBER)]
    for i, (h1, h2, col) in enumerate(chips):
        x = 0.9 + i * 3.95
        card(s, x, 4.75, 3.75, 1.15, fill='22343F', line=col, line_w=1.5)
        tb(s, x + 0.1, 4.85, 3.55, 0.95,
           [{'t': h1, 'size': 16, 'bold': True, 'color': WHITE, 'after': 2},
            {'t': h2, 'size': 14, 'color': 'C9D6DC', 'after': 0}], name=f'chip{i}')
    tb(s, 0.9, 6.55, 10, 0.4, [{'t': '[Your name]  \u00b7  [Guide]  \u00b7  [Department]  \u00b7  [Date]', 'size': 14,
                                'color': '9FB3BD'}], name='byline')


# =====================================================================  2. SUMMARY
def s_summary():
    s = new_slide(prs, 'Summary: what I did and what I found', 'Overview', 'R',
                  notes=("Give the whole story in 90 seconds. Three findings: (1) graphs gave nothing over strong controls; "
                         "(2) a distilled EfficientNet-B0 keeps about 75-89% of CLIP's R@1 on COCO at 15x fewer parameters, "
                         "but only 34-55% on Flickr30k for the students; (3) a cascade (student shortlists, CLIP re-ranks) "
                         "recovers most of CLIP's text-to-image accuracy, under a best-case cost model. "
                         "Then say plainly that the box at the bottom lists what I want your judgement on."))
    cards = [('GRAPH AUGMENTATION', 'No gain', CORAL,
              'Retrieved graphs matched random-graph and no-graph controls, and even oracle graphs did not help. '
              '10 seeds, 3 setups. I stopped at 5K images by my own rule.'),
             ('DISTILLING CLIP', '75\u201389%', TEAL,
              "of CLIP's COCO R@1 kept by EfficientNet-B0, 15x smaller (range over both protocols and directions). "
              'On unseen Flickr30k the students keep only 34\u201355%.'),
             ('CASCADE', '99%', BLUE,
              "of CLIP's COCO text-to-image R@1 kept when MobileNetV3-S shortlists 20 images and CLIP re-ranks them: "
              '30x fewer FLOPs, about 10x less CPU time per query (best case).')]
    for i, (lab, big, col, txt) in enumerate(cards):
        x = LM + i * 4.12
        card(s, x, 1.65, 3.89, 3.0, fill=GREY_L)
        tb(s, x + 0.15, 1.75, 3.6, 0.3, [{'t': lab, 'size': 11, 'bold': True, 'color': MUTED}], name=f'cardlab{i}')
        tb(s, x + 0.15, 2.05, 3.6, 0.75, [{'t': big, 'size': 38, 'bold': True, 'color': col}], name=f'cardbig{i}')
        tb(s, x + 0.15, 2.85, 3.6, 1.75, [{'t': txt, 'size': 14}], name=f'cardtxt{i}')
    tb(s, LM, 4.85, CW, 1.6,
       [{'t': 'HOW THIS TALK RUNS', 'size': 11, 'bold': True, 'color': TEAL, 'after': 4},
        {'t': 'Each part shows what I did, what I found and what it means, with the limits stated on the slide',
         'bullet': True},
        {'t': 'The agenda on the next slide is clickable in slide-show mode; every slide has an Agenda button',
         'bullet': True},
        {'t': 'My open points for your feedback are collected on the last main slide', 'bullet': True}],
       fill=TEAL_L, line=TEAL, line_w=1.25, radius=0.06, inset=(0.2, 0.12), name='plan')


# =====================================================================  2b. AGENDA
AGENDA_ROWS = []


def s_agenda():
    s = new_slide(prs, 'Agenda: what I will walk you through', 'Overview', 'R', backlink=False,
                  notes=("Slide-show mode: click a row to jump to that part; the Agenda button at the top right of every "
                         "slide brings you back here. Walk through the parts in order. Part A is the graph idea and why it "
                         "ended. Part B is the distillation work. The stress tests explain what the distillation result "
                         "does and does not mean. The cascade is a practical use of the weak-but-fast student. The last row "
                         "collects my open points."))
    rows = [('Part A: Graph augmentation', 'What I tested, the controls, the result, and what it does and does not show',
             'Part A: how graphs were tested'),
            ("Part B: Distilling CLIP's image tower", 'Method, loss ablation, COCO results, and cost in FLOPs, time and size',
             "Part B: distilling CLIP's image tower"),
            ('Stress tests and diagnosis', 'TinyCLIP reference, Flickr30k transfer, data scaling, CC3M variety',
             'Against a published small CLIP (TinyCLIP-8M)'),
            ('Cascade retrieval', 'MobileNetV3-S shortlists, CLIP re-ranks: accuracy, FLOPs and time against CLIP alone',
             'Cascade: student shortlists, CLIP re-ranks'),
            ('Assessment and next steps', 'What holds up, limitations, possible next steps',
             'What holds up and what does not'),
            ('Open points for your feedback', 'All my open questions, collected in one place at the end',
             'Open points for your feedback')]
    for i, (h1, h2, target) in enumerate(rows):
        shp = tb(s, LM, 1.65 + i * 0.84, CW, 0.74,
                 [{'t': h1, 'size': 18, 'bold': True, 'color': INK, 'after': 0},
                  {'t': h2, 'size': 14, 'color': BODY, 'after': 0}],
                 fill=GREY_L, radius=0.12, inset=(0.25, 0.06), name=f'agenda{i}')
        AGENDA_ROWS.append((shp, target))
    tb(s, LM, 6.65, CW, 0.3, [{'t': 'Click a row in slide-show mode to jump to that part.', 'size': 11, 'color': MUTED}],
       name='agenda_hint', check=False)


# =====================================================================  3. PATH
def s_path():
    s = new_slide(prs, 'How the project evolved', 'Overview', 'R',
                  notes=("Walk left to right. The important point: every step was decided from the previous result. "
                         "The graph stage had an explicit stop rule (scale to 82K images only if 5K shows a real gain). "
                         "It did not, so I did not scale. The pivot to distillation was a response to that negative result, "
                         "not a plan from the start. Stress tests were added because my first results looked good and I "
                         "wanted to see whether they survived a standard protocol and a second dataset."))
    rqs = [('RQ1', 'Do retrieved graphs improve CLIP-style image\u2013text retrieval?'),
           ('RQ2', "Can a small image tower keep most of CLIP's retrieval quality?"),
           ('RQ3', 'Does that transfer to new data, and where is it practically useful?')]
    for i, (lab, txt) in enumerate(rqs):
        x = LM + i * 4.12
        card(s, x, 1.65, 3.89, 1.45, fill=WHITE, line=LINE, line_w=1.25)
        tb(s, x + 0.15, 1.72, 3.6, 1.35, [{'t': lab, 'size': 12, 'bold': True, 'color': TEAL, 'after': 2},
                                         {'t': txt, 'size': 15, 'color': INK}], name=f'rq{i}')
    tb(s, LM, 3.35, 6, 0.35, [{'t': 'PATH OF THE PROJECT', 'size': 11, 'bold': True, 'color': MUTED}], name='pathlab')
    steps = [('1  Test graphs', '5K COCO images with strong controls', SLATE),
             ('2  Negative result', 'No gain, so the 82K run was not done', CORAL),
             ('3  Pivot', "Distil CLIP's image tower into small CNNs", TEAL),
             ('4  Stress tests', '5-caption protocol, TinyCLIP, Flickr30k', TEAL),
             ('5  Diagnose and use', 'Data scaling, CC3M variety, cascade', BLUE)]
    bw, gap = 2.19, 0.295
    for i, (h1, h2, col) in enumerate(steps):
        x = LM + i * (bw + gap)
        card(s, x, 3.75, bw, 1.95, fill=GREY_L)
        tb(s, x + 0.08, 3.85, bw - 0.16, 1.8,
           [{'t': h1, 'size': 15, 'bold': True, 'color': col, 'after': 6},
            {'t': h2, 'size': 14, 'color': BODY}], name=f'step{i}')
        if i < 4:
            arrow(s, x + bw + 0.04, 4.72, x + bw + gap - 0.04, 4.72, color=MUTED, w=2.25)
    tb(s, LM, 5.95, CW, 0.8,
       [{'t': 'Stop rule set in advance: scale to 82K images only if the 5K result shows a real gain.',
         'size': 14, 'italic': True, 'color': MUTED}], name='stoprule')


# =====================================================================  4. GRAPH SETUP
def s_graph_setup():
    s = new_slide(prs, 'Part A: how graphs were tested', 'Part A  \u00b7  Graph augmentation', 'A',
                  notes=("Explain the controls, because the conclusion rests on them. Random graph: same extra parameters and "
                         "inputs but no meaning. Flat graph: retrieved information without structure. Baseline MLP: same "
                         "capacity with no graph. Oracle: the image's own scene graph, a privileged upper bound that is not a "
                         "valid method. The success rule: retrieved must beat the MLP and the random graph across seeds. "
                         "The fusion design is a residual MLP: z = z + MLP([image feature, graph vector]), with the last layer "
                         "zero-initialised so it starts identical to the baseline head. Whether this is a fair test of "
                         "'graph RAG' is listed among the open points at the end."))
    rows = [['Condition', 'What it tells us'],
            ['Zero-shot CLIP', 'Frozen CLIP, no training (reference)'],
            ['Baseline head', 'Trained head on frozen features, no graph'],
            ['Baseline MLP', 'Fusion MLP with no graph input (capacity control)'],
            ['Random graph', 'Fusion MLP fed random graphs (is it just extra input?)'],
            ['Flat graph', 'Mean retrieved caption embedding, no structure'],
            ['Retrieved graph', 'Top-5 retrieved graphs, node and edge message passing: the method'],
            ['Oracle graph', "The image's own scene graph: upper bound (Visual Genome only)"]]
    table(s, LM, 1.65, [2.2, 5.5], rows, size=13, min_h=0.46, name='conditions')
    tb(s, 8.6, 1.65, 4.13, 4.2,
       [{'t': 'Setup', 'size': 16, 'bold': True, 'color': INK, 'after': 6},
        {'t': 'Knowledge bases: COCO caption graphs; Visual Genome scene graphs (42,732 graphs)', 'bullet': True},
        {'t': 'Backbones: frozen CLIP ViT-B/32; weak CNNs MobileNetV3-S and EfficientNet-B0', 'bullet': True},
        {'t': 'Same 5,000 COCO val2014 images, 1,000-image test per seed, 10 seeds, paired tests', 'bullet': True},
        {'t': 'Success rule: retrieved must beat the MLP and random-graph controls', 'bullet': True}],
       name='graph_setup_text')
    takeaway(s, 'Success was defined in advance: the retrieved graph had to beat both the MLP and the random-graph controls across seeds.')


# =====================================================================  5. GRAPH RESULT
def s_graph_result():
    s = new_slide(prs, 'Graphs gave no gain over their controls', 'Part A  \u00b7  Graph augmentation', 'A',
                  notes=("Left: COCO-caption knowledge base with frozen CLIP, R@1 on 5K images, mean over 10 seeds. The "
                         "retrieved graph (49.6 / 50.7) is within about one point of the random graph (49.9 / 51.2), the "
                         "flat graph and the no-graph head. The axis starts at zero on purpose: the differences are tiny. "
                         "Right: paired differences. Retrieved beats the baseline head in only 1 of 10 seeds on COCO i2t R@1. "
                         "Visual Genome gives the same picture, and oracle graphs (perfect information) help by at most "
                         "+0.86 on MobileNetV3-S and hurt EfficientNet-B0 (-0.38). Training the head alone moves R@1 by "
                         "about 2 points, more than any graph effect. Honest wording: no gain in this setup, not 'graphs "
                         "never help'."))
    cats = ['Zero-shot', 'Baseline head', 'Baseline MLP', 'Random graph', 'Flat graph', 'Retrieved graph']
    bar_chart(s, LM, 1.65, 7.45, 4.25, cats,
              [('Image to text R@1', [52.4, 50.2, 49.0, 49.9, 49.0, 49.6]),
               ('Text to image R@1', [48.8, 50.5, 50.4, 51.2, 50.4, 50.7])],
              [TEAL, BLUE], vmin=0, vmax=70, unit=10, ytitle='R@1 (%)',
              title='Frozen CLIP + COCO caption graphs, 5K images, 10 seeds', label_fmt='0.0', size=11, label_size=10,
              name='graph_chart')
    tb(s, 8.25, 1.6, 4.48, 0.35, [{'t': 'Retrieved minus control, R@1 points (i2t / t2i)', 'size': 13, 'bold': True,
                                   'color': INK}], name='diff_title')
    rows = [['Setup', 'vs baseline head', 'vs random graph'],
            ['CLIP + COCO KB', '\u22120.62 / +0.14', '\u22120.25 / \u22120.52'],
            ['CLIP + Visual Genome', '\u22120.64 / +0.40', '\u22120.19 / +0.33'],
            ['MobileNetV3-S', '+0.02 / +0.21', '+0.08 / \u22120.11'],
            ['EfficientNet-B0', '+0.07 / \u22120.15', '+0.12 / +0.14']]
    h = table(s, 8.25, 1.98, [1.62, 1.43, 1.43], rows, size=12, min_h=0.42, bold_cols=(0,), name='diff_table')
    tb(s, 8.25, 1.98 + h + 0.12, 4.48, 6.0 - (1.98 + h + 0.12) - 0.05,
       [{'t': 'Oracle vs MLP, i2t R@1: +0.63 (Visual Genome), +0.86 (MobileNetV3-S), \u22120.38 (EfficientNet-B0)',
         'bullet': True, 'size': 13},
        {'t': 'Training the head alone moves R@1 by about 2 points, more than any graph effect', 'bullet': True,
         'size': 13}], name='graph_bullets')
    takeaway(s, 'Retrieved graphs sit within about 1 point of the random and no-graph controls on every setup, so there is no reliable gain.')


# =====================================================================  6. GRAPH VERDICT
def s_graph_verdict():
    s = new_slide(prs, 'What the graph result does and does not show', 'Part A  \u00b7  Graph augmentation', 'A',
                  notes=("Be explicit about scope. What it shows: under this design, retrieved graphs add nothing measurable "
                         "over the controls, on three backbones and two knowledge bases. Even oracle graphs do not help, so "
                         "the limit is not only retrieval quality. What it does not show: that graphs never help. Only one "
                         "fusion design was tried. I did not run at 82K scale because my own stop rule said not to. I did not "
                         "try graphs inside the distillation stage. An earlier experiment (Exp. 7) was dropped because its "
                         "fusion layer was never trained; it is excluded from all claims."))
    for i, (head, col, fill, items) in enumerate([
        ('What it shows', TEAL, TEAL_L,
         ['Under this design, retrieved graphs add nothing measurable over random-graph, flat and no-graph controls',
          'The same answer holds on three backbones and two knowledge bases (COCO captions, Visual Genome)',
          'Even oracle graphs do not help, so the limit is not retrieval quality alone']),
        ('What it does not show', CORAL, CORAL_L,
         ['That graphs never help: only one fusion design (residual MLP on a frozen backbone) was tried',
          'Anything at 82K scale: I stopped by my own rule instead of testing it',
          'Anything about using graphs inside the distillation stage: not tried'])]):
        x = LM + i * 6.2
        card(s, x, 1.65, 5.93, 4.2, fill=fill)
        tb(s, x + 0.2, 1.8, 5.5, 0.45, [{'t': head, 'size': 20, 'bold': True, 'color': col}], name=f'vhead{i}')
        tb(s, x + 0.2, 2.4, 5.55, 3.35, [{'t': t, 'bullet': True, 'size': 17, 'after': 14} for t in items],
           name=f'vitems{i}')
    takeaway(s, 'This is a negative result for this design. It is why the project moved to compressing CLIP instead of scaling graphs to 82K images.')


# =====================================================================  7. METHOD
def s_method():
    s = new_slide(prs, "Part B: distilling CLIP's image tower", 'Part B  \u00b7  Distillation', 'B',
                  notes=("Explain the diagram: the student replaces CLIP's image tower; CLIP's text tower stays frozen and "
                         "is shared, so only the image side changes. The teacher's image embeddings were computed once and "
                         "cached, which made training fast (my first prototype called CLIP in every batch and was too slow). "
                         "Three losses: cos matches the teacher's image embedding; con is a symmetric contrastive loss "
                         "against CLIP caption embeddings; sim matches the teacher's in-batch similarity distribution. "
                         "Training data are 20K COCO train2014 images. Test images are 5,000 val2014 images never used in "
                         "training. Whether freezing the text tower is acceptable is listed among the open points at the end."))
    # diagram
    def box(x, y, w, h, text, fill=GREY_L, line=None, col=INK, size=14, bold=True, dash=False):
        card(s, x, y, w, h, fill=fill, line=line, line_w=1.5, dash=dash)
        tb(s, x + 0.05, y, w - 0.1, h, [{'t': text, 'size': size, 'bold': bold, 'color': col, 'align': 'c'}],
           anchor='m', name='box:' + text[:18])
    box(0.6, 1.8, 1.3, 1.0, 'Image')
    box(2.3, 1.8, 2.9, 1.0, 'Student: pretrained CNN + MLP head (trained)', fill=TEAL_L, line=TEAL)
    box(5.6, 1.8, 2.0, 1.0, '512-d image embedding')
    box(2.3, 3.4, 5.3, 1.0, 'Teacher: CLIP image tower, embeddings cached once (training targets only)',
        fill=WHITE, line=SLATE, dash=True, bold=False, col=BODY)
    box(0.6, 5.0, 1.3, 0.85, 'Caption')
    box(2.3, 5.0, 2.9, 0.85, 'CLIP text tower (frozen)', fill=GREY_L, line=SLATE)
    box(5.6, 5.0, 2.0, 0.85, '512-d text embedding')
    arrow(s, 1.9, 2.3, 2.3, 2.3)
    arrow(s, 5.2, 2.3, 5.6, 2.3)
    arrow(s, 1.9, 5.425, 2.3, 5.425)
    arrow(s, 5.2, 5.425, 5.6, 5.425)
    arrow(s, 6.6, 3.4, 6.6, 2.8, color=SLATE, dash=True)      # teacher -> image embedding (losses)
    arrow(s, 6.6, 5.0, 6.6, 4.4, color=SLATE, dash=True)      # text embedding -> losses
    tb(s, 8.2, 1.65, 4.53, 4.2,
       [{'t': 'Three training losses', 'size': 16, 'bold': True, 'color': INK, 'after': 4},
        {'runs': [('cos: ', True), ("match the teacher's image embedding", False)], 'bullet': True},
        {'runs': [('con: ', True), ('contrastive loss against CLIP caption embeddings', False)], 'bullet': True},
        {'runs': [('sim: ', True), ("match the teacher's in-batch similarity (KL)", False)], 'bullet': True},
        {'t': 'Training and test', 'size': 16, 'bold': True, 'color': INK, 'after': 4},
        {'t': '20K COCO train2014 images; 1K held out to pick the epoch', 'bullet': True},
        {'t': 'AdamW, batch 128, 15 epochs; MobileNetV3-S 2.04M and EfficientNet-B0 5.84M parameters',
         'bullet': True},
        {'t': 'Test: 5,000 val2014 images, never used in training', 'bullet': True}],
       name='method_text')
    takeaway(s, "Only the image side changes: CLIP's text tower stays frozen and the teacher's embeddings are computed once and cached.")


# =====================================================================  8. LOSS ABLATION
def s_loss():
    s = new_slide(prs, 'Contrastive loss does most of the work', 'Part B  \u00b7  Distillation', 'B',
                  notes=("MobileNetV3-S, COCO val2014 5K, 1-caption protocol. Matching embeddings alone (cos) fits the teacher "
                         "best (cosine 0.84) but retrieves worst: 19.3 / 21.1. The contrastive term adds about 12 points. "
                         "Adding cos on top of con gives +1.2 / +0.7 points, consistent across 3 seeds and 6 metrics but "
                         "small. A con-only student is far from CLIP's image embeddings (cosine 0.30) and still retrieves "
                         "well, so the honest description is 'aligning a small image tower to CLIP's text space'. The sim loss "
                         "gives no gain on COCO (R@1 same within noise; R@5 slightly lower, 65.0 vs 65.6 i2t). On Flickr30k "
                         "it gives a small gain (+1.9 i2t R@1), tentative with 3 seeds. The cos-only run has a single seed."))
    bar_chart(s, LM, 1.65, 6.9, 3.95, ['cos only (1 seed)', 'con only', 'cos + con', 'cos + con + sim'],
              [('Image to text R@1', [19.3, 30.4, 31.6, 31.5]), ('Text to image R@1', [21.1, 31.3, 32.0, 32.2])],
              [TEAL, BLUE], vmin=0, vmax=40, unit=10, ytitle='R@1 (%)', label_fmt='0.0', size=12, name='loss_chart')
    tb(s, LM, 5.62, 6.9, 0.3, [{'t': 'MobileNetV3-S, COCO 5K, 1-caption protocol. 3 seeds except cos only.',
                                'size': 11, 'color': MUTED}], name='loss_foot', check=False)
    tb(s, 7.8, 1.65, 4.93, 4.2,
       [{'t': 'cos alone fits the teacher best (cosine 0.84) but retrieves worst', 'bullet': True},
        {'t': 'The contrastive term adds about 12 points of R@1', 'bullet': True},
        {'t': 'Adding cos on top of con: +1.2 / +0.7 points, consistent over 3 seeds', 'bullet': True},
        {'t': 'sim adds nothing on COCO; a small gain appears only under transfer (tentative)', 'bullet': True},
        {'t': "A con-only student is far from CLIP's image embeddings (cosine 0.30) yet retrieves well: it aligns to "
              "CLIP's text space instead of copying the image tower", 'bullet': True}],
       size=14, name='loss_text')
    takeaway(s, "The contrastive loss gives most of the gain; matching CLIP's image embeddings alone retrieves worst.")


# =====================================================================  9. MAIN RESULT
def s_main():
    s = new_slide(prs, 'EfficientNet-B0 keeps 77\u201389% of CLIP on COCO', 'Part B  \u00b7  Distillation', 'B',
                  notes=("1-caption protocol, 5,000 val2014 images in 10 random 1K splits, 3 seeds for the students. "
                         "EfficientNet-B0: 40.0 / 42.4 R@1 against CLIP's 51.9 / 47.9, so 77% and 89%. It matches CLIP at "
                         "t2i R@5 and R@10 (99% and 101%) but trails by 12 points at i2t R@1. MobileNetV3-S keeps 61% / 67%. "
                         "Say clearly that the student does not match CLIP at R@1. Seeds agree within 0.5 points. "
                         "Under the standard 5-caption protocol the retention is 75% / 88% for EfficientNet-B0 (slide 12)."))
    bar_chart(s, LM, 1.65, 7.1, 4.25, ['i2t R@1', 't2i R@1', 'i2t R@5', 't2i R@5'],
              [('CLIP ViT-B/32 (teacher)', [51.9, 47.9, 79.7, 76.4]),
               ('EfficientNet-B0 (5.84M)', [40.0, 42.4, 74.4, 75.9]),
               ('MobileNetV3-S (2.04M)', [31.5, 32.2, 65.0, 65.3])],
              [SLATE, TEAL, TEAL_M], vmin=0, vmax=100, unit=20, ytitle='Recall (%)', label_fmt='0.0', size=11,
              label_size=10, gap=50, title='COCO 5K, 1-caption protocol', name='main_chart')
    for i, (nm, big, sub, col) in enumerate([('EfficientNet-B0', '77% / 89%', 'of CLIP R@1 (i2t / t2i), 15x smaller', TEAL),
                                             ('MobileNetV3-S', '61% / 67%', 'of CLIP R@1 (i2t / t2i), 43x smaller', SLATE)]):
        y = 1.65 + i * 1.3
        card(s, 8.0, y, 4.73, 1.18, fill=GREY_L)
        tb(s, 8.12, y + 0.04, 4.5, 1.1, [{'t': nm, 'size': 12, 'bold': True, 'color': MUTED, 'after': 0},
                                         {'t': big, 'size': 26, 'bold': True, 'color': col, 'after': 0},
                                         {'t': sub, 'size': 13, 'color': BODY, 'after': 0}], name=f'tile{i}')
    tb(s, 8.0, 4.35, 4.73, 1.55,
       [{'t': 'Does not match CLIP at R@1: EfficientNet-B0 trails by 12 points at i2t R@1', 'bullet': True, 'size': 13},
        {'t': 'At t2i R@5 and R@10 it reaches 99% and 101% of CLIP', 'bullet': True, 'size': 13},
        {'t': 'Seeds agree within 0.5 points', 'bullet': True, 'size': 13}], name='main_bullets')
    takeaway(s, 'EfficientNet-B0 gets close to CLIP at text-to-image and at R@5, but still trails at R@1, so it is not a drop-in replacement.')


# =====================================================================  10. EFFICIENCY
def s_eff():
    s = new_slide(prs, 'Cost: 15\u201343x smaller, 2.7\u201313x faster on CPU', 'Part B  \u00b7  Distillation', 'B',
                  notes=("Per 224x224 image, image tower only; the text tower is unchanged and shared. Source: efficiency.json "
                         "and efficiency_onnx_cpu.json, one laptop. CPU column: students use ONNX Runtime (PyTorch's own CPU "
                         "backend is very slow for their depthwise convolutions: 409 ms for EfficientNet-B0 and 115 ms for "
                         "MobileNetV3-S at batch 1). CLIP uses ONNX Runtime at batch 1 (27.1 ms; PyTorch 29.9 ms) and PyTorch "
                         "at batch 32 (7.1 ms/img; ONNX Runtime 22.3 ms/img), i.e. its fastest CPU setup in each case. "
                         "Ratios in brackets are against CLIP. MobileNetV3-S: 79x fewer FLOPs, 13x faster at batch 1, about 5x "
                         "in batches. EfficientNet-B0: 11x fewer FLOPs but only 2.7x faster at batch 1 and 1.1-1.2x in batches "
                         "and on the GPU, so its main gain is size. FLOPs here count a multiply-add as 2 operations (8.73 for "
                         "CLIP); the graph scripts quote 4.4 for the same tower, which looks like the multiply-add count. "
                         "Ratios are unaffected. Nothing was measured on a phone or embedded device."))
    rows = [['Image tower (per image)', 'Params (size)', 'GFLOPs', 'CPU, batch 1', 'CPU, batch 32', 'GPU (MPS), batch 1',
             'GPU (MPS), batch 32'],
            ['CLIP ViT-B/32', '87.9M (351 MB)', '8.73', '27.1 ms', '7.1 ms', '11.2 ms', '4.28 ms'],
            ['EfficientNet-B0', '5.84M (23 MB)', '0.77 (11x less)', '9.9 ms (2.7x)', '5.9 ms (1.2x)', '10.5 ms (1.07x)',
             '3.94 ms (1.09x)'],
            ['MobileNetV3-S', '2.04M (8 MB)', '0.11 (79x less)', '2.1 ms (13x)', '1.3 ms (5.4x)', '8.2 ms (1.4x)',
             '0.88 ms (4.8x)']]
    table(s, LM, 1.65, [2.35, 1.75, 1.6, 1.5, 1.6, 1.68, 1.65], rows, size=13, min_h=0.6,
          aligns=['l', 'c', 'c', 'c', 'c', 'c', 'c'], name='eff_table')
    tb(s, LM, 4.2, 5.95, 1.7,
       [{'t': 'How to read it', 'size': 15, 'bold': True, 'color': INK, 'after': 4},
        {'t': 'MobileNetV3-S: 79x fewer FLOPs, 13x faster at batch 1 on CPU, about 5x in batches', 'bullet': True},
        {'t': 'EfficientNet-B0: mostly a size win; only 1.1\u20131.2x faster in batches and on the GPU', 'bullet': True}],
       name='eff_read')
    tb(s, 6.78, 4.2, 5.95, 1.7,
       [{'t': 'Caveats', 'size': 15, 'bold': True, 'color': INK, 'after': 4},
        {'t': 'Image tower only; one laptop, nothing measured on a phone', 'bullet': True},
        {'t': 'Each model in its fastest CPU setup (students: ONNX Runtime; PyTorch is slow for depthwise convolutions)',
         'bullet': True}],
       name='eff_caveats')
    takeaway(s, 'MobileNetV3-S is the clear cost winner; EfficientNet-B0 is mainly a size win.')

# =====================================================================  11. REFERENCE + 5-CAPTION
def s_reference():
    s = new_slide(prs, 'Against a published small CLIP (TinyCLIP-8M)', 'Part B  \u00b7  Stress test', 'B',
                  notes=("Standard 5-caption protocol on COCO: i2t is a hit if any of the 5 captions is in the top K of 5,000; "
                         "t2i uses 5,000 caption queries over 1,000 images. Same ordering and conclusions as the 1-caption "
                         "numbers. TinyCLIP-8M is a reference point, not a competitor: it is zero-shot, uses its own text tower "
                         "and was trained on 15M YFCC pairs, while my students were distilled in-domain from 20K COCO images, "
                         "so COCO favours them. TinyCLIP is ahead at i2t R@1 and slightly behind EfficientNet-B0 at t2i R@1. "
                         "The choice of baseline is listed among the open points at the end."))
    rows = [['Model', 'Image tower', 'GFLOPs', 'COCO R@1 (i2t / t2i)', '% of CLIP', 'Training data'],
            ['CLIP ViT-B/32 (teacher)', '87.9M', '8.73', '69.0 / 48.8', '100 / 100', 'OpenAI web pairs'],
            ['TinyCLIP ViT-8M/16', '8.28M', '3.18', '59.6 / 41.3', '86 / 85', '15M YFCC pairs, zero-shot'],
            ['EfficientNet-B0 student', '5.84M', '0.77', '51.7 / 43.0', '75 / 88', '20K COCO images'],
            ['MobileNetV3-S student', '2.04M', '0.11', '40.5 / 32.4', '59 / 66', '20K COCO images']]
    table(s, LM, 1.65, [3.0, 1.5, 1.2, 2.3, 1.4, 2.73], rows, size=14, min_h=0.55, aligns=['l', 'c', 'c', 'c', 'c', 'l'],
          name='ref_table')
    tb(s, LM, 4.6, CW, 1.3,
       [{'t': 'Standard 5-caption protocol gives the same ordering and conclusions as the 1-caption numbers',
         'bullet': True},
        {'t': "TinyCLIP uses its own text tower and 15M pairs; my students use CLIP's text tower and 20K COCO images",
         'bullet': True}],
       size=14, name='ref_text')
    takeaway(s, 'TinyCLIP is a reference point, not a competitor: it is zero-shot, so COCO favours my in-domain students.')


# =====================================================================  12. FLICKR30K
def s_flickr():
    s = new_slide(prs, 'Transfer to Flickr30k is the weak point', 'Part B  \u00b7  Stress test', 'B',
                  notes=("Students were trained on COCO only and never tuned on Flickr30k (Karpathy test, 1,000 images x 5 "
                         "captions, one gallery, so the spread is across seeds only). Retention is student R@1 divided by CLIP "
                         "R@1 on the same protocol. On COCO the students keep 59-88%; on Flickr30k they keep 34-55%. TinyCLIP "
                         "keeps 72-79% because it was trained on far more varied data. This is the main honest limitation of "
                         "the distillation result: it is not a general CLIP replacement."))
    cats = ['EfficientNet-B0', 'MobileNetV3-S', 'TinyCLIP-8M']
    bar_chart(s, LM, 1.65, 5.95, 3.65, cats,
              [('COCO (in-domain for students)', [75, 59, 86]), ('Flickr30k (unseen)', [48, 34, 79])],
              [TEAL, CORAL], vmin=0, vmax=100, unit=20, ytitle='% of CLIP R@1',
              title='Image to text', size=11, label_size=11, name='flickr_i2t')
    bar_chart(s, 6.78, 1.65, 5.95, 3.65, cats,
              [('COCO (in-domain for students)', [88, 66, 85]), ('Flickr30k (unseen)', [55, 36, 72])],
              [TEAL, CORAL], vmin=0, vmax=100, unit=20, ytitle='% of CLIP R@1',
              title='Text to image', size=11, label_size=11, name='flickr_t2i')
    tb(s, LM, 5.35, CW, 0.6,
       [{'t': 'Students keep 34\u201355% of CLIP on Flickr30k against 59\u201388% on COCO; zero-shot TinyCLIP keeps 72\u201379%. '
              'Students never saw Flickr30k; one 1,000-image gallery, 5 captions per image.', 'size': 14}],
       name='flickr_text')
    takeaway(s, 'Transfer is the main limitation: the students keep 34–55% of CLIP on Flickr30k against 59–88% on COCO.')


# =====================================================================  13. SCALING
def s_scaling():
    s = new_slide(prs, 'More COCO data raises both, the gap stays', 'Part B  \u00b7  Diagnosis', 'B',
                  notes=("I tested the obvious explanation for weak transfer (too little data) with a 5K / 10K / 20K scaling "
                         "run for MobileNetV3-S, 3 seeds each. Both curves still rise at 20K, so the students are data-limited. "
                         "But the gap between COCO and Flickr30k retention does not shrink: i2t 20 -> 23 -> 25 points, t2i "
                         "22 -> 26 -> 30. So more COCO data alone neither explains nor fixes the weak transfer. My earlier "
                         "guess that 'a small training set is likely the cause' was contradicted by this run and I corrected "
                         "it. Caveats: epochs fixed at 15 so fewer images also meant fewer steps (585 / 1170 / 2340); "
                         "MobileNetV3-S only; a 4x range only."))
    line_chart(s, LM, 1.65, 7.3, 4.25, ['5K images', '10K images', '20K images'],
               [('COCO, t2i', [48, 58, 66]), ('COCO, i2t', [42, 50, 59]),
                ('Flickr30k, t2i', [26, 32, 36]), ('Flickr30k, i2t', [22, 27, 34])],
               [TEAL, TEAL_M, CORAL, CORAL_M], ['a', 'b', 'a', 'b'], vmin=0, vmax=80, unit=20,
               ytitle='% of CLIP R@1', title='MobileNetV3-S, % of CLIP R@1 vs training images', size=11,
               label_size=11, name='scaling_chart')
    tb(s, 8.15, 1.65, 4.58, 4.25,
       [{'t': 'Both curves still rise at 20K: the students are data-limited', 'bullet': True},
        {'t': 'The COCO-to-Flickr30k gap does not shrink: i2t 20, 23, 25 points; t2i 22, 26, 30 points',
         'bullet': True},
        {'t': 'So more COCO data alone neither explains nor fixes weak transfer', 'bullet': True},
        {'t': 'Caveats: fixed 15 epochs, so fewer images also meant fewer steps; MobileNetV3-S only; 3 seeds; '
              'a 4x range', 'bullet': True, 'size': 13, 'color': MUTED}],
       size=14, name='scaling_text')
    takeaway(s, 'The students are data-limited, but more COCO data alone does not close the transfer gap.')


# =====================================================================  14. VARIETY
def s_variety():
    s = new_slide(prs, 'Web-style data helps transfer only modestly', 'Part B  \u00b7  Diagnosis', 'B',
                  notes=("Second explanation: lack of variety. I added Conceptual Captions (CC3M) images, one noisy caption "
                         "each. COCO 10K + CC3M 10K has the same images and steps as COCO 20K. It beats COCO 10K on Flickr30k "
                         "(32% vs 27% i2t retained, in all 3 seeds) but stays below COCO 20K (34%). The larger mix "
                         "(COCO 20K + CC3M 20K) reaches 38% / 39% with COCO unchanged, but has twice the images and twice the "
                         "optimiser steps, and no COCO-only 40K control exists (only about 28K COCO train images are "
                         "available locally), so variety is confounded with more data and training. Caveat: CC3M may simply "
                         "look more like Flickr30k. Students still keep well under half of CLIP; TinyCLIP keeps 79% / 72%."))
    bar_chart(s, LM, 1.65, 7.3, 4.25, ['COCO 10K', 'COCO 10K + CC3M 10K', 'COCO 20K', 'COCO 20K + CC3M 20K'],
              [('Image to text', [27, 32, 34, 38]), ('Text to image', [32, 34, 36, 39])],
              [TEAL, BLUE], vmin=0, vmax=60, unit=10, ytitle='% of CLIP R@1 on Flickr30k',
              title='MobileNetV3-S, transfer to Flickr30k', size=11, label_size=11, gap=60, name='variety_chart')
    tb(s, 8.15, 1.65, 4.58, 4.25,
       [{'t': '+10K CC3M beats COCO 10K on Flickr30k (32% vs 27% i2t) in all 3 seeds, but stays below COCO 20K',
         'bullet': True},
        {'t': 'COCO accuracy is essentially unchanged by adding web data', 'bullet': True},
        {'t': '20K + 20K reaches 38% / 39%, but has twice the images and steps and no COCO-only 40K control',
         'bullet': True},
        {'t': 'Still far below TinyCLIP (79% / 72%); CC3M may simply look like Flickr30k', 'bullet': True}],
       size=14, name='variety_text')
    takeaway(s, 'Web-style data helps transfer a little; it explains only part of the gap.')


# =====================================================================  15. CASCADE IDEA
def s_cascade():
    s = new_slide(prs, 'Cascade: student shortlists, CLIP re-ranks', 'Cascade retrieval', 'C',
                  notes=("This came from the observation that the students are weak at R@1 but strong at finding the right "
                         "image somewhere in the top K. For text-to-image search the student scores the whole gallery cheaply, "
                         "keeps the top K, and CLIP re-scores only those K images. No training is needed: saved students plus "
                         "the shared frozen CLIP text tower. On COCO a small K (20) is enough for MobileNetV3-S. On Flickr30k "
                         "the students never saw that data, so the shortlist misses more often and a larger K (50-100) is "
                         "needed. Note the 101% for EfficientNet-B0 on COCO is within noise, not 'better than CLIP'. "
                         "Sanity checks passed: K = 1000 reproduces CLIP exactly. Flickr30k charts use a single 1,000-image "
                         "gallery."))
    steps = ['Text query', 'Student scores all 1,000 images (cheap)', 'Keep the top K', 'CLIP re-scores only those K',
             'Final ranking']
    bw, gap = 2.1, 0.4075
    for i, t in enumerate(steps):
        x = LM + i * (bw + gap)
        card(s, x, 1.65, bw, 1.1, fill=TEAL_L if i in (1, 3) else GREY_L, line=TEAL if i in (1, 3) else None)
        tb(s, x + 0.04, 1.65, bw - 0.08, 1.1, [{'t': t, 'size': 14, 'bold': True, 'color': INK, 'align': 'c'}],
           anchor='m', name=f'cstep{i}')
        if i < 4:
            arrow(s, x + bw + 0.05, 2.2, x + bw + gap - 0.05, 2.2, w=2.25)
    ks = ['K=5', 'K=10', 'K=20', 'K=50', 'K=100']
    line_chart(s, LM, 3.0, 5.95, 3.85, ks,
               [('EfficientNet-B0', [101, 101, 101, 100, 100]), ('MobileNetV3-S', [93, 97, 99, 100, 100])],
               [TEAL, BLUE], ['a', 'b'], vmin=40, vmax=105, unit=10, ytitle='% of CLIP t2i R@1',
               title='COCO (axis starts at 40%)', size=11, label_size=11, name='casc_coco')
    line_chart(s, 6.78, 3.0, 5.95, 3.85, ks,
               [('EfficientNet-B0', [84, 90, 95, 98, 99]), ('MobileNetV3-S', [66, 78, 86, 95, 98])],
               [TEAL, BLUE], ['a', 'b'], vmin=40, vmax=105, unit=10, ytitle='% of CLIP t2i R@1',
               title='Flickr30k, unseen by students (axis starts at 40%)', size=11, label_size=11, name='casc_flickr')


# =====================================================================  16b. CASCADE FLOPS AND TIME
def s_cascade_flops():
    s = new_slide(prs, 'Cascade: 30x fewer FLOPs, 10x less time', 'Cascade retrieval', 'C',
                  notes=("This is the direct comparison with using CLIP alone, for one text query over a gallery of 1,000 COCO "
                         "images, nothing precomputed (best case). CLIP only must encode all 1,000 images: 1,000 x 8.73 = 8,725 "
                         "GFLOPs and 1,000 x 27.05 ms = 27.1 s on CPU at batch 1. The cascade runs MobileNetV3-S on all 1,000 "
                         "(1,000 x 0.112 GFLOPs, 1,000 x 2.06 ms) and then CLIP only on the top K. At K = 20 that is 287 GFLOPs "
                         "(30x less, 96.7% saved) and 2.6 s (10x less, 90% saved) for a COCO R@1 of 48.3 against CLIP's 48.8. "
                         "At K = 50: 548 GFLOPs (16x less), 3.4 s (8x less), R@1 48.6. FLOPs come from the cascade FLOPs "
                         "script; the times are computed from the batch-1 per-image medians, they are not an end-to-end "
                         "measurement. On Flickr30k the students never saw that data, so K = 20 keeps only 86% of CLIP's R@1 "
                         "and K = 50 keeps 95% (55.6 vs 58.8) at the K = 50 cost."))
    ks = ['CLIP only', 'K = 5', 'K = 10', 'K = 20', 'K = 50', 'K = 100']
    pc = [SLATE, TEAL, TEAL, TEAL, TEAL, TEAL]
    bar_chart(s, LM, 1.65, 5.95, 2.9, ks, [('GFLOPs per query', [8725, 156, 199, 287, 548, 985])], [TEAL],
              vmin=0, vmax=10000, unit=2500, fmt='#,##0', label_fmt='#,##0', title='Image-encoder GFLOPs per query',
              size=11, label_size=11, gap=40, point_colors=pc, legend=False, name='flops_chart')
    bar_chart(s, 6.78, 1.65, 5.95, 2.9, ks, [('Seconds per query', [27.1, 2.2, 2.3, 2.6, 3.4, 4.8])], [TEAL],
              vmin=0, vmax=30, unit=10, fmt='0', label_fmt='0.0', title='Image-encoder time per query (s, CPU)',
              size=11, label_size=11, gap=40, point_colors=pc, legend=False, name='time_chart')
    rows = [['MobileNetV3-S + CLIP, one text query, 1,000 images', 'GFLOPs', 'Time (CPU, batch 1)', 'COCO t2i R@1'],
            ['CLIP only', '8,725', '27.1 s', '48.8 (100%)'],
            ['Cascade, K = 20', '287 (30x less)', '2.6 s (10x less)', '48.3 (99%)'],
            ['Cascade, K = 50', '548 (16x less)', '3.4 s (8x less)', '48.6 (100%)']]
    table(s, LM, 4.65, [4.6, 2.5, 2.7, 2.33], rows, size=13, min_h=0.4, aligns=['l', 'c', 'c', 'c'], name='flops_table')
    tb(s, LM, 6.4, CW, 0.58,
       [{'t': 'Nothing precomputed (best case). Time is modelled from batch-1 CPU medians: 2.06 ms student, 27.05 ms CLIP. '
              'On Flickr30k, K = 50 keeps 95% of CLIP\u2019s R@1 (55.6 vs 58.8).', 'size': 12, 'color': MUTED}],
       name='flops_foot', check=False)


# =====================================================================  16c. CASCADE LIMITS
def s_cascade_limits():
    s = new_slide(prs, 'Cascade: limits and what it does not reduce', 'Cascade retrieval', 'C',
                  notes=("Left: the same cascade for both students and both datasets. EfficientNet-B0 costs 0.11x of CLIP-only "
                         "by FLOPs but 0.39x by measured latency at K = 20, so FLOPs overstate its saving; 101% on COCO is "
                         "within noise, not 'better than CLIP'. Below: where the saving does not exist. (1) Image-to-text: "
                         "CLIP must embed every query image. (2) If the gallery's CLIP embeddings are already stored, text-to-"
                         "image needs no image encoding at all. (3) Many queries on one gallery: indexing with the student and "
                         "CLIP-encoding K images per query is cheaper than CLIP-indexing everything only for the first "
                         "N x (8.73 - 0.11) / (K x 8.73) queries, which is about 49 queries at K = 20 and 20 at K = 50 "
                         "(about 46 and 18 for EfficientNet-B0); this is my calculation and assumes no cache hits. (4) With "
                         "batching on CPU (CLIP 7.1 ms/img, student 1.3 ms/img) the time saving is about 5x instead of 10x; "
                         "also my estimate. Right: the cascade needs both models loaded, so parameters and memory go up: "
                         "87.9M + 2.04M = 89.9M, or 87.9M + 5.84M = 93.7M. The realistic trade-off is indexing cost versus "
                         "per-query cost, which the best-case model conflates."))
    rows = [['Student', 'K', 'COCO R@1 (% of CLIP)', 'Flickr30k R@1 (% of CLIP)', 'GFLOPs vs CLIP', 'CPU latency vs CLIP'],
            ['MobileNetV3-S', '20', '48.3 (99)', '50.8 (86)', '0.03x', '0.10x'],
            ['MobileNetV3-S', '50', '48.6 (100)', '55.6 (95)', '0.06x', '0.13x'],
            ['EfficientNet-B0', '20', '49.0 (101)', '55.6 (95)', '0.11x', '0.39x'],
            ['EfficientNet-B0', '50', '48.8 (100)', '57.7 (98)', '0.14x', '0.42x']]
    table(s, LM, 1.65, [2.4, 0.8, 2.5, 2.7, 1.9, 1.83], rows, size=13, min_h=0.46,
          aligns=['l', 'c', 'c', 'c', 'c', 'c'], name='casc_table')
    card(s, LM, 4.2, 7.3, 2.65, fill=GREY_L)
    tb(s, LM + 0.15, 4.25, 7.0, 2.55,
       [{'t': 'Where the saving does not exist', 'size': 15, 'bold': True, 'color': INK, 'after': 4},
        {'t': 'Image-to-text: no saving, CLIP must encode every query image', 'bullet': True, 'size': 13, 'after': 4},
        {'t': 'CLIP embeddings of the gallery already stored: the student adds nothing for text-to-image',
         'bullet': True, 'size': 13, 'after': 4},
        {'t': 'Many queries on one gallery: beyond about 49 queries (K = 20) or 20 (K = 50), CLIP-indexing everything is '
              'cheaper (my calculation, no caching)', 'bullet': True, 'size': 13, 'after': 4},
        {'t': 'Batched CPU: about 5x less time instead of 10x (my estimate); EfficientNet-B0 is 0.39x by time, not 0.11x',
         'bullet': True, 'size': 13}],
       name='casc_limits')
    tb(s, 8.1, 4.17, 4.63, 0.42, [{'t': 'Parameters go up, not down', 'size': 15, 'bold': True, 'color': INK}],
       name='param_title')
    rows = [['Setup', 'Image-tower params', 'Size'],
            ['CLIP only', '87.9M', '351 MB'],
            ['MobileNetV3-S + CLIP', '89.9M (+2%)', '359 MB'],
            ['EfficientNet-B0 + CLIP', '93.7M (+7%)', '374 MB']]
    table(s, 8.1, 4.62, [2.1, 1.5, 1.03], rows, size=12, min_h=0.42, aligns=['l', 'c', 'c'], name='param_table')
    tb(s, 8.1, 6.4, 4.63, 0.45, [{'t': 'Both models must be loaded; the text tower is shared.', 'size': 12, 'color': MUTED}],
       name='param_note', check=False)

# =====================================================================  17. HOLDS / DOES NOT
def s_holds():
    s = new_slide(prs, 'What holds up and what does not', 'Assessment', 'R',
                  notes=("One honest slide. Left: claims backed by repeated runs and controls. Right: claims I should not make, "
                         "or only with care. If an examiner asks 'is this a general CLIP replacement?' the answer is no. "
                         "'Is it better than TinyCLIP?' No, TinyCLIP is a zero-shot reference with different data and text "
                         "tower. 'Do graphs help?' Not in this setup; I do not claim 'never'."))
    left = ['No gain from retrieved graphs in these setups: 3 backbones, 2 knowledge bases, 10 seeds, with controls',
            'Contrastive loss drives distillation; cos adds about 1 point',
            "EfficientNet-B0 keeps 75\u201389% of CLIP's COCO R@1 at 15x fewer parameters",
            'Students are data-limited: accuracy still rises at 20K images',
            "The cascade recovers 99% of CLIP's COCO text-to-image R@1 at K = 20 (best-case cost)"]
    right = ['A general CLIP replacement: students keep only 34\u201355% on Flickr30k',
             'Beating TinyCLIP: it is a zero-shot reference with different data and text tower',
             "'sim helps': no gain on COCO, a small tentative gain on Flickr30k only",
             "'The cascade beats CLIP': 101% is within noise",
             "'Graphs never help': only one fusion design was tested",
             'The cause of weak transfer: data scale and variety explain only part']
    for i, (head, col, fill, items) in enumerate([('Supported by the evidence', TEAL, TEAL_L, left),
                                                  ('Not supported, or be careful', CORAL, CORAL_L, right)]):
        x = LM + i * 6.2
        card(s, x, 1.65, 5.93, 5.2, fill=fill)
        tb(s, x + 0.2, 1.78, 5.5, 0.45, [{'t': head, 'size': 20, 'bold': True, 'color': col}], name=f'hhead{i}')
        tb(s, x + 0.2, 2.35, 5.55, 4.4, [{'t': t, 'bullet': True, 'size': 16, 'after': 12} for t in items],
           name=f'hitems{i}')


# =====================================================================  18. LIMITATIONS
def s_limits():
    s = new_slide(prs, 'Limitations and threats to validity', 'Assessment', 'R',
                  notes=("State these myself before anyone asks. Training side: one teacher, one dataset, 20K images; only the "
                         "cos-only ablation has a single seed; scaling and CC3M runs are MobileNetV3-S only with fixed epochs. "
                         "Evaluation side: my COCO splits are 10 random 1K splits, not the Karpathy 5-fold test, so numbers are "
                         "not directly comparable to published tables; Flickr30k is a single gallery; latency is one laptop; "
                         "TinyCLIP latency is PyTorch only; the cascade cost is a best case. Experiment 7 was dropped because "
                         "its fusion layer was never trained."))
    left = ['One teacher (CLIP ViT-B/32), one training set (COCO), 20K images',
            'cos-only ablation has a single seed; other runs have 3',
            'Scaling and CC3M runs: MobileNetV3-S only, fixed 15 epochs',
            'CC3M subset: 10\u201320K images, one noisy caption each',
            "Only the image tower is compressed"]
    right = ['COCO: 10 random 1K splits, not the Karpathy 5-fold test, so not comparable with published tables',
             'Flickr30k: one 1K gallery, spread across seeds only',
             'Latency: one laptop; TinyCLIP latency not measured with ONNX Runtime',
             'Cascade cost: best case and text-to-image only',
             'Graph conclusion limited to these knowledge bases and one fusion design; Experiment 7 was dropped as invalid']
    for i, (head, items) in enumerate([('Training and data', left), ('Evaluation and measurement', right)]):
        x = LM + i * 6.2
        card(s, x, 1.65, 5.93, 5.2, fill=GREY_L)
        tb(s, x + 0.2, 1.78, 5.5, 0.45, [{'t': head, 'size': 20, 'bold': True, 'color': INK}], name=f'lhead{i}')
        tb(s, x + 0.2, 2.35, 5.55, 4.4, [{'t': t, 'bullet': True, 'size': 16, 'after': 12} for t in items],
           name=f'litems{i}')


# =====================================================================  19. NEXT STEPS
def s_next():
    s = new_slide(prs, 'Possible next steps', 'Assessment', 'R',
                  notes=("Candidate next steps with rough relative effort (not measured times). Which one I pick depends on "
                         "the feedback: if weak transfer is the main problem, the first row; if the cascade is worth keeping, "
                         "the second; if the graph chapter needs to be stronger, the last. The open points are on the next "
                         "slide."))
    rows = [['Possible next step', 'Effort', 'What it would show'],
            ['Larger, more varied distillation data (CC12M-scale subset)', 'High: download and training',
             'Whether weak transfer is data-limited'],
            ['Cascade under a precomputed-index cost model', 'Low', 'Whether the cascade is useful at all'],
            ['More seeds and EfficientNet-B0 ablations', 'Medium', 'Tighter claims'],
            ['Compress the text tower; measure on a phone', 'High', 'A full on-device story'],
            ['Graph knowledge inside the distillation stage', 'High, risky', 'Whether the two halves can be connected']]
    table(s, LM, 1.65, [6.0, 2.6, 3.53], rows, size=16, min_h=0.78, bold_cols=(), aligns=['l', 'c', 'l'],
          name='next_table')


# =====================================================================  20. QUESTIONS
def s_questions():
    s = new_slide(prs, 'Open points for your feedback', 'Feedback', 'R',
                  notes=("This is the only place where I ask for guidance. I have grouped the open points by topic. The ones "
                         "that decide what I do next are the first transfer question and the first thesis question. Everything "
                         "else on these cards I can adapt to your advice."))
    cols = [
        ('Graph augmentation and distillation', [
            'Is a clean negative result enough for graphs, or should one more fusion design be tried first?',
            'Are a residual fusion MLP on a frozen backbone and these controls a fair test of graph RAG?',
            "Is freezing CLIP's text tower and caching teacher embeddings acceptable, or should the text tower be "
            'compressed too?',
            'Is the loss ablation new enough to report, or already known from CLIP-KD and TinyCLIP?']),
        ('Transfer and comparison', [
            'Is the weak Flickr30k transfer a limitation of the method, or expected for 20K images from one dataset?',
            'Which baseline would you accept for a TinyCLIP-style comparison, and should I fine-tune it on the same 20K '
            'images?',
            'What data would you use to test the transfer hypothesis properly (CC12M, a LAION subset)?']),
        ('Cascade, efficiency and thesis', [
            'Is a precomputed-index cost model the fairer comparison, and does it make the cascade pointless?',
            'Do you want on-device measurements before I claim an efficiency gain?',
            'How should the graph negative result be positioned: a chapter or a motivating experiment?',
            'Is a small-scale study of known ideas enough, or does the thesis need something more?'])]
    for i, (head, qs) in enumerate(cols):
        x = LM + i * 4.12
        card(s, x, 1.65, 3.89, 5.2, fill=AMBER_L, line=AMBER, line_w=1.25, radius=0.03)
        paras = [{'t': head, 'size': 16, 'bold': True, 'color': AMBER_D, 'after': 8}]
        paras += [{'t': q, 'bullet': True, 'size': 14, 'after': 10} for q in qs]
        tb(s, x + 0.12, 1.75, 3.65, 5.0, paras, name=f'qcol{i}')

# =====================================================================  APPENDIX
def s_appx_a():
    s = new_slide(prs, 'Appendix A: full 5-caption results', 'Appendix', 'X',
                  notes=("Backup slide. Source: RESULTS_TABLES.md, Tables 5 and 6. Students use CLIP's text tower; TinyCLIP uses "
                         "its own. Percentages in brackets are R@1 divided by CLIP R@1 on the same protocol. Standard deviations "
                         "across seeds are in the source file."))
    rows = [['Model (seeds)', 'COCO i2t R@1', 'COCO t2i R@1', 'Flickr30k i2t R@1', 'Flickr30k t2i R@1'],
            ['CLIP ViT-B/32 (teacher)', '69.0', '48.8', '78.8', '58.8'],
            ['TinyCLIP ViT-8M/16 (zero-shot)', '59.6 (86)', '41.3 (85)', '61.9 (79)', '42.6 (72)'],
            ['MobileNetV3-S, cos (1)', '25.1 (36)', '22.0 (45)', '16.2 (21)', '14.3 (24)'],
            ['MobileNetV3-S, con (3)', '39.6 (57)', '31.6 (65)', '25.1 (32)', '19.8 (34)'],
            ['MobileNetV3-S, cos+con (3)', '40.5 (59)', '32.4 (66)', '25.0 (32)', '20.6 (35)'],
            ['MobileNetV3-S, cos+con+sim (3)', '40.5 (59)', '32.4 (66)', '26.9 (34)', '21.4 (36)'],
            ['EfficientNet-B0, cos+con+sim (3)', '51.7 (75)', '43.0 (88)', '38.0 (48)', '32.6 (55)']]
    table(s, LM, 1.65, [4.1, 2.0, 2.0, 2.0, 2.03], rows, size=14, min_h=0.52, aligns=['l', 'c', 'c', 'c', 'c'],
          name='appx_a')
    tb(s, LM, 6.0, CW, 0.7, [{'t': 'R@1 (%), standard 5-caption protocol; brackets show % of CLIP R@1 on the same protocol. '
                                  'Source: RESULTS_TABLES.md, Tables 5 and 6.', 'size': 12, 'color': MUTED}],
       name='appx_a_foot')


def s_appx_b():
    s = new_slide(prs, 'Appendix B: protocols and definitions', 'Appendix', 'X',
                  notes="Backup slide with definitions, in case of questions about how numbers were produced.")
    left = ['Train: 20K COCO train2014 images (1K held out to choose the epoch); teacher embeddings cached once',
            'Test: 5,000 COCO val2014 images never used in training, split into 10 random 1,000-image sets (seeds 0\u20139)',
            'Flickr30k: Karpathy test, 1,000 images x 5 captions, one gallery',
            'Graph tests: same 5,000 images, 10 seeds, 30 epochs, paired comparisons']
    right = ['R@K: share of queries whose correct item is in the top K',
             '1-caption: first caption only. 5-caption (standard): i2t hit if any of 5 captions is in the top K of 5,000; '
             't2i uses 5,000 caption queries over 1,000 images',
             'Retained = student R@1 divided by CLIP R@1 on the same protocol',
             'Cascade cost = N x student FLOPs + K x CLIP FLOPs, nothing precomputed',
             'Efficiency: image tower only; ONNX Runtime CPU batch 1; MPS batch 32; one laptop']
    for i, (head, items) in enumerate([('Data and splits', left), ('Metrics', right)]):
        x = LM + i * 6.2
        card(s, x, 1.65, 5.93, 5.2, fill=GREY_L)
        tb(s, x + 0.2, 1.78, 5.5, 0.45, [{'t': head, 'size': 20, 'bold': True, 'color': INK}], name=f'bhead{i}')
        tb(s, x + 0.2, 2.35, 5.55, 4.4, [{'t': t, 'bullet': True, 'size': 15, 'after': 12} for t in items],
           name=f'bitems{i}')


def s_appx_c():
    s = new_slide(prs, 'Appendix C: files and reproducibility', 'Appendix', 'X',
                  notes="Backup slide. All numbers in this deck trace to these files.")
    rows = [['What', 'Where'],
            ['Authoritative summary', 'FINAL_RESULTS.md'],
            ['Summary for the guide', 'MTP_GUIDE_SUMMARY.md'],
            ['Distillation, stress-test and cascade tables', 'phase_1_5k_poc/results/distill/*_TABLE*.md, RESULTS_TABLES.md'],
            ['Graph test results', 'phase_1_5k_poc/results/graph_test_5k.json, graph_test_vg_5k.json, graph_test_weak_backbones_5k.json'],
            ['Scripts', 'phase_1_5k_poc/scripts/: 11, 13 graph tests; 19 distillation; 22 aggregation; 23\u201328 stress tests; 29\u201331 cascade'],
            ['Figures', 'phase_1_5k_poc/results/distill/fig_*.png'],
            ['This deck', 'deck/build_review_deck.py (regenerates the .pptx)']]
    table(s, LM, 1.65, [3.6, 8.53], rows, size=13, min_h=0.5, name='appx_c')


for fn in [s_title, s_summary, s_agenda, s_path, s_graph_setup, s_graph_result, s_graph_verdict, s_method, s_loss,
           s_main, s_eff, s_reference, s_flickr, s_scaling, s_variety, s_cascade, s_cascade_flops, s_cascade_limits,
           s_holds, s_limits, s_next, s_questions, s_appx_a, s_appx_b, s_appx_c]:
    fn()

# interactive links (work in slide-show mode)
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
