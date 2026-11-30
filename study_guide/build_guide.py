"""Build MTP_Study_Guide.pdf (a detailed self-study guide). Run: python3 study_guide/build_guide.py"""
from pathlib import Path

from pdf_lib import *   # noqa: F401,F403

ROOT = HERE.parent
FIG = HERE / 'figs'
DIST = ROOT / 'phase_1_5k_poc' / 'results' / 'distill'
OUT = ROOT / 'MTP_Study_Guide.pdf'
ALIGN_NUM = None


def cover(st):
    st += [sp(70), P('Study Guide', 'cover_s'), P('Graph augmentation and CLIP distillation for image-text retrieval', 'cover_t'),
           sp(6), P('Everything in the MTP explained in detail, for my own understanding: the two kinds of graph, every experiment, '
                    'what distillation is and how it was done, what each chart means, what the results do and do not show.', 'cover_s'),
           sp(18), P('Project: Master\'s thesis (MTP), Part A (graph augmentation) and Part B (CLIP distillation, stress tests, cascade, small text tower)', 'cover_s'),
           P('Hardware: Apple M1 Pro laptop (10 cores, 32 GB). Models: CLIP ViT-B/32 teacher; MobileNetV3-Small and EfficientNet-B0 students.', 'cover_s'),
           P('Status of numbers: every number comes from the saved result files in <font name="Mono">phase_1_5k_poc/results</font> or from '
             'runs described here. Where something is my own estimate or unfinished, it is labelled.', 'cover_s'),
           sp(20)]
    st += callout('How to read this guide', [
        'Part 0 is the five-minute version. Parts 1 to 6 explain everything in order (foundations, graphs, distillation, stress tests, cascade, small text tower). '
        'Part 7 compares every chart and graph type. Part 8 lists what you can and cannot claim. Part 9 prepares likely questions. '
        'Parts 10 to 12 are a numbers cheat sheet, a glossary and a file map.',
        'Honest framing used throughout: graphs = negative result; distillation = positive in-domain result; transfer to a second dataset = weak; '
        'small text tower = works in-domain, costs a lot under transfer.'], 'info')
    st.append(PageBreak())
    return st


def toc_page(st, entries):
    st.append(H1('Contents'))
    rows = []
    for lvl, text, page in entries:
        if text == 'Contents':
            continue
        style = S['toc1'] if lvl == 0 else S['toc2']
        rows.append([Paragraph(text, style), Paragraph(str(page), ParagraphStyle('tp', parent=style, alignment=2))])
    if rows:
        t = Table(rows, colWidths=[CW - 30, 30])
        t.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'BOTTOM'), ('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 0),
                               ('TOPPADDING', (0, 0), (-1, -1), 0.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 0.5)]))
        st.append(t)
    st.append(PageBreak())
    return st


# ============================================================================================ PART 0
def part0(st):
    st += [H1('Part 0. The whole project in five minutes'),
           P('<b>The question.</b> Image-text retrieval means finding the right caption for a photo (image-to-text, i2t) or the right photo for a '
             'caption (text-to-image, t2i). CLIP does this well but is big. The project asked: can retrieval be made better, and can it be made '
             'cheaper?'),
           fig(FIG / 'f01_roadmap.png', 'Figure 1. The project on one page. Part A asked whether graphs help; Part B asked whether CLIP can be shrunk.', 0.78),
           H2('What was done, in four sentences'),
           *N(['<b>Part A (graphs).</b> I added retrieved knowledge graphs to frozen CLIP features and compared the real method against '
               'controls (random graph, flat text, no graph, even each image\'s own graph). Across 3 benchmarks and 10 seeds, the real method '
               'never beat the controls. Result: no reliable gain, so the planned 82K-image run was not done.',
               '<b>Part B (distillation).</b> I trained a small image encoder (MobileNetV3-Small or EfficientNet-B0) to imitate CLIP\'s image '
               'encoder, using CLIP outputs saved once to disk. On COCO, EfficientNet-B0 keeps 75% / 88% of CLIP\'s R@1 with 15x fewer image-tower '
               'parameters; MobileNetV3-Small keeps 59% / 66% with 43x fewer.',
               '<b>Stress tests.</b> Under the standard 5-caption protocol the story holds. But on a second dataset (Flickr30k) the students keep '
               'only 34% to 55%, while the published TinyCLIP keeps 72% to 79%. More COCO data and added web data (CC3M) only partly closed the gap.',
               '<b>Extensions.</b> A cascade (student shortlists, CLIP re-ranks) recovers 99% of CLIP\'s COCO t2i accuracy at about 3% of the '
               'image-encoder FLOPs. Compressing the text tower too (63.4M to 17.5M parameters) gives a model of about 19.6M parameters in total '
               'but costs a lot of accuracy, especially on Flickr30k.']),
           H2('The five numbers to remember'),
           *table([['Claim', 'Number', 'Where it comes from'],
                   ['Graphs help?', 'No. Retrieved graph is within noise of random graph (e.g. 49.6 vs 49.9 i2t R@1)', 'Part A, 10 seeds, 3 benchmarks'],
                   ['Best student, COCO (5-caption)', 'EfficientNet-B0: 75% (i2t) / 88% (t2i) of CLIP R@1', 'Part B, 3 seeds'],
                   ['Smallest student, COCO', 'MobileNetV3-S: 59% / 66% of CLIP R@1, 13x faster on CPU at batch 1', 'Part B, 3 seeds'],
                   ['Transfer to Flickr30k', 'EfficientNet-B0 48% / 55%, MobileNetV3-S 34% / 36% (TinyCLIP 79% / 72%)', 'Part B, stress test'],
                   ['Cascade', 'MobileNetV3-S + CLIP re-rank of top 20: 99% of CLIP COCO t2i R@1 at 0.03x FLOPs', 'Part B, cascade']],
                  [0.22, 0.52, 0.26]),
           PageBreak()]
    return st


# ============================================================================================ PART 1
def part1(st):
    st += [H1('Part 1. Foundations you need before the results make sense'),
           H2('1.1 Image-text retrieval and the "two-tower" model'),
           P('A two-tower model has an <b>image tower</b> that turns a photo into a list of numbers (a vector) and a <b>text tower</b> that turns '
             'a caption into a vector of the same length. Training makes matching photo-caption pairs end up close together in this shared space. '
             'To retrieve, you compute similarities (dot products of normalised vectors, which equals cosine similarity) and rank.'),
           fig(FIG / 'f02_retrieval.png', 'Figure 2. How retrieval works. The correct pairs should lie on the diagonal of the score matrix.', 0.95),
           P('Everything in this project is built on CLIP ViT-B/32 (OpenAI). Its two towers have: <b>image tower 87.8M parameters</b> (a Vision '
             'Transformer with 32x32 patches, plus a projection), <b>text tower 63.4M parameters</b> (a 12-layer transformer), 512-dimensional '
             'vectors, and <b>151.3M parameters in total</b>. When I say "87.9M" for CLIP elsewhere, that is only the image tower; the whole model '
             'is 151.3M.'),
           H2('1.2 The metrics: R@K, i2t, t2i, and "retention"'),
           *table([['Term', 'Meaning', 'Example'],
                   ['i2t R@K', 'Given a photo, rank all captions. Hit if a correct caption is in the top K.', 'i2t R@1 = 52% means 52 in 100 photos get a correct caption ranked first'],
                   ['t2i R@K', 'Given a caption, rank all photos. Hit if the matching photo is in the top K.', 't2i R@5 = 76% means the right photo is in the top 5 for 76% of captions'],
                   ['Gallery of 1000', 'Each test uses 1000 images (and their captions). Chance level is 1 in 1000 = 0.1%.', 'This is why numbers like 17% are far above chance but far below CLIP'],
                   ['1-caption protocol', 'Each image is paired with its first caption only (used for Part A and the first Part B tables).', 'COCO CLIP: i2t 51.9, t2i 47.9'],
                   ['5-caption protocol', 'Each image has 5 captions (5000 per gallery). For i2t a hit counts if any of the 5 is in the top K.', 'COCO CLIP: i2t 69.0, t2i 48.8. The standard way to report COCO'],
                   ['Retention', 'Student R@1 divided by CLIP R@1 on the same protocol.', '40.5 / 69.0 = 59%']],
                  [0.17, 0.5, 0.33]),
           callout('Why i2t is higher than t2i for the 5-caption protocol', [
               'With 5 correct captions per image, i2t has five chances to be right (a hit if any one is in the top K). t2i has one correct image per '
               'caption. So 5-caption i2t numbers (e.g. 69.0) are not comparable to 1-caption i2t numbers (e.g. 51.9). Always say which protocol you mean.'], 'warn'),
           H2('1.3 The cost metrics'),
           *B(['<b>Parameters</b>: how many numbers the model stores. Model size in MB = parameters x 4 bytes (32-bit floats).',
               '<b>GFLOPs per image</b>: billions of floating-point operations to encode one image. I use the convention FLOPs = 2 x multiply-adds, so CLIP '
               'image tower = 8.73 GFLOPs. (Some early graph scripts quote 4.4, which is the multiply-add count; the two conventions differ by a factor of 2.)',
               '<b>Latency</b>: measured time. Reported at batch size 1 (one image at a time, like an interactive query) and batch 32 (throughput). On the '
               'CPU I report ONNX Runtime numbers, because PyTorch\'s own CPU backend is slow on the students\' depthwise convolutions (MobileNetV3-S takes '
               '115 ms and EfficientNet-B0 409 ms at batch 1 there, slower than CLIP). All timings are from one Apple laptop, not a phone.']),
           H2('1.4 The datasets and what each is used for'),
           *table([['Dataset', 'What it is', 'Role here'],
                   ['COCO (2014)', 'Photos of everyday scenes, 5 human captions each', 'Part A: 5K val2014 images for the graph tests. Part B: 20K train2014 images to train the students, 1K train2014 to choose the best epoch, 5K val2014 images (10 random 1K splits) to test'],
                   ['Visual Genome (VG)', 'Same kind of photos with human-annotated scene graphs (objects and relations)', 'Part A: a richer graph source; 42,732 scene graphs in the knowledge base'],
                   ['Flickr30k', 'Different photo collection (people doing things), 5 captions each', 'Part B: transfer test only. Karpathy test split, 1000 images x 5 captions. Never trained on'],
                   ['CC3M (Conceptual Captions)', 'Web images with noisy alt-text captions', 'Part B: added to training to test "more variety"; 1 caption per image'],
                   ['TinyCLIP-8M', 'A published small CLIP (not a dataset)', 'Reference model: image tower 8.28M params, text tower 15.2M, zero-shot']],
                  [0.2, 0.34, 0.46]),
           PageBreak()]
    return st


# ============================================================================================ PART 2
def part2(st):
    st += [H1('Part 2. Part A: do graphs help? (the negative result)'),
           H2('2.1 The idea and why it was reasonable'),
           P('A caption such as "a man riding a horse on a beach" contains structure: objects (man, horse, beach) and relations (man riding horse). '
             'The hope was that giving the model <b>retrieved knowledge graphs</b> (structured descriptions of similar images) would add semantic '
             'context that CLIP\'s single vector misses, in the spirit of retrieval-augmented generation (RAG). The plan was deliberately conservative: '
             'test at 5K images first, use strong controls, and only scale to 82K if a real positive signal appeared.'),
           H2('2.2 Which graphs were used (this answers "which graph")'),
           P('Two different graph sources were used. They are not interchangeable and should never be confused.'),
           fig(FIG / 'f03_graph_examples.png', 'Figure 3. The two graph sources. Left: a caption graph extracted by spaCy. Right: a Visual Genome scene graph.', 1.0),
           H3('Graph type 1: caption graphs (first experiment)'),
           *B(['Built by <font name="Mono">build_knowledge_base.py</font> from the first 5,000 unique COCO <b>train2014</b> captions. A spaCy parser '
               'extracts noun phrases as nodes and prepositional / dependency links as labelled edges.',
               'Each graph is also embedded with CLIP\'s text encoder, so graphs can be searched by cosine similarity to an image embedding.',
               'Weakness (important): measured on the stored file, graphs average <b>2.95 nodes and 0.38 edges</b>, and only <b>27.5%</b> have any edge. '
               'Most "graphs" are just a bag of 2-4 noun phrases. This is a weak test of "structure".',
               'No leakage: the knowledge base comes from train2014 captions; the evaluation images are val2014.']),
           H3('Graph type 2: Visual Genome scene graphs (second experiment, and the weak-backbone test)'),
           *B(['Built by <font name="Mono">12_build_vg_kb.py</font>. Each graph is a set of (subject, predicate, object) triples such as (shadow, of, zebra), '
               'up to 20 nodes and 20 triples. Only COCO images that also have a VG scene graph are used.',
               'Evaluation set: the first 5,000 COCO val2014 images that have a VG graph. Knowledge base: the scene graphs of every OTHER COCO-linked VG image '
               '(42,732 graphs). An evaluation image\'s own graph is never in the knowledge base.',
               'Much richer than caption graphs, but retrieved graphs describe other images, so they are only an approximate description of the query image.']),
           H3('Graph type 3 (a control, not a source): the oracle graph'),
           P('The <b>oracle</b> condition gives each evaluation image <i>its own</i> Visual Genome graph. That is privileged information a real system would not have, '
             'so it is not a valid method. It is an upper bound: if even the oracle does not help, then no retrieval method could make these graphs help.'),
           H2('2.3 How the graph model works'),
           fig(FIG / 'f04_graph_model.png', 'Figure 4. The graph-augmented model. Only the heads, the fusion MLP and the graph encoder are trained; CLIP is frozen.', 1.0),
           *B(['CLIP\'s image embedding <i>x</i> is used as a search key into the knowledge base: the 5 graphs with the highest cosine similarity are retrieved, '
               'with weights softmax(similarity / 0.05).',
               'A <b>graph encoder</b> (node MLP plus one round of message passing along edges; for Visual Genome it encodes full subject-predicate-object triples) '
               'turns the retrieved graphs into one 256-number graph vector <i>g</i>.',
               'A <b>fusion MLP</b> takes [x ; g] and its output is <i>added</i> to a linear projection of x. The last layer of the MLP starts at zero, so at the beginning '
               'the model behaves exactly like the no-graph baseline.',
               'Training: contrastive loss against the caption embedding, 30 epochs, learning rate 3e-4 (1e-3 for the weak-backbone test), batch 128, AdamW. Each of 10 seeds uses a new '
               '3600 / 400 / 1000 train / validation / test split of the 5,000 images, and the best epoch is picked on validation. Cost: about 0.5M to 1.9M trainable parameters.']),
           H2('2.4 The conditions and why each one exists (how they differ)'),
           P('The key scientific idea: a result only counts if the real method beats <i>every</i> control that could produce the same gain for a boring reason.'),
           fig(FIG / 'f05_conditions.png', 'Figure 5. The conditions. Colours: grey = references, blue = controls, teal = the real method, amber = privileged upper bound.', 1.0),
           *table([['Comparison', 'What a gain would mean', 'What a "no difference" means'],
                   ['retrieved vs baseline_head', 'Anything in the fusion / graph machinery helps', 'Extra machinery adds nothing'],
                   ['retrieved vs baseline_mlp', 'The graph input matters, not just the extra capacity', 'Graph input is not used in a useful way'],
                   ['retrieved vs graph_random', 'Retrieval of RELEVANT graphs matters (not just any extra input)', 'The model cannot tell relevant graphs from random ones'],
                   ['retrieved vs graph_flat', 'Graph STRUCTURE (nodes and edges) matters beyond retrieved text', 'Structure adds nothing over a plain text average'],
                   ['oracle vs baseline_mlp', 'Perfect graph information would help (so better retrieval might)', 'Even perfect graphs are not useful to this model']],
                  [0.27, 0.38, 0.35]),
           H2('2.5 The experiments and their results'),
           H3('Experiment A0: CLIP trained from scratch on 5K images (abandoned as a base)'),
           P('Training a CLIP-like model from scratch on 5K images for about 24.5 minutes reached only 0.10% top-1 and 1.10% top-5 (best validation 0.20%). '
             'This model was too weak to carry any claim about graphs, so all later graph tests use the pretrained, frozen CLIP ViT-B/32.'),
           H3('Experiment A1: frozen CLIP + caption graphs (5K COCO, 10 seeds)'),
           *table([['Condition', 'i2t R@1', 'i2t R@5', 't2i R@1'],
                   ['zero-shot CLIP (nothing trained)', '52.44 ± 1.39', '81.14', '48.84 ± 1.52'],
                   ['baseline_head', '50.23 ± 1.43', '80.76', '50.55 ± 1.10'],
                   ['baseline_mlp', '48.96 ± 1.40', '80.33', '50.45 ± 1.17'],
                   ['graph_random', '49.86 ± 1.88', '81.35', '51.21 ± 1.22'],
                   ['graph_flat', '48.99 ± 2.06', '81.19', '50.41 ± 1.27'],
                   ['<b>graph_retrieved</b>', '<b>49.61 ± 2.04</b>', '80.90', '<b>50.69 ± 1.66</b>']],
                  [0.46, 0.2, 0.14, 0.2], align=['l', 'c', 'c', 'c'], hl_rows={6: TEAL_L}),
           H3('Experiment A2: frozen CLIP + Visual Genome scene graphs (10 seeds)'),
           *table([['Condition', 'i2t R@1', 'i2t R@5', 't2i R@1'],
                   ['zero-shot CLIP', '52.00 ± 1.28', '79.80', '47.92 ± 0.97'],
                   ['baseline_head', '49.59 ± 1.64', '80.77', '48.26 ± 1.22'],
                   ['baseline_mlp', '48.68 ± 1.65', '80.16', '48.21 ± 1.28'],
                   ['graph_random', '49.14 ± 1.57', '80.54', '48.33 ± 1.31'],
                   ['graph_flat', '48.45 ± 1.41', '80.11', '48.79 ± 1.55'],
                   ['<b>graph_retrieved</b>', '<b>48.95 ± 1.28</b>', '80.45', '<b>48.66 ± 1.63</b>'],
                   ['graph_oracle (privileged)', '49.31 ± 1.47', '80.49', '48.36 ± 1.19']],
                  [0.46, 0.2, 0.14, 0.2], align=['l', 'c', 'c', 'c'], hl_rows={6: TEAL_L, 7: AMBER_L}),
           H3('Experiment A3: do graphs help a WEAK backbone? (frozen ImageNet MobileNetV3-S / EfficientNet-B0 + VG graphs)'),
           P('Idea: maybe CLIP is already so good that graphs add nothing, while a weak image encoder would benefit. The backbones here are frozen ImageNet models '
             'with a trained MLP head (no distillation), so their absolute R@1 is low (about 17% and 20%).'),
           *table([['Backbone / condition', 'i2t R@1', 't2i R@1'],
                   ['MobileNetV3-S baseline_head', '17.18 ± 1.22', '18.03'],
                   ['MobileNetV3-S baseline_mlp', '17.08 ± 1.34', '18.12'],
                   ['MobileNetV3-S graph_random', '17.12 ± 1.43', '18.35'],
                   ['MobileNetV3-S graph_flat', '17.36 ± 1.02', '18.45'],
                   ['<b>MobileNetV3-S graph_retrieved</b>', '<b>17.20 ± 1.47</b>', '<b>18.24</b>'],
                   ['MobileNetV3-S graph_retrieved_clip', '17.13 ± 1.64', '18.29'],
                   ['MobileNetV3-S graph_oracle', '17.94 ± 0.95', '18.50'],
                   ['EfficientNet-B0 baseline_head', '20.33 ± 0.86', '20.91'],
                   ['EfficientNet-B0 baseline_mlp', '20.41 ± 1.02', '20.46'],
                   ['EfficientNet-B0 graph_random', '20.28 ± 1.14', '20.62'],
                   ['EfficientNet-B0 graph_flat', '20.12 ± 1.05', '20.64'],
                   ['<b>EfficientNet-B0 graph_retrieved</b>', '<b>20.40 ± 1.12</b>', '<b>20.76</b>'],
                   ['EfficientNet-B0 graph_retrieved_clip', '20.35 ± 1.06', '20.57'],
                   ['EfficientNet-B0 graph_oracle', '20.03 ± 0.84', '20.99']],
                  [0.54, 0.24, 0.22], align=['l', 'c', 'c'], hl_rows={5: TEAL_L, 12: TEAL_L}),
           fig(FIG / 'f06_graph_results.png', 'Figure 6. Part A results. Panel A: CLIP + caption graphs. B: CLIP + Visual Genome graphs. C and D: weak backbones + VG graphs. '
               'Bars are mean i2t R@1 over 10 seeds; error bars are the standard deviation across seeds. Teal = real method; amber = oracle; salmon = controls.', 1.0),
           callout('How to read Figure 6', [
               'Look at the teal bar (graph_retrieved) and ask whether it is clearly higher than the blue and salmon bars next to it. In all four panels it is not: '
               'the differences between bars are well inside the error bars (the std across seeds is about 1 to 2 points, while differences are usually below 1). '
               'Panels A and B have a different y-range from C and D because the backbones differ: CLIP is about 49 to 52%, the frozen ImageNet backbones are about 17 to 20%.',
               'Notice also that the grey zero-shot bar (CLIP with nothing trained) is the highest in panels A and B for i2t. Training the small heads on 3,600 images '
               'lowered i2t R@1 by about 2 points and raised t2i R@1 by about 1 to 2 points (A: 48.84 to 50.55). The graph machinery does not change this.'], 'info'),
           H3('The paired comparisons (same seeds, same splits)'),
           *table([['Test', 'Mean difference in i2t R@1', 'Wins out of 10 seeds'],
                   ['A1: retrieved vs baseline_head', '-0.62', '1 / 10'],
                   ['A1: retrieved vs baseline_mlp', '+0.65', '8 / 10'],
                   ['A1: retrieved vs graph_random', '-0.25', '3 / 10'],
                   ['A1: retrieved vs graph_flat', '+0.62', '6 / 10'],
                   ['A2: retrieved vs baseline_head', '-0.64', '3 / 10'],
                   ['A2: retrieved vs baseline_mlp', '+0.27', '6 / 10'],
                   ['A2: retrieved vs graph_random', '-0.19', '5 / 10'],
                   ['A2: oracle vs baseline_mlp', '+0.63', '7 / 10'],
                   ['A3 MobileNetV3-S: retrieved vs baseline_mlp', '+0.12', '6 / 10'],
                   ['A3 MobileNetV3-S: oracle vs baseline_mlp', '+0.86', '7 / 10'],
                   ['A3 EfficientNet-B0: retrieved vs graph_random', '+0.12', '7 / 10'],
                   ['A3 EfficientNet-B0: oracle vs baseline_mlp', '-0.38', '3 / 10']],
                  [0.5, 0.28, 0.22], align=['l', 'c', 'c']),
           H2('2.6 What this means (and what it does not)'),
           *B(['<b>Supported:</b> in this setup (frozen CLIP or a frozen weak backbone, a 5K gallery-size test, these graph sources, this fusion design) retrieved graphs perform the same '
               'as random, flat and no-graph controls. No reliable gain appeared, so spending the 82K run was not justified.',
               '<b>Even the oracle barely helps:</b> +0.63 on CLIP + VG, +0.86 on MobileNetV3-S, and a drop (-0.38) on EfficientNet-B0. If a perfect graph gives under 1 point, '
               'better retrieval alone could not give a large gain with this model design.',
               '<b>Not supported:</b> "graphs can never help". The honest statement is "no gain in this setup". Possible reasons I have <i>not</i> tested: CLIP already encodes much of '
               'this semantics; caption graphs are very weak (few edges); training on 3,600 images is small; late fusion into a single vector may be the wrong place to inject structure.',
               'Retrieval itself does work somewhat: in the MobileNetV3-S weak-backbone test, the average cosine between the top-1 retrieved graph and the image\'s own graph was 0.78 with a learned ridge map, '
               '0.72 with CLIP image embeddings, versus 0.57 for a random graph. So fairly relevant graphs are found; they just do not add useful information.']),
           callout('Old documents to ignore', [
               'The early Week 1 and Week 2 documents (500 images, six "ablation" experiments with identical numbers, and "Experiment 7" with an untrained fusion layer) are marked '
               'superseded in the project. Do not quote their numbers (for example the "+0.85% improvement").'], 'bad'),
           PageBreak()]
    return st


# ============================================================================================ PART 3
def part3(st):
    st += [H1('Part 3. Part B: distillation (what it is and how it was done)'),
           H2('3.1 What distillation is, in plain language'),
           P('<b>Knowledge distillation</b> trains a small <b>student</b> network to behave like a big <b>teacher</b> network. The student does not learn from raw labels alone; '
             'it learns from the teacher\'s outputs, which carry richer information (for example, how similar the teacher thinks two things are). Analogy: instead of a student '
             'learning chess from the rules, they study the grandmaster\'s moves and try to reproduce them.'),
           P('Here the teacher is <b>CLIP ViT-B/32</b>, and the student replaces only CLIP\'s <b>image tower</b>. The goal is a small image encoder whose output vectors land in '
             'the same 512-dimensional space as CLIP\'s, so the unchanged CLIP text tower can still be used to rank captions against it.'),
           H3('Why only the image tower?'),
           *B(['In retrieval over a gallery, the image tower runs on every gallery image, while the text tower runs once per query. Images dominate the cost.',
               'Keeping the CLIP text tower frozen fixes the target space, so the student only needs to learn "map images into CLIP\'s space". It also makes cached teacher text embeddings reusable.',
               'Limitation: a fully small model also needs a small text tower. That was done later (Part 6).']),
           H2('3.2 The trick that made it practical: cache the teacher once'),
           P('The first prototype (script 17) ran CLIP on every training batch. It was far too slow and was only tested on 20 images. The redesign (script 18) runs CLIP <i>once</i> and '
             'saves everything the student needs to disk. After that, CLIP is never run during training.'),
           fig(FIG / 'f07_distillation.png', 'Figure 7. Distillation in this project. Step 1 runs once. Step 2 trains the student only on the saved outputs.', 1.0),
           *table([['Split', 'Images', 'What is cached', 'Used for'],
                   ['train', '20,000 COCO train2014', 'uint8 224x224 images; teacher image embedding (512); 5 caption embeddings (5 x 512)', 'Training the student'],
                   ['val', '1,000 other train2014', 'same', 'Choosing the best epoch (never test data)'],
                   ['eval', '5,000 COCO val2014', 'images; teacher image embedding; caption embedding', 'Final test, 10 random splits of 1,000 images']],
                  [0.1, 0.22, 0.45, 0.23]),
           P('The cache is stored outside the project folder (in <font name="Mono">~/mtp_cache</font>) because it is several GB. No val2014 image is ever used for training.'),
           H2('3.3 The students'),
           *table([['Student', 'Backbone', 'Feature size', 'Head', 'Total image-tower params'],
                   ['MobileNetV3-Small', 'ImageNet-pretrained, fine-tuned', '576', 'MLP 576 -> 1024 -> GELU -> 512, L2-normalised', '2.04M (8 MB)'],
                   ['EfficientNet-B0', 'ImageNet-pretrained, fine-tuned', '1280', 'MLP 1280 -> 1024 -> GELU -> 512, L2-normalised', '5.84M (23 MB)'],
                   ['CLIP ViT-B/32 (teacher image tower)', 'Vision Transformer', '768', 'projection to 512', '87.9M (351 MB)']],
                  [0.22, 0.2, 0.1, 0.3, 0.18]),
           P('The whole student (backbone and head) is trained, starting from ImageNet weights. Input images are 224x224 with random horizontal flips as the only augmentation.'),
           H2('3.4 The three losses'),
           fig(FIG / 'f08_losses.png', 'Figure 8. The three losses, drawn schematically. cos pulls the vector toward the teacher\'s; con teaches it to pick its own caption; sim copies the teacher\'s ranking shape.', 1.0),
           H3('cos: imitate the teacher image vector'),
           *code('L_cos = mean over batch of ( 1 - cosine( s , t_img ) )\n# s = student image vector, t_img = cached CLIP image vector (both length 1)'),
           P('Intuition: make the student\'s vector point in the same direction as CLIP\'s for the same photo.'),
           H3('con: align to the text vectors (contrastive, InfoNCE)'),
           *code('logits  = 100 * S @ T.T          # S = student vectors [B,512], T = CLIP caption vectors [B,512]\nL_con   = 0.5 * ( CE(logits, diagonal) + CE(logits.T, diagonal) )'),
           P('Intuition: inside a batch of 128 photos, each student vector must score its own caption higher than the 127 other captions, and vice versa. '
             'The 100 is CLIP\'s own temperature (logit scale). One of the 5 captions is chosen at random per photo each step. This loss is the one that directly trains retrieval.'),
           H3('sim: copy the teacher\'s similarity distribution'),
           *code('P = softmax(100 * t_img @ T.T)     # teacher: how CLIP spreads its scores over the captions\nQ = softmax(100 * s     @ T.T)     # student: the same for the student\nL_sim = 0.5 * ( KL(P || Q) over rows + KL over columns )'),
           P('Intuition: not just "pick the right caption" but "rank the wrong ones the way CLIP does". The total loss is cos + con + sim with equal weights (1, 1, 1). '
             'Any of the three can be switched off for the ablation.'),
           H2('3.5 Training recipe'),
           *table([['Setting', 'Value'],
                   ['Optimiser', 'AdamW, learning rate 5e-4, weight decay 0.01'],
                   ['Schedule', '100-step warm-up, then cosine decay; gradient clipping at 1.0'],
                   ['Batch size / epochs', '128 / 15 (156 steps per epoch, 2,340 steps in total for 20K images)'],
                   ['Model selection', 'Best epoch by R@1 sum on the 1K held-out train2014 validation set'],
                   ['Seeds', '3 per configuration (the cos-only ablation has 1)'],
                   ['Compute (Apple M1 Pro GPU)', 'MobileNetV3-S: about 305 images/s, so a 20K x 15-epoch run takes about 16 minutes. EfficientNet-B0: about 69 images/s, about 73 minutes']],
                  [0.3, 0.7]),
           H2('3.6 Main results (COCO, 1-caption protocol, 3 seeds)'),
           *table([['Model', 'i2t R@1', 't2i R@1', '% of CLIP R@1 (i2t, t2i)', 'Params', 'Size', 'CPU latency, batch 1'],
                   ['CLIP ViT-B/32 (teacher)', '51.9', '47.9', '100, 100', '87.9M', '351 MB', '27.1 ms'],
                   ['EfficientNet-B0', '40.0 ± 0.3', '42.4 ± 0.4', '77, 89', '5.84M', '23 MB', '9.9 ms'],
                   ['MobileNetV3-Small', '31.5 ± 0.2', '32.2 ± 0.3', '61, 67', '2.04M', '8 MB', '2.1 ms']],
                  [0.22, 0.12, 0.12, 0.17, 0.1, 0.09, 0.18], align=['l', 'c', 'c', 'c', 'c', 'c', 'c']),
           H3('Under the standard 5-caption protocol'),
           *table([['Model', 'i2t R@1', 'i2t R@5', 't2i R@1', 't2i R@5', '% of CLIP R@1'],
                   ['CLIP ViT-B/32 (teacher)', '69.0', '90.3', '48.8', '77.7', '100, 100'],
                   ['TinyCLIP-8M (reference)', '59.6', '85.3', '41.3', '72.3', '86, 85'],
                   ['EfficientNet-B0', '51.7 ± 0.5', '81.9 ± 0.1', '43.0 ± 0.1', '76.5 ± 0.3', '75, 88'],
                   ['MobileNetV3-S cos+con+sim', '40.5 ± 0.6', '72.1 ± 0.3', '32.4 ± 0.2', '65.8 ± 0.1', '59, 66'],
                   ['MobileNetV3-S cos+con', '40.5 ± 0.3', '71.6 ± 0.5', '32.4 ± 0.3', '66.1 ± 0.1', '59, 66'],
                   ['MobileNetV3-S con only', '39.6 ± 1.0', '70.4 ± 0.6', '31.6 ± 0.3', '65.0 ± 0.5', '57, 65'],
                   ['MobileNetV3-S cos only (1 seed)', '25.1', '55.2', '22.0', '52.2', '36, 45']],
                  [0.3, 0.14, 0.14, 0.14, 0.14, 0.14], align=['l', 'c', 'c', 'c', 'c', 'c']),
           fig(DIST / 'fig_loss_ablation.png', 'Figure 9 (saved plot). Loss ablation, 1-caption COCO test. Blue = image-to-text R@1, orange = text-to-image R@1; error bars = std over 3 seeds.', 0.95),
           callout('How to read Figure 9', [
               'Compare the bars left to right. CLIP (51.9 / 47.9) is the ceiling. MobileNetV3-S with only <b>cos</b> reaches just 19.3 / 21.1. Adding the contrastive loss (<b>con</b>) lifts it to '
               '30.4 / 31.3, and <b>cos+con</b> to 31.6 / 32.0. Adding <b>sim</b> changes nothing visible (31.5 / 32.2). The last pair is EfficientNet-B0 (40.0 / 42.4): a bigger backbone matters more '
               'than any loss choice. The different bars are different training recipes of the same small network; the last is a different network.'], 'info'),
           H3('What the loss ablation teaches'),
           *B(['<b>con is what makes retrieval work</b> (+12 points R@1 over cos alone). cos alone matches CLIP\'s image vectors best (cosine 0.84 to the teacher) yet retrieves worst: '
               'copying the image vector is not enough, the student must be aligned to the text space.',
               'A con-only student sits far from CLIP\'s image vectors (cosine 0.30) yet retrieves almost as well. So an accurate description is "align a small image tower to CLIP\'s text space"; '
               'image-vector imitation is a minor extra (+1.2 i2t R@1, +0.7 t2i R@1 on top of con, positive in all 3 seeds).',
               '<b>sim gives no gain</b> on COCO (R@1 identical within noise; R@5 about 0.6 lower). On Flickr30k it gave a small consistent gain, which is tentative with 3 seeds.',
               'Seed-to-seed variation is small (std below 0.7 points).']),
           fig(DIST / 'fig_learning_curves.png', 'Figure 10 (saved plot). Validation R@1 at each epoch for each recipe. X-axis = epoch, Y-axis = R@1 on the 1K held-out validation images.', 0.95),
           callout('How to read Figure 10', [
               'This shows training behaviour, not final results. The cos-only curve (blue) plateaus near 18 to 21%; the con-based curves rise together to about 31 to 32%; EfficientNet-B0 (purple) '
               'climbs to about 41 / 44%. All curves flatten by epoch 12 to 15, so 15 epochs is enough here, and none collapses, so training is stable. It differs from Figure 9 because it shows '
               'the validation set per epoch, whereas Figure 9 shows the final test.'], 'info'),
           H2('3.7 Efficiency: what the savings actually are'),
           *table([['Model', 'Params', 'Size fp32', 'GFLOPs/img', 'CPU ONNX, batch 1', 'CPU batch 32', 'MPS batch 32 (ms/img)'],
                   ['CLIP ViT-B/32 image tower', '87.9M', '351 MB', '8.73', '27.1 ms', '7.1 ms (PyTorch)', '4.28'],
                   ['EfficientNet-B0', '5.84M', '23 MB', '0.77', '9.9 ms (2.7x faster)', '5.9 ms', '3.94'],
                   ['MobileNetV3-Small', '2.04M', '8 MB', '0.11', '2.1 ms (13x faster)', '1.3 ms', '0.88']],
                  [0.22, 0.09, 0.1, 0.1, 0.17, 0.15, 0.17], align=['l', 'c', 'c', 'c', 'c', 'c', 'c']),
           *B(['<b>Exact reductions:</b> parameters 43x (MobileNetV3-S) and 15x (EfficientNet-B0); FLOPs 79x and 11x.',
               '<b>Latency depends on the setting.</b> EfficientNet-B0 is mainly a size win: only 2.7x faster on CPU at batch 1 and about 1.1 to 1.2x at batch 32 or on the GPU. MobileNetV3-S is 13x faster at '
               'CPU batch 1 but about 5x faster against CLIP\'s best batch-32 CPU number. Always quote the setting.',
               'All timing is from one laptop, not a phone.']),
           fig(DIST / 'fig_tradeoff.png', 'Figure 11 (saved plot). Accuracy versus cost. Y-axis = average of i2t and t2i R@1; X-axis (log) = model size in MB (left) or CPU latency in ms (right).', 0.95),
           callout('How to read Figure 11', [
               'Each dot is one model. Up and to the left is better (more accurate and cheaper). CLIP is top-right (best accuracy, highest cost); MobileNetV3-S is bottom-left (cheapest, lowest accuracy); '
               'EfficientNet-B0 sits in between and is the best compromise. The x-axis is logarithmic, so a small horizontal gap is a large factor. This chart differs from Figures 9 and 10 because it '
               'compares cost versus accuracy rather than comparing training recipes.'], 'info'),
           PageBreak()]
    return st


# ============================================================================================ PART 4
def part4(st):
    st += [H1('Part 4. Stress tests: do the results hold up?'),
           P('After the main result, I tested whether it survives harder questions. This part is where the honest picture comes from.'),
           H2('4.1 The 5-caption protocol'),
           P('Same 10 splits, but with all 5 captions per image (the way COCO is normally reported). The ordering of models and all ablation conclusions are unchanged; retention is 75% / 88% for '
             'EfficientNet-B0 and 59% / 66% for MobileNetV3-S. Caveat: my splits are 10 random 1K subsets, not the Karpathy 5-fold 1K test, so do not present the numbers as identical to published tables.'),
           H2('4.2 A published small CLIP as a reference (TinyCLIP-8M)'),
           P('TinyCLIP ViT-8M/16 has an image tower of 8.28M parameters (33 MB, 3.18 GFLOPs) and its own 15.2M-parameter text tower. It was trained on 15M YFCC image-text pairs and is evaluated here '
             '<b>zero-shot</b>, whereas my students were trained in-domain on 20K COCO images. On COCO 5-caption it keeps 86% / 85% of CLIP. It is better than EfficientNet-B0 at i2t R@1 (59.6 vs 51.7) and slightly '
             'worse at t2i R@1 (41.3 vs 43.0). That t2i advantage is an in-domain effect, not evidence of a better method. Its latency was only measured with PyTorch, so it is not comparable with the students\' ONNX CPU numbers.'),
           H2('4.3 Transfer to Flickr30k (the negative result)'),
           P('The students were trained only on COCO. Evaluating on Flickr30k (a different photo collection, 1000 images x 5 captions, nothing trained or tuned on it) shows a large drop.'),
           *table([['Model', 'i2t R@1', 'i2t R@5', 't2i R@1', 't2i R@5', '% of CLIP R@1 (i2t, t2i)'],
                   ['CLIP ViT-B/32 (teacher)', '78.8', '94.9', '58.8', '83.5', '100, 100'],
                   ['TinyCLIP-8M zero-shot', '61.9', '86.2', '42.6', '71.5', '79, 72'],
                   ['EfficientNet-B0', '38.0 ± 1.4', '64.1 ± 0.8', '32.6 ± 0.4', '61.1 ± 0.2', '48, 55'],
                   ['MobileNetV3-S cos+con+sim', '26.9 ± 0.9', '50.3 ± 0.3', '21.4 ± 0.0', '46.4 ± 0.1', '34, 36'],
                   ['MobileNetV3-S cos+con', '25.0 ± 0.6', '49.3 ± 0.8', '20.6 ± 0.3', '45.0 ± 0.5', '32, 35'],
                   ['MobileNetV3-S con only', '25.1 ± 0.6', '49.3 ± 0.4', '19.8 ± 0.3', '44.0 ± 0.7', '32, 34'],
                   ['MobileNetV3-S cos only (1 seed)', '16.2', '36.4', '14.3', '35.3', '21, 24']],
                  [0.3, 0.14, 0.14, 0.14, 0.14, 0.14], align=['l', 'c', 'c', 'c', 'c', 'c']),
           callout('Why this matters', [
               'On COCO, EfficientNet-B0 keeps 75% / 88% of CLIP; on Flickr30k only 48% / 55%. MobileNetV3-S goes from 59% / 66% to 34% / 36%. TinyCLIP, which saw broader data, keeps 79% / 72%. '
               'So the students are good COCO imitators, not general CLIP replacements. The claim must be limited to in-domain retrieval.'], 'bad'),
           H2('4.4 Data scaling: is 20K images just too little?'),
           P('I trained MobileNetV3-S on the first 5K, 10K and 20K images (15 epochs each, 3 seeds). Note that fewer images also meant fewer optimiser steps (585 / 1170 / 2340), so "less data" and '
             '"less training" are mixed.'),
           *table([['Train images', 'COCO i2t R@1 (retained)', 'COCO t2i R@1 (retained)', 'Flickr i2t R@1 (retained)', 'Flickr t2i R@1 (retained)'],
                   ['5K', '29.1 ± 0.7 (42%)', '23.4 ± 0.2 (48%)', '17.2 ± 1.0 (22%)', '15.4 ± 0.2 (26%)'],
                   ['10K', '34.8 ± 0.5 (50%)', '28.1 ± 0.2 (58%)', '21.4 ± 0.8 (27%)', '18.9 ± 0.4 (32%)'],
                   ['20K', '40.5 ± 0.6 (59%)', '32.4 ± 0.2 (66%)', '26.9 ± 0.9 (34%)', '21.4 ± 0.0 (36%)']],
                  [0.14, 0.215, 0.215, 0.215, 0.215], align=['l', 'c', 'c', 'c', 'c']),
           fig(DIST / 'fig_scaling.png', 'Figure 12 (saved plot). Data scaling. X-axis (log) = number of training images; Y-axis = % of CLIP R@1 retained. Blue = COCO (in-domain); orange = Flickr30k (transfer).', 0.95),
           callout('How to read Figure 12', [
               'Both lines rise with more data and neither has flattened, so the students are data-limited. But the <b>gap between the blue and orange lines does not shrink</b> (i2t: 20 to 23 to 25 points; '
               't2i: 22 to 26 to 30). If a small training set were the only reason for weak transfer, the lines would converge. They do not (within this 4x range), so the cause is more than data quantity. '
               'This chart differs from Figure 13 because it varies the <i>amount</i> of COCO data, while Figure 13 varies the <i>kind</i> of data.'], 'info'),
           H2('4.5 Variety: does adding web-style data (CC3M) help transfer?'),
           P('CC3M images have web-style photos and noisy single captions. "COCO 10K + CC3M 10K" has the same number of images and steps as COCO 20K. "COCO 20K + CC3M 20K" has 40K images and twice '
             'the steps; there is no COCO-only 40K control (only about 28K COCO train images are available locally), so its gain mixes variety with more data and training.'),
           *table([['Training data', 'Flickr i2t R@1 (retained)', 'Flickr t2i R@1 (retained)', 'COCO i2t R@1 (retained)', 'COCO t2i R@1 (retained)'],
                   ['COCO 10K', '21.4 ± 0.8 (27%)', '18.9 ± 0.4 (32%)', '34.8 ± 0.5 (50%)', '28.1 ± 0.2 (58%)'],
                   ['COCO 10K + CC3M 10K', '25.1 ± 1.2 (32%)', '20.0 ± 0.3 (34%)', '36.0 ± 0.6 (52%)', '28.0 ± 0.3 (58%)'],
                   ['COCO 20K', '26.9 ± 0.9 (34%)', '21.4 ± 0.0 (36%)', '40.5 ± 0.6 (59%)', '32.4 ± 0.2 (66%)'],
                   ['COCO 20K + CC3M 20K', '30.1 ± 0.7 (38%)', '22.9 ± 0.6 (39%)', '40.9 ± 0.3 (59%)', '31.4 ± 0.1 (64%)']],
                  [0.22, 0.195, 0.195, 0.195, 0.195], align=['l', 'c', 'c', 'c', 'c']),
           fig(DIST / 'fig_variety.png', 'Figure 13 (saved plot). Variety experiment. Each group is a training set; blue = COCO test, orange = Flickr30k test; both as % of CLIP R@1 retained.', 0.95),
           callout('How to read Figure 13', [
               'Compare the orange (Flickr) bars across groups: they rise from 27 to 32 to 34 to 38% (i2t) as web data is added. The blue (COCO) bars barely move between COCO 20K and the mix. '
               'So web data helps transfer a little without hurting COCO, but even the best group keeps only 38% / 39% of CLIP on Flickr30k, against 72 to 79% for TinyCLIP.'], 'info'),
           H2('4.6 Putting the stress tests together'),
           *B(['The in-domain result is solid: it survives the 5-caption protocol and several seeds.',
               'The transfer weakness is real and only partly explained: more COCO data helps both datasets but does not close the gap; web data helps transfer modestly.',
               'Candidate causes still open: training only on one dataset, small total data, or CC3M merely resembling Flickr30k more than COCO does (I cannot separate "variety in general" from "this dataset").',
               'A larger run (COCO 20K + CC3M 50K, 70K images) was started to test whether the gap closes with more web data. I stopped it before it finished, so <b>there is no result and no conclusion from it</b>.']),
           PageBreak()]
    return st


# ============================================================================================ PART 5
def part5(st):
    st += [H1('Part 5. Cascade retrieval: student shortlists, CLIP re-ranks'),
           H2('5.1 The idea'),
           P('The students are weak at picking the single best answer, but they are good at putting the right answer <i>somewhere</i> near the top. So use the student to rank the whole '
             'gallery cheaply, keep the top K, and let CLIP re-score only those K. No training is needed; it uses the saved checkpoints.'),
           fig(FIG / 'f09_cascade.png', 'Figure 14. The cascade for text-to-image retrieval, with the cost model and the best-case MobileNetV3-S result.', 1.0),
           H2('5.2 The cost model'),
           P('Image-encoder FLOPs for one query over a gallery of N = 1000 images with nothing precomputed: <b>cascade = N x F_student + K x F_CLIP</b>, against <b>CLIP only = N x F_CLIP</b>. '
             'Per-image GFLOPs: CLIP 8.73, EfficientNet-B0 0.77, MobileNetV3-S 0.11. The text tower is excluded (it is the same CLIP text tower in both).'),
           H2('5.3 Results on COCO (text-to-image, 5-caption, 3 seeds)'),
           *table([['Student', 'K', 'Cascade R@1', '% of CLIP R@1', 'GFLOPs per query', 'GFLOPs vs CLIP-only', 'Latency cost vs CLIP-only'],
                   ['MobileNetV3-S', '5', '45.1', '93', '156', '0.02x', '0.08x'],
                   ['MobileNetV3-S', '10', '47.3', '97', '199', '0.02x', '0.09x'],
                   ['MobileNetV3-S', '20', '48.3', '99', '287', '0.03x', '0.10x'],
                   ['MobileNetV3-S', '50', '48.6', '100', '548', '0.06x', '0.13x'],
                   ['MobileNetV3-S', '100', '48.7', '100', '985', '0.11x', '0.18x'],
                   ['EfficientNet-B0', '20', '49.0', '101', '947', '0.11x', '0.39x'],
                   ['EfficientNet-B0', '50', '48.8', '100', '1,209', '0.14x', '0.42x'],
                   ['EfficientNet-B0', '100', '48.8', '100', '1,645', '0.19x', '0.47x'],
                   ['CLIP only (reference)', '-', '48.8', '100', '8,725', '1.00x', '1.00x']],
                  [0.2, 0.06, 0.12, 0.12, 0.17, 0.16, 0.17], align=['l', 'c', 'c', 'c', 'c', 'c', 'c']),
           P('For comparison, the student alone reaches R@1 of 32.4 (MobileNetV3-S) and 43.0 (EfficientNet-B0) on this protocol. In wall-clock terms (my own model built from batch-1 CPU timings of '
             '2.06 ms and 27.05 ms per image), MobileNetV3-S + CLIP with K = 20 would take about 2.6 s per query against 27.1 s for CLIP alone.'),
           H2('5.4 Results on Flickr30k (transfer)'),
           P('On Flickr30k the cascade still works, but needs a larger K because the student\'s shortlist is less likely to contain the right image: recall at K = 20 is 70% for MobileNetV3-S '
             '(90% on COCO). With K = 50, the cascade reaches 95% (MobileNetV3-S) and 98% (EfficientNet-B0) of CLIP\'s t2i R@1; at K = 100, 98% and 99%. Without the cascade, the students alone keep '
             '36% and 55%.'),
           H2('5.5 What the cascade does and does not show'),
           *B(['<b>Supported:</b> a MobileNetV3-S student plus a CLIP re-rank of the top 20 recovers 99% of CLIP\'s COCO t2i R@1 while CLIP encodes 20 of 1000 images per query.',
               '<b>Not supported:</b> "the cascade beats CLIP" (the 101% for EfficientNet-B0 is within noise), "the student replaces CLIP", or any saving for image-to-text (CLIP must embed every query image).',
               'The saving disappears if the gallery\'s CLIP embeddings are already stored, and shrinks when many queries share one gallery (re-ranked embeddings can be cached).',
               'The cascade saves <i>compute</i>, not <i>memory</i>: both models must be loaded (image-tower parameters rise from 87.9M to about 89.9M with MobileNetV3-S, 93.7M with EfficientNet-B0).',
               'FLOPs overstate EfficientNet-B0\'s saving relative to its measured CPU latency (about 9x fewer FLOPs, only about 2.6x lower latency at K = 20). Quote both.']),
           PageBreak()]
    return st


# ============================================================================================ PART 6
def part6(st):
    st += [H1('Part 6. Compressing the text tower: a fully small model'),
           H2('6.1 Why this was tried'),
           P('Until now only the image tower was small; the CLIP text tower (63.4M parameters) was unchanged, so the total was still large. To claim a "fully small" model, the text tower needs to shrink too.'),
           H2('6.2 The text student'),
           fig(FIG / 'f10_text_student.png', 'Figure 15. The text-tower student (left) and its parameter count against CLIP\'s text tower (right).', 1.0),
           *B(['A 6-layer causal transformer, width 256, 4 attention heads, feed-forward size 1024, reading the end-of-text token like CLIP. <b>17.54M parameters</b> against 63.4M. '
               'About 12.65M of the 17.54M is the token-embedding table, so the table, not the transformer, dominates its size.',
               'Initialisation: the token and position embeddings start from a PCA projection of CLIP\'s own (top 256 directions). Transformer layers are random.',
               'Training uses only cached CLIP outputs plus caption strings: <b>cos</b> to CLIP\'s text vector, and a contrastive loss against CLIP\'s <i>image</i> vectors. '
               'Data: 100,000 COCO train2014 captions (20K images x 5) plus 50,000 CC3M captions; 15 epochs, batch 256, learning rate 1e-3.',
               'Model selection used the 1K validation images; best epoch 7. On that validation set it nearly matched real CLIP text (R@1 50.0 / 44.7 vs 49.6 / 46.6). This check is in-domain and the epoch was picked on it, so it is optimistic; '
               'the test below is the real measure.']),
           H2('6.3 Results (single seed; test sets never used in training)'),
           *table([['Image encoder / text encoder', 'Total params', 'COCO i2t, t2i R@1', 'COCO retained (%)', 'Flickr i2t, t2i R@1', 'Flickr retained (%)'],
                   ['CLIP / CLIP (teacher)', '151.3M', '69.0, 48.8', '100, 100', '78.8, 58.8', '100, 100'],
                   ['CLIP image / text student', '105.4M', '62.7, 46.7', '91, 96', '52.8, 38.8', '67, 66'],
                   ['MobileNetV3-S (COCO 20K) / CLIP text', '65.5M', '40.2, 32.6', '58, 67', '27.7, 21.4', '35, 36'],
                   ['MobileNetV3-S (COCO 20K) / text student', '19.6M', '28.1, 26.0', '41, 53', '16.1, 13.5', '20, 23'],
                   ['MobileNetV3-S (COCO 20K + CC3M 20K) / CLIP text', '65.5M', '40.7, 31.5', '59, 65', '30.9, 22.2', '39, 38'],
                   ['MobileNetV3-S (COCO 20K + CC3M 20K) / text student', '19.6M', '28.3, 25.2', '41, 52', '17.1, 13.7', '22, 23']],
                  [0.34, 0.1, 0.14, 0.14, 0.14, 0.14], align=['l', 'c', 'c', 'c', 'c', 'c'], hl_rows={4: AMBER_L, 6: AMBER_L}),
           fig(FIG / 'f11_small_model.png', 'Figure 16. Retention for three image/text combinations. Left: COCO. Right: Flickr30k. Dashed line = CLIP (100%). Single seed.', 1.0),
           callout('How to read Figure 16', [
               'The first group isolates the text student alone (with CLIP\'s own image tower); the second isolates the image student alone (with CLIP\'s text tower); the third combines both. '
               'The losses compound: on Flickr30k, 67% from the text student alone and 35% from the image student alone give about 20%. On COCO the text student alone keeps 91% / 96%, '
               'so in-domain the text compression is cheap, but under transfer it is expensive. This differs from Figures 12 and 13 because it varies which tower is replaced, not the training data.'], 'info'),
           H2('6.4 Honest conclusions'),
           *B(['<b>What can be claimed:</b> a two-tower model of 19.6M parameters (7.7x smaller than CLIP\'s 151.3M) that keeps about 41% / 52% of CLIP\'s COCO R@1 and about 20% to 23% of its Flickr30k R@1.',
               '<b>What cannot be claimed:</b> that the compressed text tower is a good general replacement. In-domain it is fine; on Flickr30k it loses about a third of CLIP\'s accuracy by itself.',
               'Likely cause (hypothesis, not tested): the text student was trained on only 150K captions. Text distillation does not need images, so it could use millions of captions; that is the cheapest next experiment.',
               'Single seed per row; no confidence intervals. The COCO 20K + CC3M 50K image student (a stronger image model) was started and stopped, so it is not in this table.']),
           PageBreak()]
    return st


# ============================================================================================ PART 7 + 8
def part8(st):
    st += [H1('Part 7. Every chart and table family compared'),
           P('Several charts look alike. This table says what each one varies, what it measures, and how it differs from the others, so you can explain any of them on the spot.'),
           *table([['Chart', 'X-axis / groups', 'Y-axis', 'What it varies', 'How it differs from the others'],
                   ['Fig 6 (A to D): graph results', 'Graph conditions (head, MLP, random, flat, retrieved, oracle)', 'i2t R@1, mean over 10 seeds', 'What is fed into the fusion model, on a frozen backbone', 'Part A only. Tests graphs vs controls. Four panels = four setups (CLIP + caption graphs, CLIP + VG, two weak backbones + VG)'],
                   ['Fig 9: loss ablation', 'Training recipe (cos, con, cos+con, all three) + EfficientNet-B0', 'R@1 (i2t and t2i)', 'Which distillation loss is used', 'Compares recipes of the same student at the end of training, on COCO test'],
                   ['Fig 10: learning curves', 'Epoch (1 to 15)', 'R@1 on the 1K validation set', 'Time during training', 'Shows training behaviour per epoch on validation data, not final test results'],
                   ['Fig 11: trade-off', 'Model size (MB) or CPU latency (ms), log scale', 'Average of i2t and t2i R@1', 'Which model', 'Accuracy vs cost for the three models only'],
                   ['Fig 12: data scaling', 'Number of training images (5K, 10K, 20K), log scale', '% of CLIP R@1 retained', 'Amount of COCO training data', 'One line per test set (COCO vs Flickr30k): shows the gap does not shrink'],
                   ['Fig 13: variety', 'Training set composition (COCO, + CC3M)', '% of CLIP R@1 retained', 'Kind of training data', 'Same y-axis as Fig 12 but varies data type; adds CC3M images'],
                   ['Fig 14 / cascade tables', 'K = shortlist size', 'Cascade R@1 and GFLOPs', 'How many images CLIP re-scores', 'Accuracy and cost of a combined system, not a single model'],
                   ['Fig 16: small model', 'Which tower is replaced', '% of CLIP R@1 retained', 'Image tower, text tower, or both', 'Isolates each tower\'s contribution to the loss of accuracy']],
                  [0.17, 0.2, 0.16, 0.2, 0.27]),
           H2('The graph types compared (summary)'),
           *table([['Item', 'Source', 'Typical size', 'Retrieved or given?', 'Role'],
                   ['Caption graph', 'spaCy on a COCO train2014 caption', '2.95 nodes, 0.38 edges (27.5% have an edge); 5,000 graphs', 'Retrieved by CLIP similarity', 'First, weak test of graph structure'],
                   ['Visual Genome scene graph', 'Human annotation', 'Up to 20 nodes and 20 triples; 42,732 graphs in the KB', 'Retrieved (other images\' graphs)', 'Richer test of graphs'],
                   ['Random graph', 'Random KB entries', 'Same as the KB', 'Random, ignoring the image', 'Control: is any extra input enough?'],
                   ['Flat graph', 'Mean text embedding of retrieved graphs', 'One 512-d vector', 'Retrieved, structure removed', 'Control: does structure matter?'],
                   ['Oracle graph', 'The image\'s own VG graph', 'Up to 20 nodes / triples', 'Given (privileged)', 'Upper bound; not a valid method']],
                  [0.17, 0.22, 0.25, 0.2, 0.16]),
           PageBreak(),
           H1('Part 8. What the results do and do not show'),
           H2('8.1 Claims you can make'),
           *B(['Graph augmentation gave no reliable gain over strong controls in this setup (3 benchmarks, 10 seeds); the 82K run was not justified.',
               'A CLIP image tower can be distilled into a much smaller network using cached teacher outputs. EfficientNet-B0 keeps 75% / 88% of CLIP\'s COCO R@1 (15x fewer image-tower parameters); '
               'MobileNetV3-S keeps 59% / 66% (43x fewer, 13x faster on CPU at batch 1 with ONNX Runtime).',
               'Most of the benefit comes from the contrastive loss against CLIP\'s text embeddings; image-vector imitation is a small extra.',
               'A MobileNetV3-S + CLIP cascade with K = 20 recovers 99% of CLIP\'s COCO t2i R@1 at about 3% of the image-encoder FLOPs (best case, t2i only).',
               'A fully small two-tower model of 19.6M parameters is possible but loses much accuracy (41% / 52% of CLIP on COCO, 20% / 23% on Flickr30k).']),
           H2('8.2 Claims you must not make'),
           *B(['"Graphs can never help" (only: no gain in this setup).',
               '"The student matches CLIP" (it does not at R@1; EfficientNet-B0 matches only at t2i R@5 / R@10).',
               '"The students generalise / are a drop-in CLIP replacement" (they keep only 34% to 55% on Flickr30k).',
               '"The students beat a published small CLIP" (TinyCLIP is better at i2t on COCO and much better on Flickr30k; the t2i edge is in-domain only).',
               '"The sim loss helps" (not on COCO; a small tentative gain on Flickr30k).',
               '"EfficientNet is much faster" (it is mainly a size win: 2.7x faster at CPU batch 1, about 1.1 to 1.2x at batch 32).',
               '"The cascade beats CLIP" or "any saving for image-to-text".',
               '"The text student is a good general replacement" (it is not under transfer).']),
           H2('8.3 Known limitations'),
           *B(['One training dataset (COCO), one teacher (CLIP ViT-B/32), 20K training images; Flickr30k transfer is weak.',
               'The cos-only ablation has 1 seed; the small-model and text-student rows have 1 seed.',
               'The EfficientNet-B0 con-only ablation was not run; scaling and variety were MobileNetV3-S only.',
               'The TinyCLIP reference is a single zero-shot model with different data and text tower.',
               'COCO 1K splits are my own random splits; Flickr30k has a single standard 1K gallery (no split-level std).',
               'Latency from one laptop; the ONNX-versus-PyTorch CPU difference must be mentioned when quoting speed.',
               'The graph benchmark tests a particular late-fusion design; it does not rule out other ways of using graphs.']),
           PageBreak()]
    return st


# ============================================================================================ PART 9-12
def part10(st):
    qa = [
        ('Why did you stop the graph work?', 'Because three benchmarks with strong controls (random, flat, no-graph, oracle) and 10 seeds showed no reliable gain, and even the oracle graph gave under 1 point. '
         'Scaling to 82K images would not have been scientifically justified. The claim is "no gain in this setup", not "graphs never help".'),
        ('Why does the retrieved graph look the same as the random graph?', 'The model can find relevant graphs (top-1 retrieved graph vs the image\'s own graph: cosine 0.72 to 0.78 versus 0.57 for random, MobileNetV3-S test) but those graphs add no usable information '
         'beyond CLIP\'s own vector. I did not test the reasons; plausible ones are listed in 2.6.'),
        ('What is distillation and why not just train a small model directly?', 'Distillation uses the teacher\'s outputs as extra supervision. A small model trained on 20K images alone could not learn what CLIP learned from 400M pairs; '
         'copying CLIP\'s image-text alignment transfers that knowledge into a small network.'),
        ('Why is the contrastive loss the important one?', 'Because it trains the student against CLIP\'s <i>text</i> vectors, which is exactly what retrieval needs. Matching the image vector alone (cos) gives the worst retrieval, '
         'even though it fits the teacher\'s vectors best.'),
        ('Why only 20K images and 15 epochs?', 'Compute and time on one laptop. The scaling test shows the students are data-limited (both curves still rising), so more data would help; but the Flickr gap did not shrink in the tested range.'),
        ('Why does it fail on Flickr30k?', 'It is only partly explained. More COCO data helps both but the gap persists; web data (CC3M) helps a bit (up to 38% / 39%); TinyCLIP keeps 72% to 79% with broader data. Remaining open causes: one training dataset, small data, and CC3M resembling Flickr more than COCO.'),
        ('Is the comparison with TinyCLIP fair?', 'No, it is a reference only: TinyCLIP is zero-shot, trained on 15M YFCC pairs; my students are trained in-domain on 20K COCO images. Its latency was measured differently too.'),
        ('Why quote different latency numbers?', 'PyTorch\'s CPU backend is slow on depthwise convolutions, so students look slower than CLIP there. With ONNX Runtime at batch 1, MobileNetV3-S is 13x faster; at batch 32 against CLIP\'s best number it is about 5x. Always state the setting.'),
        ('What does the cascade actually save?', 'Image-encoder FLOPs for text-to-image queries when the gallery CLIP embeddings are not stored: 287 versus 8,725 GFLOPs (0.03x) for MobileNetV3-S, K = 20, on COCO. It saves nothing for i2t, nothing if CLIP gallery embeddings are cached, and it does not save memory.'),
        ('Why is the text student worse on Flickr30k?', 'Unknown; my hypothesis is that 150K training captions is too narrow. Text-only distillation could use millions of captions without images, which would test this.'),
        ('How many parameters does the fully small model have, exactly?', 'MobileNetV3-S image tower 2.04M + text student 17.54M = about 19.6M, against 151.3M for CLIP (87.8M image + 63.4M text). The text student is dominated by its 12.65M-parameter token table.'),
        ('What would you do next?', 'In priority order: (1) distil the text tower on millions of captions (text-only), (2) finish the 70K-image (COCO + CC3M 50K) image-student run with several seeds, '
         '(3) add a COCO-only larger-data control, (4) test another teacher or dataset to see whether the pattern generalises.'),
        ('What is the single most solid result?', 'The in-domain COCO distillation result with its loss ablation, validated under the 5-caption protocol with 3 seeds, plus the honest negative results on graphs and on transfer.'),
    ]
    st += [H1('Part 9. Questions the guide may ask (with honest answers)')]
    for i, (q, a) in enumerate(qa, 1):
        st += [KeepTogether([P(f'<b>Q{i}. {q}</b>', 'body'), P(a, 'body'), sp(2)])]
    st.append(PageBreak())

    st += [H1('Part 10. Numbers cheat sheet'),
           *table([['Quantity', 'Value'],
                   ['CLIP ViT-B/32 parameters', 'image 87.8M (87.9M quoted in tables), text 63.4M, total 151.3M; 512-d embeddings'],
                   ['CLIP image GFLOPs', '8.73 (2 x multiply-adds convention)'],
                   ['EfficientNet-B0 student', '5.84M params, 23 MB, 0.77 GFLOPs, CPU 9.9 ms (b1), 2.7x faster'],
                   ['MobileNetV3-S student', '2.04M params, 8 MB, 0.11 GFLOPs, CPU 2.1 ms (b1), 13x faster'],
                   ['Reductions (image tower)', 'Params: 15x (EB0), 43x (MB); FLOPs: 11x (EB0), 79x (MB)'],
                   ['COCO 1-caption, CLIP', 'i2t R@1 51.9, t2i R@1 47.9'],
                   ['COCO 5-caption, CLIP', 'i2t R@1 69.0, t2i R@1 48.8'],
                   ['COCO 5-caption retention', 'EB0 75% / 88%; MB 59% / 66%; TinyCLIP 86% / 85%'],
                   ['Flickr30k, CLIP', 'i2t R@1 78.8, t2i R@1 58.8'],
                   ['Flickr30k retention', 'EB0 48% / 55%; MB 34% / 36%; TinyCLIP 79% / 72%'],
                   ['Scaling (MB, Flickr retained)', '5K: 22 / 26; 10K: 27 / 32; 20K: 34 / 36'],
                   ['Variety (MB, Flickr retained)', 'COCO10K + CC3M10K: 32 / 34; COCO20K + CC3M20K: 38 / 39'],
                   ['Loss ablation (MB 5-cap i2t R@1)', 'cos 25.1; con 39.6; cos+con 40.5; cos+con+sim 40.5'],
                   ['Cascade (MB, K = 20, COCO t2i)', 'R@1 48.3 vs 48.8 CLIP; 287 vs 8,725 GFLOPs (0.03x)'],
                   ['Text student', '17.54M params (CLIP text 63.4M); best epoch 7'],
                   ['Fully small model', '19.6M params (7.7x smaller than 151.3M); COCO 41% / 53% retained; Flickr 20% / 23%'],
                   ['Graph test (CLIP + caption graphs, i2t R@1)', 'retrieved 49.61 vs random 49.86 vs MLP 48.96 vs zero-shot 52.44'],
                   ['Caption graph KB', '5,000 graphs; 2.95 nodes, 0.38 edges average; 27.5% have an edge'],
                   ['VG KB', '42,732 graphs; up to 20 nodes and 20 triples']],
                  [0.34, 0.66]),
           PageBreak(),
           H1('Part 11. Glossary'),
           *table([['Term', 'Plain meaning'],
                   ['Embedding / vector', 'A list of numbers (here 512) that represents an image or a caption'],
                   ['Two-tower model', 'A model with one encoder for images and one for text, producing vectors in a shared space'],
                   ['CLIP', 'OpenAI model trained on about 400M image-caption pairs; the teacher here (ViT-B/32 variant)'],
                   ['Teacher / student', 'Big model that is imitated / small model that learns to imitate it'],
                   ['Distillation', 'Training the student on the teacher\'s outputs'],
                   ['Cached teacher', 'Teacher outputs computed once and saved, so the teacher is not run during training'],
                   ['Cosine similarity', 'How aligned two vectors are (1 = same direction); for normalised vectors equals the dot product'],
                   ['InfoNCE / contrastive loss', 'Loss that makes each item score highest with its true partner among the batch'],
                   ['KL divergence', 'A measure of how different two probability distributions are'],
                   ['R@K', 'Recall at K: share of queries whose correct answer is in the top K'],
                   ['i2t / t2i', 'Image-to-text / text-to-image retrieval'],
                   ['Retention', 'Student R@1 divided by CLIP R@1'],
                   ['Zero-shot', 'Evaluating a model on data it was not trained for, with no tuning'],
                   ['Frozen', 'Weights not updated during training'],
                   ['Knowledge base (KB)', 'The searchable set of graphs'],
                   ['Oracle', 'A cheating upper bound that uses information a real system would not have'],
                   ['Ablation', 'Removing or switching off one component to see its effect'],
                   ['Seed', 'Random starting point; several seeds measure noise'],
                   ['ONNX Runtime', 'An inference engine; used because it runs the students\' convolutions efficiently on CPU'],
                   ['GFLOPs', 'Billions of floating-point operations needed for one forward pass'],
                   ['MPS', 'Apple\'s GPU backend for PyTorch'],
                   ['Cascade', 'A cheap model shortlists, an expensive model re-ranks the shortlist'],
                   ['Transfer', 'Performance on a dataset different from the one used for training']],
                  [0.25, 0.75]),
           PageBreak(),
           H1('Part 12. File map and unfinished work'),
           H2('12.1 Where things are'),
           *table([['Script / file', 'Purpose'],
                   ['build_knowledge_base.py, utils/text_to_graph.py', 'Build the 5,000 caption graphs (spaCy)'],
                   ['phase_1_5k_poc/scripts/10_extract_clip_features.py', 'Cache frozen CLIP features and caption-graph tensors (5K)'],
                   ['11_graph_test_pretrained.py', 'Graph test with caption graphs (CLIP, 10 seeds)'],
                   ['12_build_vg_kb.py, 13_graph_test_vg.py', 'Visual Genome knowledge base and graph test'],
                   ['14_extract_backbone_features.py, 15_efficiency_study.py, 16_graph_test_weak_backbones.py', 'Frozen MobileNet / EfficientNet features, baseline efficiency study, weak-backbone graph test'],
                   ['17_distill_mobilenet_clip.py', 'First distillation prototype (too slow; superseded)'],
                   ['18_cache_teacher.py, 19_distill_train.py', 'Cache the teacher once; train the student (three losses)'],
                   ['20_benchmark_efficiency.py, 21_benchmark_onnx_cpu.py', 'GPU / CPU latency, ONNX CPU latency'],
                   ['23_eval_reference_model.py, 24_eval_5caption.py, 25_eval_flickr30k.py', 'TinyCLIP reference, 5-caption protocol, Flickr30k transfer'],
                   ['26_eval_scaling.py, 27_cache_cc3m.py, 28_eval_variety.py', 'Data scaling, CC3M caching, variety experiment'],
                   ['29_eval_cascade.py (and Flickr / FLOPs versions)', 'Cascade experiments'],
                   ['33_text_distill_train.py, 34_eval_small_model.py', 'Text-tower student and the fully-small-model evaluation (new)'],
                   ['FINAL_RESULTS.md', 'The authoritative summary of all results'],
                   ['phase_1_5k_poc/results/', 'All raw JSONs, tables and plots']],
                  [0.45, 0.55]),
           H2('12.2 What is unfinished'),
           *B(['<b>COCO 20K + CC3M 50K image student (run name mb_all_mixD_s0):</b> started and stopped by me after about 70 minutes. Only a partial checkpoint exists; <b>no result, no conclusion</b>. '
               'The 50K CC3M teacher cache (8.15 GB, in ~/mtp_cache) and 10 CC3M shards (Hugging Face cache) remain on disk and can be reused.',
               '<b>Text-student results are single seed</b> and trained on only 150K captions.',
               '<b>FINAL_RESULTS.md and MTP_GUIDE_SUMMARY.md</b> do not yet include the text-tower results (this guide and the new deck do).',
               '<b>Corrections to earlier statements:</b> CLIP\'s full size is 151.3M parameters (87.8M is the image tower only), so the fully small model is about 7.7x smaller, not 4.5x; '
               'earlier "87.9M to 89.9M" cascade parameter wording refers to the image tower only.'])]
    return st


def flat(items):
    for it in items:
        if isinstance(it, (list, tuple)):
            yield from flat(it)
        else:
            yield it


def build(entries):
    st = []
    cover(st)
    toc_page(st, entries)
    for f in (part0, part1, part2, part3, part4, part5, part6, part8, part10):
        f(st)
    doc = Doc(str(OUT), 'MTP Study Guide: graph augmentation and CLIP distillation')
    doc.build(list(flat(st)))
    return doc.entries


def main():
    prev = build([])               # pass 0: learn page numbers
    for i in range(5):             # rebuild with the real contents list until the page numbers stop changing
        cur = build(prev)
        if [x[2] for x in cur] == [x[2] for x in prev]:
            print('wrote', OUT, 'entries', len(cur), 'stable after', i + 1, 'pass(es)')
            return
        prev = cur
    raise SystemExit('page numbers did not stabilise')


if __name__ == '__main__':
    main()
