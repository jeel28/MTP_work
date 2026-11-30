# MTP slides (Markdown, paste into your template)

Each slide has the content to show, then speaker notes. All numbers come from `FINAL_RESULTS.md` and
`phase_1_5k_poc/results/`. Figures to insert are in `phase_1_5k_poc/results/distill/`.

---

## Slide 1. Title

**Graph Augmentation and Knowledge Distillation for Efficient Image-Text Retrieval**

- Name, guide, department, date

*Notes:* The project started as "can graphs improve CLIP retrieval?" and ended with two findings: a negative result on
graphs and a positive in-domain result on compressing CLIP (with a documented transfer limitation on Flickr30k).

---

## Slide 2. Problem and motivation

- Image-text retrieval with CLIP is accurate but heavy: image tower = 87.9M parameters, 351 MB, 8.7 GFLOPs/image.
- Question 1: does adding graph-based semantic knowledge improve retrieval?
- Question 2: can the image tower be made much smaller while keeping retrieval quality?

*Notes:* Question 2 appeared because question 1 had a negative answer, so the project was redirected using evidence.

---

## Slide 3. Plan and decision rule

1. Test the graph idea first on a 5K COCO subset with strong controls.
2. Only scale to 82K images if the 5K results show a real gain.
3. If not, stop and redirect.

*Notes:* This staged plan is why the 82K run was not done: spending compute on a method with no signal would not be
honest.

---

## Slide 4. Graph experiments: setup

- Knowledge bases: COCO caption graphs, Visual Genome scene graphs.
- Backbones: pretrained CLIP, and weak backbones (MobileNetV3-S, EfficientNet-B0).
- Conditions: baseline head, baseline MLP, random graph, flat graph, retrieved graph, oracle graph.
- 10 seeds, paired comparisons, same 5,000 COCO images.

*Notes:* The controls matter: random and oracle graphs tell us whether any change comes from graph content or just from
extra parameters.

---

## Slide 5. Graph result: no reliable gain

| COCO 5K, R@1 | i2t | t2i |
|---|---|---|
| zero-shot CLIP | 52.4 | 48.8 |
| baseline head | 50.2 | 50.6 |
| random graph | 49.9 | 51.2 |
| retrieved graph | 49.6 | 50.7 |

| Visual Genome, R@1 | i2t | t2i |
|---|---|---|
| baseline head | 49.6 | 48.3 |
| random graph | 49.1 | 48.3 |
| retrieved graph | 49.0 | 48.7 |
| oracle graph | 49.3 | 48.4 |

*Notes:* Retrieved graphs sit within about one point of random graphs and baselines. Even oracle graphs (perfect graph
information) do not help. On the weak backbone (MobileNetV3-S) all settings are 17-18.5% R@1; only the oracle graph is slightly higher (i2t 17.9 vs 17.2 baseline), and retrieved graphs are not. Paired
test, retrieved graph vs baseline head on COCO: i2t R@1 difference -0.62, wins 1/10 seeds. Honest wording: no gain in this
setup, not "graphs never help".

---

## Slide 6. Pivot: compress CLIP

- Observation: the useful, publishable gap is cost, not accuracy.
- Idea: replace CLIP's image tower with a small CNN trained to imitate it (knowledge distillation).
- The CLIP text tower stays frozen, so only the image side changes.
- Cached teacher: CLIP is run once and its embeddings stored, so training is fast.

*Notes:* The first distillation prototype called CLIP in every batch and was too slow. Caching removed that cost: 20K
images and their captions are embedded once.

---

## Slide 7. Distillation method

- Teacher: frozen CLIP ViT-B/32. Students: MobileNetV3-Small (2.04M), EfficientNet-B0 (5.84M).
- Student = ImageNet-pretrained backbone + MLP head, 512-d, L2-normalised.
- Losses:
  - `cos`: match the teacher's image embedding
  - `con`: contrastive loss between student image and CLIP caption embeddings
  - `sim`: match the teacher's in-batch similarity distribution (KL)
- Data: 20K COCO train2014 images (1K held out for choosing the epoch). AdamW, 15 epochs, batch 128.
- Test: 5,000 COCO val2014 images (never used in training), 10 random 1,000-image splits.

*Notes:* The test images are disjoint from training. Retrieval is 1000-way using the first caption of each image.

---

## Slide 8. Loss ablation

Figure: `phase_1_5k_poc/results/distill/fig_loss_ablation.png`

| MobileNetV3-S | i2t R@1 | t2i R@1 |
|---|---|---|
| cos only (1 seed) | 19.3 | 21.1 |
| con only (3 seeds) | 30.4 +- 0.6 | 31.3 +- 0.3 |
| cos + con (3 seeds) | 31.6 +- 0.6 | 32.0 +- 0.2 |
| cos + con + sim (3 seeds) | 31.5 +- 0.2 | 32.2 +- 0.3 |

*Notes:* Matching embeddings alone fits the teacher best (cosine 0.84) but retrieves worst. The contrastive term adds
about 12 points R@1, and con-only already gets 30.4 / 31.3. Adding `cos` on top gives only +1.2 / +0.7 points, consistent
across all 3 seeds and 6 metrics but small. A con-only student is far from CLIP's image embeddings (cosine 0.30) and still
retrieves well, so the honest description is "aligning a small image tower to CLIP's text space". The `sim` loss gives no gain: with 3 seeds each, R@1 is the same within noise, and R@5 is slightly lower with `sim`
(65.0 vs 65.6 i2t, 65.3 vs 65.9 t2i). So on COCO you can say it does not help. On the Flickr30k transfer test it gives a small
consistent gain (slide 11), so say "no gain in-domain, possibly a small gain under transfer (3 seeds, tentative)".

---

## Slide 9. Main results

| Model | i2t R@1 | t2i R@1 | % of CLIP (i2t, t2i) | i2t R@5 | t2i R@5 |
|---|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | 51.9 | 47.9 | 100, 100 | 79.7 | 76.4 |
| EfficientNet-B0 (3 seeds) | 40.0 +- 0.3 | 42.4 +- 0.4 | 77, 89 | 74.4 | 75.9 |
| MobileNetV3-S (3 seeds) | 31.5 | 32.2 | 61, 67 | 65.0 | 65.3 |

*Notes:* EfficientNet-B0 gets within 5.5 points of CLIP at t2i R@1 and matches it at t2i R@5 and R@10 (99% and 101%). It still
trails by 12 points at i2t R@1. The 3 seeds agree to within 0.5 points. Say clearly that the student does not match CLIP at R@1. Figure for learning curves:
`fig_learning_curves.png`.

---

## Slide 10. Efficiency

Figure: `phase_1_5k_poc/results/distill/fig_tradeoff.png`

| | Params | Size | GFLOPs | CPU latency, batch 1 | MPS, batch 32 |
|---|---|---|---|---|---|
| CLIP | 87.9M | 351 MB | 8.73 | 27.1 ms | 4.28 ms/img |
| EfficientNet-B0 | 5.84M | 23 MB (15x) | 0.77 (11x) | 9.9 ms (2.7x) | 3.94 ms/img |
| MobileNetV3-S | 2.04M | 8 MB (43x) | 0.11 (79x) | 2.1 ms (13x) | 0.88 ms/img |

*Notes:* Image tower only. Latency was measured on one laptop, CPU numbers with ONNX Runtime. PyTorch's own CPU backend is
slow for the students' depthwise convolutions, so I report ONNX Runtime. At CPU batch 32, CLIP is faster in PyTorch
(7.1 ms/img), so the batch-32 speed-up is about 5x for MobileNetV3-S and only about 1.2x for EfficientNet-B0. EfficientNet-B0's
main gain is size.

---

## Slide 11. Reference model, standard protocol and transfer

Figure/table source: `RESULTS_TABLES.md`, Tables 5-7.

| R@1 (i2t / t2i) | COCO 1-caption | COCO 5-caption | Flickr30k 5-caption | % of CLIP on Flickr30k |
|---|---|---|---|---|
| CLIP ViT-B/32 | 51.9 / 47.9 | 69.0 / 48.8 | 78.8 / 58.8 | 100, 100 |
| TinyCLIP-8M (zero-shot) | 44.6 / 39.9 | 59.6 / 41.3 | 61.9 / 42.6 | 79, 72 |
| EfficientNet-B0 | 40.0 / 42.4 | 51.7 / 43.0 | 38.0 / 32.6 | 48, 55 |
| MobileNetV3-S | 31.5 / 32.2 | 40.5 / 32.4 | 26.9 / 21.4 | 34, 36 |

- Standard 5-caption protocol: same ordering and conclusions as the 1-caption numbers.
- Published reference (TinyCLIP-8M, 8.3M-parameter image tower, zero-shot): ahead at i2t R@1, slightly behind
  EfficientNet-B0 at t2i R@1 on COCO.
- Transfer to Flickr30k (students trained on COCO only): clear drop. Students keep 34-55% of CLIP's R@1, TinyCLIP keeps 72-79%.
- Data scaling (MobileNetV3-S, 5K / 10K / 20K training images, 3 seeds; figure `fig_scaling.png`): more data helps both
  datasets (i2t R@1 retained: COCO 42 -> 50 -> 59%, Flickr30k 22 -> 27 -> 34%), but the gap between them does not shrink.
- Variety (figure `fig_variety.png`): 10K COCO + 10K CC3M images retains 32% / 34% on Flickr30k vs 27% / 32% for COCO 10K
  and 34% / 36% for COCO 20K, so web-style data helps transfer modestly but less than the same amount of COCO data.
  The larger mix (20K COCO + 20K CC3M) reaches 38% / 39% with COCO unchanged, but has twice the optimiser steps and no
  COCO-only 40K control, so I cannot separate variety from "more data and training".

*Notes:* Say plainly that this is a reference point and not a competition: TinyCLIP saw 15M YFCC pairs and is zero-shot,
while my students were trained in-domain on 20K COCO images, so COCO favours them. The Flickr30k test removes that
advantage and the students drop a lot. I tested the obvious explanation (too little data) with a 5K / 10K / 20K scaling
run: the students are clearly data-limited (neither curve levels off), but the COCO-vs-Flickr30k gap does not shrink
(i2t 20 -> 23 -> 25 points, t2i 22 -> 26 -> 30), so more COCO data alone does not explain or fix the weak transfer. Caveats:
epochs were fixed at 15, so fewer images also meant fewer steps; only MobileNetV3-S; only a 4x range. I cannot say
what happens at much larger scale. On Flickr30k the `sim` loss gives MobileNetV3-S a small
consistent gain (+1.9 i2t R@1) that it did not give on COCO; with 3 seeds this is tentative. My COCO splits are 10 random 1K
splits, not the Karpathy 5-fold test, so these numbers are not directly comparable to published tables.

---

## Slide 12. Cascade: small student shortlists, CLIP re-ranks

- Idea: for text -> image search, the student scores the whole gallery cheaply, keeps the top K, and CLIP re-scores only
  those K images. No training: saved students, frozen CLIP text tower shared.
- Cost: CLIP encodes K images per query instead of 1000 (best case: gallery CLIP embeddings not precomputed).

| t2i R@1 (CLIP: COCO 48.8, Flickr30k 58.8) | K | COCO (% of CLIP) | Flickr30k (% of CLIP) | GFLOPs vs CLIP-only |
|---|---|---|---|---|
| MobileNetV3-S alone | - | 32.4 (66) | 21.4 (36) | 0.01x |
| MobileNetV3-S + CLIP re-rank | 20 | 48.3 (99) | 50.8 (86) | 0.03x |
| MobileNetV3-S + CLIP re-rank | 50 | 48.6 (100) | 55.6 (95) | 0.06x |
| EfficientNet-B0 alone | - | 43.0 (88) | 32.6 (55) | 0.09x |
| EfficientNet-B0 + CLIP re-rank | 20 | 49.0 (101) | 55.6 (95) | 0.11x |
| EfficientNet-B0 + CLIP re-rank | 50 | 48.8 (100) | 57.7 (98) | 0.14x |

*Notes:* The cascade recovers most of CLIP's t2i accuracy at a small fraction of the image-encoder FLOPs. On COCO a small
K (20) is enough for MobileNetV3-S. On Flickr30k the students were never trained on it, so the shortlist misses more
often (recall at K = 20 is 70% vs 90% on COCO) and a larger K (50-100) is needed. Say plainly: (1) the 101% for
EfficientNet-B0 is within noise, not "better than CLIP"; (2) the saving exists only if CLIP embeddings of the gallery are
not already stored, and shrinks if many queries share one gallery; (3) i2t gets no saving because CLIP must embed every
query image; (4) FLOPs overstate EfficientNet-B0's saving: by batch-1 CPU latency the one-off query costs 0.39x of
CLIP-only at K = 20, vs 0.11x by FLOPs; MobileNetV3-S is 0.10x by latency and 0.03x by FLOPs. Sanity checks passed
(K = 1000 reproduces CLIP; CLIP-only matches earlier numbers). Figures/tables: `CASCADE_TABLE.md`,
`CASCADE_FLICKR30K_TABLE.md`, `CASCADE_FLOPS_TABLE.md`.

---

## Slide 13. Limitations

- Trained on one dataset (COCO), one teacher (CLIP ViT-B/32), 20K training images.
- Weak transfer: on Flickr30k the students keep only 34-55% of CLIP's R@1 (more COCO data, 5K -> 20K, did not close the gap; 10K-20K extra CC3M images helped only modestly, up to 38-39% for MobileNetV3-S; cause still only partly explained).
- Only the cos-only ablation has a single seed; everything else has 3 seeds.
- Only the image tower is compressed.
- Latency measured on one laptop, not on a phone or embedded device; TinyCLIP latency is PyTorch only.
- TinyCLIP is a zero-shot reference with a different text tower and training data, not a controlled comparison.
- The graph negative result holds for these knowledge bases and fusion designs only.
- Cascade: the cost saving is a best case (gallery CLIP embeddings not precomputed) and only for t2i; FLOPs overstate
  EfficientNet-B0's saving versus measured latency; Flickr30k has a single 1K gallery (no split std).

*Notes:* State these yourself before the examiner asks.

---

## Slide 14. Conclusion and future work

- Cascade (student shortlists, CLIP re-ranks the top K): recovers 99% of CLIP's COCO t2i R@1 at K = 20 (MobileNetV3-S) and
  95-98% on Flickr30k at K = 50, at 0.03-0.14x of CLIP's image-encoder FLOPs. Best-case cost model; t2i only; needs a
  larger K under transfer.

- Graph augmentation gave no reliable gain over strong controls (including oracle graphs), so the 82K run was not done.
- Contrastive distillation compresses CLIP's image tower in-domain (COCO): 15x smaller keeps 75-77% / 88-89% of R@1; 43x smaller keeps 59-61% / 66-67%. The `sim` loss adds nothing on COCO, and image-embedding matching (`cos`) adds only about one point on top of the contrastive loss.
- Transfer to Flickr30k is weak (students keep 34-55% of CLIP's R@1), so this is not a general CLIP replacement.
- The students are data-limited (accuracy keeps rising from 5K to 20K images), but more COCO data did not narrow the gap to Flickr30k.
- Adding web-style data (10K-20K CC3M images) improves transfer modestly (Flickr30k R@1 retained 34% -> 38% i2t, 36% -> 39% t2i for 20K COCO + 20K CC3M vs COCO 20K), but less than the same number of extra COCO images per image, so data variety explains only part of the gap.
- Future work: much larger and more varied distillation data (CC3M/CC12M scale), other web sources, scale beyond 20K images, more seeds, compress the text tower, test on-device, other teachers.

---

## Backup: likely questions

- **Why is the student worse than CLIP?** Smaller capacity, only 20K training images, 15 epochs. EfficientNet-B0 closes much
  of the gap, which suggests capacity is a main factor. The scaling run (5K -> 20K images) also shows accuracy still
  rising with more data, so data is another limit.
- **Is the test fair?** Yes: the test images come from val2014, training uses train2014, and the epoch is chosen on a held-out
  train2014 split.
- **Why does cos alone work so badly?** It matches image embeddings but never uses the caption side, so alignment with text
  is not trained.
- **Why not show a CPU speed-up from PyTorch?** The PyTorch CPU backend is slow for depthwise convolutions on this machine.
  I report ONNX Runtime and say so.
- **Why do the students drop so much on Flickr30k?** I do not fully know. They were distilled from 20K COCO images, while
  a published small CLIP such as TinyCLIP saw 15M image-text pairs. I tested "too little data" with a 5K / 10K / 20K
  scaling run: more data raises both COCO and Flickr30k results, but the gap between them does not shrink (i2t R@1
  retained: COCO 42 / 50 / 59%, Flickr30k 22 / 27 / 34%). So the students are data-limited, but more COCO data alone does
  not fix transfer. I then added 10K web-style Conceptual Captions images to 10K COCO images (same total size and steps as
  COCO 20K): Flickr30k R@1 retained rises from 27% / 32% (COCO 10K) to 32% / 34%, in all 3 seeds, but stays below COCO 20K
  (34% / 36%) and barely helps on COCO. A larger mix (20K COCO + 20K CC3M) reaches 38% / 39% on Flickr30k with COCO
  unchanged, but it has twice the optimiser steps and no COCO-only 40K control (only about 28K COCO images exist locally).
  So variety helps a little, not a lot; the students still keep well under half of CLIP's Flickr30k accuracy. Caveats:
  10K-20K CC3M images, noisy captions, and CC3M may simply look more like Flickr30k.
- **Is the scaling result conclusive?** No: three sizes over a 4x range, MobileNetV3-S only, and with fixed 15 epochs
  fewer images also meant fewer optimiser steps.
- **Why compare with TinyCLIP at all?** As a reference point for what a published small CLIP gets on the same
  protocol. It is zero-shot with its own text tower and much more training data, so I do not claim to beat it.
- **Why do your COCO numbers differ from published ones?** I use 10 random 1K splits of 5,000 val2014 images, not the
  Karpathy 5-fold 1K test. I also report both the 1-caption and the standard 5-caption protocol.
- **Did you try graphs with distillation?** No. That is future work.
- **Why was Experiment 7 dropped?** Its fusion layer was never trained, so the result was invalid; it is excluded from all
  claims.
