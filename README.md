# Graph Augmentation and Efficient Distillation for CLIP Image–Text Retrieval

M.Tech project (MTP), stage 1. This repository has all the code, result tables, figures, the paper draft and the
presentation material.

**Research question.** CLIP is the standard backbone for image–text retrieval. Can we make it (1) more accurate by adding
structured knowledge (scene graphs), and (2) much cheaper by compressing it into small models?

**Short answer.**

| Direction | Result |
|---|---|
| **Part A: graph augmentation** (short COCO captions) | **Negative.** No reliable gain over controls, across 3 benchmarks and 10 seeds |
| **Part C: graphs on long descriptions** (Urban1K) | **Negative.** Graphs lower R@1; reading long text inside the model (Long-CLIP) is what works |
| **Part B: distillation into small CNNs** | **Positive in-domain.** EfficientNet-B0 keeps 75 / 88% of CLIP's COCO R@1 with 15x fewer parameters |
| **Part B: transfer to Flickr30k** | **Weak.** Students keep 34–55% of CLIP; more and more varied data helps only partly |
| **Cascade** (student shortlists, CLIP re-ranks) | **Positive.** 99% of CLIP's COCO text-to-image R@1 at 3% of the image-encoder FLOPs |
| **Text-tower distillation** | Works in-domain (91 / 96%), costly under transfer. The whole small model is 7.7x smaller than CLIP |

![Method overview](paper/figs/fig_pipeline.png)

Notation used throughout:
- **i2t** is image-to-text retrieval and **t2i** is text-to-image retrieval.
- **R@K** is the percentage of queries whose correct match is in the top K.
- **Retained** is a student's R@1 as a percentage of CLIP's R@1.

---

## Contents

1. [Part A: graph augmentation (negative result)](#part-a-graph-augmentation-negative-result)
2. [Part C: long-text graph pilot (negative result)](#part-c-long-text-graph-pilot-negative-result)
3. [Part B: distilling CLIP into small models](#part-b-distilling-clip-into-small-models)
4. [Cascade retrieval](#cascade-retrieval)
5. [Text-tower distillation and a fully small model](#text-tower-distillation-and-a-fully-small-model)
6. [Claims supported and not supported](#claims-supported-and-not-supported)
7. [Limitations](#limitations)
8. [Future work](#future-work)
9. [Repository structure](#repository-structure)
10. [How to reproduce](#how-to-reproduce)

---

## Part A: graph augmentation (negative result)

**Setup.**
- Frozen CLIP ViT-B/32 embeddings for 5,000 COCO images.
- Graphs are retrieved for each image (top 5 by similarity), encoded with a small graph network (node MLP plus one round
  of message passing), and fused residually into the image embedding. The last layer starts at zero, so training begins
  from the no-graph model.
- 10 seeds, each with a new 3600 / 400 / 1000 split; 30 epochs of AdamW; the best epoch is chosen on validation.

**Graph knowledge bases.**
- *Caption-graph KB:* 5,000 graphs parsed from COCO captions, with 2.95 nodes and 0.38 edges on average. Only 27.5% have
  any edge.
- *Visual Genome KB:* 42,732 human-annotated scene graphs, with up to 20 objects and 20 relations each.

**Conditions.** The controls are what make the result trustworthy:

| Condition | What it tests |
|---|---|
| Baseline head | Linear heads only |
| Baseline MLP | Same fusion network but the graph input is zero (more capacity, no graph) |
| Random graph | Random KB graphs (extra input, wrong content) |
| Flat graph | Mean graph text embedding, no structure |
| **Retrieved graph** | The actual method |
| Oracle graph | The image's own graph (a privileged upper bound, not a valid method) |

**Results.** R@1, i2t / t2i, mean over 10 seeds. The standard deviation across seeds is 1.2–1.6.

| Condition | CLIP features, caption KB | CLIP features, VG KB | MobileNetV3-S features, VG KB | EfficientNet-B0 features, VG KB |
|---|---|---|---|---|
| Zero-shot CLIP | 52.4 / 48.8 | 52.0 / 47.9 | – | – |
| Baseline head | 50.2 / 50.5 | 49.6 / 48.3 | 17.2 / 18.0 | 20.3 / 20.9 |
| Baseline MLP | 49.0 / 50.5 | 48.7 / 48.2 | 17.1 / 18.1 | 20.4 / 20.5 |
| Random graph | 49.9 / 51.2 | 49.1 / 48.3 | 17.1 / 18.4 | 20.3 / 20.6 |
| Flat graph | 49.0 / 50.4 | 48.5 / 48.8 | 17.4 / 18.5 | 20.1 / 20.6 |
| **Retrieved graph** | 49.6 / 50.7 | 49.0 / 48.7 | 17.2 / 18.2 | 20.4 / 20.8 |
| Oracle graph | – | 49.3 / 48.4 | 17.9 / 18.5 | 20.0 / 21.0 |

**Findings.**
- Every trained variant is within about 1 point of the others, which is smaller than the seed-to-seed spread.
- Retrieved graphs do not beat random graphs (49.6 vs 49.9 i2t R@1 with the caption KB).
- Paired comparison: the retrieved graph beats the baseline MLP in 8/10 seeds (+0.65) but beats the plain linear head in
  only 1/10 seeds (−0.62).
- Even the oracle graph does not help CLIP features, and helps weak CNN features by at most 0.8 R@1.
- Retrieval itself works: the top retrieved graph has a cosine of 0.72–0.78 to the image's own graph, against 0.57 for a
  random graph. The graphs are relevant; CLIP simply already contains the information.
- Because the 5K runs showed no signal, the planned 82K-image run was deliberately not done.

---

## Part C: long-text graph pilot (negative result)

**Why.** COCO captions are short, so CLIP may already capture everything a caption graph holds. Long descriptions are a
harder test, because CLIP reads only 77 tokens and a graph built from the *full* text could add information CLIP never
sees.

**Setup.**
- Urban1K: 1,000 images, one description each, 107 words on average. Every description exceeds 77 tokens.
- Graphs from a dependency parser: 24.3 nodes and 14.5 relation triples per description, compared with 2.95 and 0.38 on
  COCO.
- No training. The text representations are combined as `normalize(0.5 * full + 0.5 * X)`.
- Sentence averaging is the key control, because it also reads all the text but has no explicit structure.

**Results.** R@1, i2t / t2i, 1,000-image gallery.

| Text representation | CLIP ViT-B/32 | CLIP ViT-B/16 | Long-CLIP-B |
|---|---|---|---|
| Full description (truncated at the model's limit) | **61.2 / 46.9** | **67.7 / 53.4** | **79.3** / 79.4 |
| Graph only | 26.3 / 8.0 | 26.9 / 8.5 | 34.8 / 31.3 |
| Full + sentence average | 60.7 / 43.7 | 65.1 / 49.6 | 76.2 / **80.4** |
| Full + graph | 53.2 / 40.3 | 59.5 / 43.9 | 75.3 / 77.9 |
| Full + random graph (control) | 45.0 / 29.6 | 51.0 / 31.5 | 56.6 / 56.4 |

Paired bootstrap of the mean R@1 difference, with 95% confidence interval:

| Comparison | CLIP B/32 | CLIP B/16 | Long-CLIP-B |
|---|---|---|---|
| Full + graph vs full + sentences | −5.5 [−6.8, −4.1] | −5.7 [−7.2, −4.2] | −1.7 [−3.1, −0.3] |
| Full + graph vs full | −7.3 [−9.1, −5.7] | −8.9 [−10.7, −7.0] | −2.8 [−4.1, −1.3] |
| Full + graph vs full + random graph | +9.5 [+8.0, +10.9] | +10.5 [+9.0, +12.0] | +20.1 [+18.1, +22.2] |

**Findings.**
- Adding the graph lowers R@1 for all three models. When the mixing weight is tuned on one half of the data and tested on
  the other, the graph gets little or no weight (0.7–1.0 on the full text).
- The graphs are informative (correct beats random by 9–20 R@1), but that information is already in CLIP's truncated
  embedding.
- **What works is reading long text inside the model:** Long-CLIP beats its base model CLIP B/16 by **+11.6 / +26.0
  R@1**. Our Long-CLIP numbers are close to the published ones, which checks the implementation.
- This pilot tests training-free fusion only. Together with Part A, it concludes the graph direction as a negative result.

---

## Part B: distilling CLIP into small models

**Method.**
- CLIP ViT-B/32 is run **once** over 20K COCO train2014 images, and its image and caption embeddings are cached. CLIP is
  never run during training.
- Student: an ImageNet-pretrained CNN (MobileNetV3-Small or EfficientNet-B0) plus an MLP head (→1024 → GELU → 512),
  L2-normalised.
- Loss: `cos + con + sim`.
  - `cos`: 1 − cosine to CLIP's image embedding.
  - `con`: symmetric InfoNCE against CLIP's caption embeddings, with logit scale 100.
  - `sim`: KL divergence between the teacher's and student's in-batch similarity distributions.
- AdamW, learning rate 5e-4, batch 128, 15 epochs, 3 seeds. At test time the student is matched against CLIP's frozen
  text tower.

**Main results.** 5-caption protocol, mean ± std over 3 seeds. COCO uses 5,000 val2014 images in 10 random 1K splits;
Flickr30k uses the Karpathy 1K test set and was never trained on.

| Image tower | COCO i2t R@1 | COCO t2i R@1 | Flickr i2t R@1 | Flickr t2i R@1 | COCO retained | Flickr retained | Params | GFLOPs | CPU ms (batch 1) |
|---|---|---|---|---|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | 69.0 | 48.8 | 78.8 | 58.8 | 100 / 100 | 100 / 100 | 87.9M | 8.73 | 27.1 |
| TinyCLIP-8M (published, zero-shot) | 59.6 | 41.3 | 61.9 | 42.6 | 86 / 85 | 79 / 72 | 8.3M | 3.18 | – |
| **EfficientNet-B0 (ours)** | 51.7 ± 0.5 | 43.0 ± 0.1 | 38.0 ± 1.4 | 32.6 ± 0.4 | **75 / 88** | 48 / 55 | **5.8M** | 0.77 | 9.9 |
| **MobileNetV3-S (ours)** | 40.5 ± 0.6 | 32.4 ± 0.2 | 26.9 ± 0.9 | 21.4 ± 0.0 | **59 / 66** | 34 / 36 | **2.0M** | 0.11 | 2.1 |

Notes on the table:
- CPU latency is measured with ONNX Runtime on a laptop.
- EfficientNet-B0 has 15x fewer parameters, 11x fewer FLOPs and is 2.7x faster than CLIP on CPU.
- MobileNetV3-S has 43x fewer parameters, 79x fewer FLOPs and is 13x faster on CPU (4.9x faster on the Mac GPU at
  batch 32).
- TinyCLIP was trained on 15M image-text pairs and uses its own text tower. It's a reference point, not a like-for-like
  competitor.

**Loss ablation.** MobileNetV3-S, R@1 i2t / t2i:

| Loss | COCO | Flickr30k | Seeds |
|---|---|---|---|
| cos only | 25.1 / 22.0 | 16.2 / 14.3 | 1 |
| con only | 39.6 / 31.6 | 25.1 / 19.8 | 3 |
| cos + con | 40.5 / 32.4 | 25.0 / 20.6 | 3 |
| cos + con + sim | 40.5 / 32.4 | 26.9 / 21.4 | 3 |

- Most of the gain comes from aligning the student to **CLIP's text space** (`con`). A con-only student sits far from
  CLIP's image embeddings (cosine 0.30) yet retrieves almost as well.
- `sim` adds nothing on COCO and a small, consistent gain on Flickr30k (+1.9 / +0.8). With 3 seeds, this is tentative.

**Why is transfer weak? Data scaling and data variety.** MobileNetV3-S, % of CLIP R@1 retained, 3 seeds per row:

| Training data | COCO i2t | COCO t2i | Flickr i2t | Flickr t2i |
|---|---|---|---|---|
| COCO 5K | 42 | 48 | 22 | 26 |
| COCO 10K | 50 | 58 | 27 | 32 |
| COCO 20K | 59 | 66 | 34 | 36 |
| COCO 10K + CC3M 10K (web images) | 52 | 58 | 32 | 34 |
| COCO 20K + CC3M 20K (web images) | 59 | 64 | **38** | **39** |

![Transfer](paper/figs/fig_transfer.png)

- More COCO data helps both test sets and has not levelled off by 20K images. But the COCO-minus-Flickr gap does **not**
  shrink: it grows from 20 to 23 to 25 points for i2t.
- Adding web images (CC3M) helps transfer more than in-domain accuracy, but only modestly. The students still keep only
  38–39% on Flickr30k, against 72–79% for TinyCLIP.
- Conclusion: the weak transfer is only partly explained by data size and variety. It's still an open problem.

---

## Cascade retrieval

For text-to-image retrieval:
1. The student scores all N = 1,000 gallery images.
2. Only the top K go on to the next step.
3. CLIP re-scores just those K images.

With nothing precomputed, the cost per query is `N x F_student + K x F_CLIP`, against `N x F_CLIP` for CLIP alone.
Results are the mean over 3 seeds. CLIP alone gets 48.8 t2i R@1 on COCO and 58.8 on Flickr30k.

| Student | K | COCO recall@K | COCO cascade R@1 (% of CLIP) | Flickr30k recall@K | Flickr30k cascade R@1 (% of CLIP) | Image-encoder GFLOPs vs CLIP |
|---|---|---|---|---|---|---|
| MobileNetV3-S | 20 | 90.4 | 48.3 (99%) | 70.2 | 50.8 (86%) | **0.03x** |
| MobileNetV3-S | 50 | 97.2 | 48.6 (100%) | 83.5 | 55.6 (95%) | 0.06x |
| MobileNetV3-S | 100 | 98.9 | 48.7 (100%) | 91.0 | 57.5 (98%) | 0.11x |
| EfficientNet-B0 | 20 | 95.1 | 49.0 (101%) | 81.6 | 55.6 (95%) | 0.11x |
| EfficientNet-B0 | 50 | 98.8 | 48.8 (100%) | 90.8 | 57.7 (98%) | 0.14x |
| EfficientNet-B0 | 100 | 99.5 | 48.8 (100%) | 95.3 | 58.3 (99%) | 0.19x |

- On COCO, MobileNetV3-S with K = 20 recovers **99%** of CLIP's t2i R@1 on its own scale of 67%. That costs 287 instead of
  8,725 GFLOPs per query, and the measured CPU latency is 0.10x of CLIP's.
- Under transfer the shortlist is less reliable, so a larger K is needed. With K = 50, Flickr30k recovers 95–98%.
- The 101% on COCO is within noise and is not evidence that the cascade beats CLIP.
- The saving applies to one-off text-to-image queries when the gallery's CLIP embeddings aren't stored. It doesn't apply
  to image-to-text retrieval.

---

## Text-tower distillation and a fully small model

**Text student.**
- A 6-layer causal transformer: width 256, 4 heads, FFN 1024, reads the end-of-text token, then a linear map to 512.
- Its token and position embeddings are initialised from a PCA projection of CLIP's embeddings.
- **17.5M parameters**, against 63.4M for CLIP's text tower.
- Trained on 100K COCO and 50K CC3M captions with a cosine loss to CLIP's text embedding plus InfoNCE against CLIP image
  embeddings.

Single seed for every row:

| Image encoder / text encoder | Total params | COCO retained (i2t / t2i) | Flickr30k retained (i2t / t2i) |
|---|---|---|---|
| CLIP / CLIP | 151.3M | 100 / 100 | 100 / 100 |
| CLIP image / text student | 105.4M | 91 / 96 | 67 / 66 |
| MobileNetV3-S / CLIP text | 65.5M | 58 / 67 | 35 / 36 |
| **MobileNetV3-S / text student** | **19.6M (7.7x smaller)** | 41 / 53 | 20 / 23 |
| MobileNetV3-S (COCO + CC3M) / text student | 19.6M | 41 / 52 | 22 / 23 |

The text student is usable in-domain, but it compounds the transfer loss.

---

## Claims supported and not supported

**Supported:**
- Graph augmentation gave no reliable gain on top of CLIP, in any tested setting, with short or long text.
- Distillation keeps 75 / 88% (EfficientNet-B0) and 59 / 66% (MobileNetV3-S) of CLIP's COCO R@1, with 15x and 43x fewer
  parameters.
- Most of the distillation benefit comes from the contrastive loss against CLIP's text embeddings.
- Student plus CLIP re-ranking of the top 20 recovers 99% of CLIP's COCO t2i R@1 at 3% of the image-encoder FLOPs.

**Not supported:**
- "The student matches or replaces CLIP": it doesn't at R@1, and transfer is weak.
- "The students beat TinyCLIP": they don't, except slightly at COCO t2i, which is an in-domain effect.
- "The cascade beats CLIP", or any saving for image-to-text retrieval.
- "Graphs can never help": only the tested settings are ruled out.

---

## Limitations

- One teacher (CLIP ViT-B/32), at most 40K training images for the image students, and one laptop for all measurements.
- COCO uses 10 random 1K splits of our own, not the Karpathy 5-fold test. Flickr30k uses one standard 1K gallery.
- The text student and the Urban1K pilot are single runs. The cos-only ablation has 1 seed.
- The graph tests use 5K images and shallow fusion. The long-text pilot is training-free.
- Latency is from a single laptop, and the cascade's saving depends on the deployment scenario.

## Future work

1. **Long-text distillation:** use Long-CLIP as the teacher and long captions such as ShareGPT4V to train small long-text
   students, then test them on Urban1K and use them as the cascade's first stage.
2. Larger and more varied training data, with multiple seeds and a same-size COCO-only control, to close the transfer gap.
3. Standard Karpathy splits and a comparison with MobileCLIP.
4. Measured end-to-end latency on a mobile device.

---

## Repository structure

| Path | Contents |
|---|---|
| `phase_1_5k_poc/scripts/` | All experiment scripts, numbered in order. `1`–`16`: graph experiments (Part A). `17`–`28`: distillation and data studies (Part B). `29`–`31`: cascade. `33`–`34`: text student and the fully small model. `35`: long-text pilot (Part C) |
| `phase_1_5k_poc/results/` | Result JSONs and tables. `distill/` holds `RESULTS_TABLES.md`, `CASCADE_*`, `SCALING_TABLE.md`, `VARIETY_TABLE.md`, `SMALL_MODEL_TABLE.md` and the plots. `longtext/` holds the Urban1K pilot |
| `FINAL_RESULTS.md` | The authoritative, detailed results summary |
| `MTP_GUIDE_SUMMARY.md` | A longer narrative of the whole project |
| `paper/` | IEEE-format paper draft (`main.tex`, `refs.bib`, figures) |
| `MTP_Study_Guide.pdf` | A 31-page detailed study guide |
| `MTP_Guide_Presentation.pptx` | A 35-slide presentation for the guide |
| `study_guide/`, `deck/` | Scripts that build the PDF and the presentation |
| `models/`, `utils/`, root `*.py` | Early Week 1–2 prototypes, superseded by `phase_1_5k_poc/` |

Large files are not in the repository: model checkpoints, feature caches, datasets and teacher caches. Scripts regenerate
them, and caches go to `~/mtp_cache`.

## How to reproduce

Requirements: Python 3, PyTorch, `transformers`, `torchvision`, `spacy` (with `en_core_web_sm`), `onnxruntime` and
`matplotlib`. Data: COCO 2014 in `../clip_models/data/coco` (next to this folder). Flickr30k, CC3M, Urban1K and the
model weights are downloaded from Hugging Face.

```bash
cd phase_1_5k_poc/scripts
python3 18_cache_teacher.py                 # cache CLIP teacher embeddings (run once)
python3 19_distill_train.py --help          # train a student (see the options)
python3 24_eval_5caption.py                 # COCO 5-caption evaluation
python3 25_eval_flickr30k.py                # Flickr30k transfer
python3 29_eval_cascade.py                  # cascade on COCO
python3 35_longtext_graph_pilot.py          # Urban1K long-text graph pilot
```

The graph experiments are `10_extract_clip_features.py` → `11_graph_test_pretrained.py` (caption KB),
`12_build_vg_kb.py` → `13_graph_test_vg.py` (Visual Genome) and `14_extract_backbone_features.py` →
`16_graph_test_weak_backbones.py` (weak backbones).
