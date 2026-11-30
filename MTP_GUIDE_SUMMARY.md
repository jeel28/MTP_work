# MTP Guide Summary: Graph augmentation vs. efficient multimodal retrieval

> **Updated Nov 9, 2026.** Sections 1-5 (the graph negative result) are unchanged. Section 6 and the conclusion
> (sections 7-8) were rewritten after the CLIP-to-MobileNet/EfficientNet distillation study was completed.
> The authoritative, up-to-date summary of all results is `FINAL_RESULTS.md`; distillation tables and plots are in
> `phase_1_5k_poc/results/distill/`.

## 1. Research question and plan

The original problem was simple:
- can graph-based semantic augmentation improve image-caption retrieval enough to justify a larger-scale paper and deployment story?

The planned workflow was intentionally conservative:
1. test on a 5K COCO subset first
2. use strong controls and ablations
3. only move to 82K if the graph method shows a real positive signal

This was the correct research-safe strategy. We followed it and the evidence did not support a strong graph gain.

## 2. What was implemented

### Core project structure
- project skeleton and workflow built for the 5K proof-of-concept
- scripts, models, configs, logs, and result storage organized under `phase_1_5k_poc`
- metrics tracking for model size, FLOPs, and inference cost

### Models implemented
- CLIP from scratch baseline
- MobileNetV3-Small baseline
- EfficientNet-B0 baseline
- graph fusion module
- evaluation and benchmarking utilities

### Experimental scripts created
- CLIP baseline training
- graph benchmark on pretrained features
- richer graph KB using Visual Genome
- weak-backbone graph test
- efficiency study
- direct MobileNet-to-CLIP distillation prototype

## 3. Important engineering findings

We encountered several real issues during the project, and these were fixed before trusting results:
- broken relative imports and path assumptions
- dataset path mismatches
- evaluation failure due to uneven last-batch size
- concatenation bug in evaluation
- inconsistent model output handling across scripts

These were not minor issues; they directly affected scientific validity. Fixing them was necessary before any meaningful conclusion.

## 4. Main results: what actually happened

### 4.1 CLIP baseline on 5K: weak from-scratch training

The direct from-scratch CLIP baseline did not learn strongly under the 5K setup.

Result from `clip_baseline.json`:
- training time: ~1469s (~24.5 min)
- top1 accuracy: 0.10%
- top5 accuracy: 1.10%
- best validation accuracy: 0.20%

This means the from-scratch CLIP setting was not strong enough to support a positive graph story. It was not a good basis for claiming graph benefit.

### 4.2 Graph benchmark on 5K: no consistent gain

Result summary from `graph_test_5k.json`:

| Setting | i2t R@1 | i2t R@5 | t2i R@1 |
|---|---:|---:|---:|
| zero-shot CLIP | 52.44 | 81.14 | 48.84 |
| baseline head | 50.23 | 80.76 | 50.55 |
| baseline MLP | 48.96 | 80.33 | 50.45 |
| random graph | 49.86 | 81.35 | 51.21 |
| flat graph | 48.99 | 81.19 | 50.41 |
| retrieved graph | 49.61 | 80.90 | 50.69 |

Takeaway:
- graph retrieval was not consistently better than the baseline or control conditions
- some graph variants were close to random control
- no stable positive signal emerged

Paired comparisons also showed the same trend:
- retrieved graph vs baseline head: i2t R@1 mean difference = -0.62, wins = 1/10
- retrieved graph vs baseline MLP: i2t R@1 mean difference = +0.65, wins = 8/10
- but this is not a strong, consistent advantage across all metrics and settings

This is not a convincing graph-boost result.

### 4.3 Richer scene-graph benchmark (Visual Genome): still negative

Result summary from `graph_test_vg_5k.json`:

| Setting | i2t R@1 | i2t R@5 | t2i R@1 |
|---|---:|---:|---:|
| zero-shot CLIP | 52.00 | 79.80 | 47.92 |
| baseline head | 49.59 | 80.77 | 48.26 |
| baseline MLP | 48.68 | 80.16 | 48.21 |
| random graph | 49.14 | 80.54 | 48.33 |
| flat graph | 48.45 | 80.11 | 48.79 |
| retrieved graph | 48.95 | 80.45 | 48.66 |
| oracle graph | 49.31 | 80.49 | 48.36 |

Takeaway:
- richer graph KB did not help meaningfully
- graph-retrieved performance remained near the baseline and control groups
- the heavy graph setup still failed to produce a clear improvement

### 4.4 Weak-backbone graph test: strongest negative evidence

Result summary from `graph_test_weak_backbones_5k.json`:

| Model | Setting | i2t R@1 | t2i R@1 |
|---|---|---:|---:|
| MobileNetV3-Small | baseline head | 17.18 | 18.03 |
| MobileNetV3-Small | baseline MLP | 17.08 | 18.12 |
| MobileNetV3-Small | random graph | 17.12 | 18.35 |
| MobileNetV3-Small | flat graph | 17.36 | 18.45 |
| MobileNetV3-Small | retrieved graph | 17.20 | 18.24 |
| MobileNetV3-Small | oracle graph | 17.94 | 18.50 |

The differences are tiny and not practically meaningful.

This is the clearest experimental signal: graph augmentation is not providing a strong gain even under controlled conditions and on a weaker backbone.

### 4.5 Efficiency study (first version; superseded by the distillation study in section 6)

> Note: the MobileNet / EfficientNet accuracies in this table (17-20% R@1) come from frozen
> ImageNet-pretrained backbones with only a small trained MLP head (`scripts/15_efficiency_study.py`), with no
> distillation and no fine-tuning of the backbone, so they are weak baselines. The distilled students in section 6
> reach 31-43% R@1. Parameter counts below are the backbone only; the full distilled image towers are
> 2.04M (MobileNetV3-S) and 5.84M (EfficientNet-B0) including the projection head. The MPS latency compares
> models at batch size 1 on one machine and should not be read as a general speed-up claim (see section 6 for
> CPU and batch-32 numbers).

Result summary from `efficiency_study_5k.json`:

| Backbone | i2t R@1 | i2t R@5 | t2i R@1 |
|---|---:|---:|---:|
| CLIP zero-shot | 52.00 | 79.80 | 47.92 |
| CLIP trained head | 39.38 | 72.82 | 39.55 |
| MobileNetV3-Small | 17.08 | 45.55 | 18.30 |
| EfficientNet-B0 | 20.42 | 51.59 | 21.10 |

Cost summary from `backbone_costs.json`:

| Model | Params | FLOPs/image | Latency (MPS, ms/img) |
|---|---:|---:|---:|
| MobileNetV3-Small | 0.93M | 0.11B | 0.83 |
| EfficientNet-B0 | 4.01M | 0.77B | 4.01 |
| CLIP ViT-B/32 | 87.85M | 8.72B | 4.33 |

Takeaway:
- CLIP is much better in accuracy but significantly heavier
- MobileNet and EfficientNet are much cheaper to run
- for latency-sensitive deployment, the cost difference is substantial
- this is a real practical opportunity even though accuracy is lower

## 5. Why 82K was not run

This was a deliberate decision based on the evidence.

We did not scale to 82K because:
- the 5K graph experiments already showed no clear positive signal
- the graph claim was not strong enough to justify the larger run
- from-scratch CLIP was weak on 5K itself
- the project would not be scientifically honest to scale a method that was not showing benefit

This was the correct decision.

## 6. Distillation study: CLIP -> MobileNetV3-Small / EfficientNet-B0

The first distillation prototype called CLIP inside every training batch and was too slow. It was redone with a cached
teacher (CLIP is run once, never during training).

### 6.1 Setup
- Teacher: frozen CLIP ViT-B/32. The CLIP text tower stays frozen, so only the image tower is replaced by the student.
- Student: ImageNet-pretrained backbone + MLP head (feat -> 1024 -> GELU -> 512), L2-normalised.
- Data: 20,000 COCO `train2014` images for training and 1,000 held-out `train2014` images for choosing the best epoch.
  Teacher image embeddings and CLIP caption embeddings (5 per image) are cached once (`scripts/18_cache_teacher.py`).
- Losses: `cos` (match teacher image embedding), `con` (InfoNCE between student image and cached caption embeddings),
  `sim` (KL between teacher and student in-batch similarity distributions).
- Training: AdamW lr 5e-4, batch 128, 15 epochs, cosine schedule, flip augmentation (`scripts/19_distill_train.py`).
- Test: the same 5,000 `val2014` images and 10 random 1,000-image splits as the graph experiments, 1000-way retrieval,
  first caption only. The student never sees `val2014`.

### 6.2 Results (R@K %, mean over 10 test splits; +- = std across seeds)

| Model | seeds | i2t R@1 | i2t R@5 | t2i R@1 | t2i R@5 |
|---|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | - | 51.9 | 79.7 | 47.9 | 76.4 |
| MobileNetV3-S, cos only | 1 | 19.3 | 49.2 | 21.1 | 52.2 |
| MobileNetV3-S, con only | 3 | 30.4 +- 0.6 | 64.4 +- 0.6 | 31.3 +- 0.3 | 64.9 +- 0.8 |
| MobileNetV3-S, cos+con | 3 | 31.6 +- 0.6 | 65.6 +- 0.2 | 32.0 +- 0.2 | 65.9 +- 0.2 |
| MobileNetV3-S, cos+con+sim | 3 | 31.5 +- 0.2 | 65.0 +- 0.1 | 32.2 +- 0.3 | 65.3 +- 0.2 |
| EfficientNet-B0, cos+con+sim | 3 | 40.0 +- 0.3 | 74.4 +- 0.2 | 42.4 +- 0.4 | 75.9 +- 0.4 |

Full tables (including R@10, % of CLIP retained, training cost): `phase_1_5k_poc/results/distill/RESULTS_TABLES.md`.

What the results show:
- The contrastive loss (`con`) is what makes retrieval work: +12 points R@1 over `cos` alone, and con-only already
  reaches 30.4 / 31.3. Adding `cos` on top gives only +1.2 / +0.7 points (positive in all 3 seeds and on all 6
  metrics, so consistent but small). A con-only student sits far from CLIP's image embeddings (cosine 0.30) and still
  retrieves almost as well, so the right description is "aligning a small image tower to CLIP's text space", with
  image-embedding imitation as a minor extra. (MobileNet only; not run for EfficientNet-B0.) `cos` alone fits the
  teacher embeddings best (cosine 0.84) but retrieves worst, so matching image embeddings is not enough.
- `sim` on top of cos+con gives no gain (3 seeds each): R@1 is the same within noise, and R@5 is slightly lower with
  `sim` (about 0.6 points).
- A larger backbone matters more than the loss choice: EfficientNet-B0 retains 77% (i2t) and 89% (t2i) of CLIP R@1.
- Seed-to-seed variation is small: standard deviation under 0.7 points for MobileNet and under 0.5 points for
  EfficientNet-B0 (3 seeds each).

### 6.3 Efficiency (image tower only; the text tower is the same frozen CLIP in every case)

| Model | Params | Size fp32 | GFLOPs/img | CPU ONNX Runtime, batch 1 | MPS batch 32 (ms/img) |
|---|---|---|---|---|---|
| CLIP ViT-B/32 | 87.9M | 351 MB | 8.73 | 27.1 ms | 4.28 |
| EfficientNet-B0 | 5.84M | 23 MB | 0.77 | 9.9 ms (2.7x faster) | 3.94 |
| MobileNetV3-Small | 2.04M | 8 MB | 0.11 | 2.1 ms (13x faster) | 0.88 |

Caveats for these numbers (`scripts/20_benchmark_efficiency.py`, `scripts/21_benchmark_onnx_cpu.py`):
- Size and FLOPs reductions are exact: 43x / 79x for MobileNet, 15x / 11x for EfficientNet.
- Latency was measured on one machine (Apple silicon laptop), not on a phone or embedded device.
- PyTorch's own CPU backend runs the students slower than CLIP (depthwise convolutions are slow there), so the CPU
  speed-up only appears with ONNX Runtime. At batch 32, CLIP is faster in PyTorch (7.1 ms/img) than in ONNX Runtime,
  so against CLIP's best CPU number the batch-32 speed-up is about 5x for MobileNet and about 1.2x for EfficientNet.
- EfficientNet-B0 is mainly a size win, not a large speed win.

### 6.4 Additional evaluations (Nov 14): 5-caption protocol, TinyCLIP reference, Flickr30k transfer

Scripts `23_eval_reference_model.py`, `24_eval_5caption.py`, `25_eval_flickr30k.py`; tables 5-7 in `RESULTS_TABLES.md`.
R@1 / R@5 in %, mean over seeds (students) with the CLIP text tower; TinyCLIP uses its own text tower and is zero-shot.

| Model | COCO 5-cap i2t R@1 / R@5 | COCO 5-cap t2i R@1 / R@5 | Flickr30k i2t R@1 / R@5 | Flickr30k t2i R@1 / R@5 |
|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | 69.0 / 90.3 | 48.8 / 77.7 | 78.8 / 94.9 | 58.8 / 83.5 |
| TinyCLIP ViT-8M/16 (reference) | 59.6 / 85.3 | 41.3 / 72.3 | 61.9 / 86.2 | 42.6 / 71.5 |
| EfficientNet-B0 (3 seeds) | 51.7 / 81.9 | 43.0 / 76.5 | 38.0 / 64.1 | 32.6 / 61.1 |
| MobileNetV3-S, cos+con+sim (3 seeds) | 40.5 / 72.1 | 32.4 / 65.8 | 26.9 / 50.3 | 21.4 / 46.4 |
| MobileNetV3-S, cos+con (3 seeds) | 40.5 / 71.6 | 32.4 / 66.1 | 25.0 / 49.3 | 20.6 / 45.0 |
| MobileNetV3-S, con only (3 seeds) | 39.6 / 70.4 | 31.6 / 65.0 | 25.1 / 49.3 | 19.8 / 44.0 |
| MobileNetV3-S, cos only (1 seed) | 25.1 / 55.2 | 22.0 / 52.2 | 16.2 / 36.4 | 14.3 / 35.3 |

- **5-caption protocol:** the standard way to report COCO retrieval. Model ordering and the loss-ablation conclusions
  are unchanged; retention is 75% / 88% (EfficientNet-B0) and 59% / 66% (MobileNetV3-S). My splits are 10 random
  1K splits, not the Karpathy 5-fold 1K test.
- **TinyCLIP reference** (image tower 8.28M parameters, 33 MB, 3.18 GFLOPs): better than EfficientNet-B0 at i2t R@1,
  slightly worse at t2i R@1. It is a reference point only: it was trained on 15M YFCC pairs and is zero-shot on COCO,
  while the students were trained in-domain on 20K COCO images. Its latency was measured with PyTorch only.
- **Flickr30k transfer (negative result):** the COCO-trained students keep much less of CLIP's R@1 on Flickr30k
  (EfficientNet-B0 48% / 55%, MobileNetV3-S 34% / 36%) than on COCO, while TinyCLIP keeps 79% / 72%. On Flickr30k `sim` gives a small consistent gain over cos+con
  (+1.9 i2t R@1, +0.8 t2i R@1), which it did not give on COCO; with 3 seeds this is tentative.
- **Data scaling (MobileNetV3-S, cos+con+sim, 3 seeds, `26_eval_scaling.py`, `fig_scaling.png`):** training on 5K / 10K /
  20K images gives COCO R@1 retention (i2t, t2i) of 42/48, 50/58, 59/66 % and Flickr30k retention of 22/26, 27/32,
  34/36 %. More data helps both datasets and neither curve has levelled off, so the students are data-limited. But the
  COCO-minus-Flickr retention gap does not shrink (i2t 20 -> 23 -> 25 points, t2i 22 -> 26 -> 30), so the small training
  set alone does not explain the weak transfer; the cause is still open (COCO-only training is a candidate). Caveats:
  epochs were fixed at 15, so fewer images also meant fewer optimiser steps (585 / 1170 / 2340); only MobileNetV3-S;
  only a 4x range of data.
- **Variety experiment (MobileNetV3-S, cos+con+sim, 3 seeds, `27_cache_cc3m.py`, `28_eval_variety.py`, `fig_variety.png`):**
  adding 10K web-style CC3M images to 10K COCO images (20K total, same steps as COCO 20K) gives Flickr30k R@1 retention of
  32% / 34% (i2t / t2i), against 27% / 32% for COCO 10K and 34% / 36% for COCO 20K. So variety helps transfer (higher in all
  3 seeds than COCO 10K) but not as much as the same number of extra COCO images, and it barely helps on COCO itself (i2t
  +1.2, t2i -0.1). The COCO-minus-Flickr retention gap shrinks only a little (23 / 26 points for COCO 10K, 20 / 24 for the
  mix, 25 / 30 for COCO 20K). A larger run (option C: 20K COCO + 20K CC3M, 40K images, twice the optimiser steps) reaches
  38% / 39% retention on Flickr30k (+3.2 i2t R@1, +1.5 t2i R@1 over COCO 20K) with COCO in-domain flat (i2t +0.4, t2i -1.0);
  the CC3M gain is about the same at 10K and 20K CC3M images, and option C has no COCO-only 40K control (only about 28K
  COCO train images are available locally), so its gain mixes variety with more data and training. Caveats: only 10K-20K
  CC3M images, noisy captions, CC3M may resemble Flickr30k more than COCO does (so this cannot separate "variety in
  general" from "this dataset"), possible small CC3M-Flickr overlap not ruled out, MobileNetV3-S only. The students still
  keep only 32-39% of CLIP's Flickr30k R@1, against 72-79% for TinyCLIP.

## 7. Final conclusion

### What is clearly supported by the results
- Graph-based semantic augmentation did not provide consistent gains in this setup. Richer graph sources did not
  change that, and random / flat / oracle-graph controls perform about the same as retrieved graphs.
- A CLIP image tower can be distilled into a much smaller network using cached teacher embeddings. The best student
  keeps 77-89% of CLIP R@1 (and 99% and 101% of CLIP's t2i R@5 / R@10) with 15x fewer parameters; the smallest
  keeps 61-67% of R@1 with 43x fewer parameters and 13x lower CPU latency at batch 1. This is an in-domain (COCO)
  result: on Flickr30k the same students keep only 34-55% of CLIP's R@1 (section 6.4), so the claim is not
  "a general CLIP replacement".

### Limitations
- Training on one dataset (COCO), one teacher (CLIP ViT-B/32), 20K training images; weak transfer to Flickr30k, which
  more COCO data (5K -> 20K) did not fix and 10K-20K extra CC3M images only partly improved (section 6.4).
- The TinyCLIP comparison is a single zero-shot reference with different training data and text tower; its latency is
  PyTorch only.
- The cos-only ablation has a single seed (the other configurations have 3).
- Only the image tower is distilled; the text tower is not compressed.
- Latency measured on one laptop only.

## 8. Short statement for the guide meeting

We first tested whether graph-based semantic augmentation improves image-caption retrieval. Across 5K COCO and
Visual Genome settings, with random, flat and oracle-graph controls and 10 seeds, it did not give a reliable
improvement, so we did not scale to 82K. We then showed that a CLIP image encoder can be distilled into a compact
student using cached teacher embeddings. With a contrastive distillation loss, EfficientNet-B0 (15x smaller) retains
77% and 89% of CLIP R@1 (i2t, t2i), and MobileNetV3-Small (43x smaller, 13x faster on CPU at batch 1) retains 61%
and 67%. Most of the benefit comes from the contrastive alignment to CLIP's text embeddings (con-only 30-31% R@1); pure
image-embedding matching gives only 19-21% R@1 and adds just about one point on top of the contrastive loss.
The results hold under the standard 5-caption COCO protocol. A published small CLIP (TinyCLIP-8M, zero-shot) is a
useful reference: it is ahead at i2t R@1, while EfficientNet-B0 is slightly ahead at t2i R@1 in-domain. On Flickr30k,
however, the COCO-trained students keep only 34-55% of CLIP's R@1 (TinyCLIP keeps 72-79%), so the claim is limited
to in-domain retrieval. A data-scaling run (5K / 10K / 20K images) shows that more COCO data improves both COCO and
Flickr30k results, but the gap between them does not shrink, so more COCO data alone is unlikely to fix transfer. Adding
web-style CC3M images (10K or 20K) helps Flickr30k transfer modestly (up to 38% / 39% of CLIP's R@1 retained, with no loss
on COCO), but less than the same number of extra COCO images does per image, so data variety explains only part of the
gap; the students still keep well under half of CLIP's Flickr30k R@1 (TinyCLIP keeps 72-79%).
