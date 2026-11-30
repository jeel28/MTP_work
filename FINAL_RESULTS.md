# FINAL RESULTS (authoritative summary, updated Nov 14, 2026)

If any other document in this folder disagrees with this file or with the raw result JSONs, this file and the JSONs win.
The project has two parts: a negative result on graph augmentation, and a positive in-domain result on distilling CLIP
(with a documented transfer limitation: the students trained on COCO lose a lot on Flickr30k, see Part B2).

## Part A. Graph augmentation: negative result

- Question: does adding graph-based semantic information to image-caption retrieval give a real gain?
- Evidence (all in `phase_1_5k_poc/results/`, details in `MTP_GUIDE_SUMMARY.md` sections 4-5):
  - COCO 5K graph benchmark, Visual Genome scene-graph benchmark and a weak-backbone test.
  - Controls: random graph, flat graph, oracle graph, MLP-without-graph. 10 seeds, paired comparisons.
  - Result: retrieved graphs perform about the same as the controls; no reliable gain, so the 82K run was not done.
- The honest conclusion is "no gain from graphs in this setup", not "graphs can never help".

## Part B. CLIP distillation: positive in-domain result

### B1. Main result (COCO, 1-caption protocol)

Student image towers distilled from frozen CLIP ViT-B/32 using cached teacher embeddings (20K COCO train2014 images,
15 epochs). The CLIP text tower is unchanged. Test: 5,000 COCO val2014 images, 10 random 1,000-image splits,
1000-way retrieval with the first caption.

| Model | i2t R@1 | t2i R@1 | % of CLIP R@1 (i2t, t2i) | Params | Size fp32 | CPU latency, batch 1 (ONNX Runtime) |
|---|---|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | 51.9 | 47.9 | 100, 100 | 87.9M | 351 MB | 27.1 ms |
| EfficientNet-B0, 3 seeds | 40.0 +- 0.3 | 42.4 +- 0.4 | 77, 89 | 5.84M | 23 MB | 9.9 ms |
| MobileNetV3-Small, 3 seeds | 31.5 +- 0.2 | 32.2 +- 0.3 | 61, 67 | 2.04M | 8 MB | 2.1 ms |

Loss ablation (MobileNetV3-Small, R@1 i2t / t2i): cos only 19.3 / 21.1 (1 seed); con only 30.4 +- 0.6 / 31.3 +- 0.3
(3 seeds); cos+con 31.6 +- 0.6 / 32.0 +- 0.2 (3 seeds); cos+con+sim 31.5 +- 0.2 / 32.2 +- 0.3 (3 seeds). At R@5, cos+con is slightly better than cos+con+sim
(65.6 vs 65.0 i2t, 65.9 vs 65.3 t2i).

### B2. Additional evaluations (Nov 14): 5-caption protocol, published reference model, Flickr30k transfer

All numbers are in `RESULTS_TABLES.md` (Tables 5-7) and the JSONs listed below. Students always use CLIP's frozen text
tower; "+-" is the std across 3 seeds.

**(a) COCO, standard 5-caption protocol** (same 10 splits x 1000 images; 5000 captions per split; i2t counts a hit if any
of the 5 captions is in the top-K). The ordering of models and the ablation conclusions do not change.

| Model | i2t R@1 | i2t R@5 | t2i R@1 | t2i R@5 | % of CLIP R@1 (i2t, t2i) |
|---|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | 69.0 | 90.3 | 48.8 | 77.7 | 100, 100 |
| TinyCLIP ViT-8M/16, zero-shot (reference) | 59.6 | 85.3 | 41.3 | 72.3 | 86, 85 |
| EfficientNet-B0 | 51.7 +- 0.5 | 81.9 +- 0.1 | 43.0 +- 0.1 | 76.5 +- 0.3 | 75, 88 |
| MobileNetV3-S, cos+con+sim | 40.5 +- 0.6 | 72.1 +- 0.3 | 32.4 +- 0.2 | 65.8 +- 0.1 | 59, 66 |
| MobileNetV3-S, cos+con | 40.5 +- 0.3 | 71.6 +- 0.5 | 32.4 +- 0.3 | 66.1 +- 0.1 | 59, 66 |
| MobileNetV3-S, con only | 39.6 +- 1.0 | 70.4 +- 0.6 | 31.6 +- 0.3 | 65.0 +- 0.5 | 57, 65 |
| MobileNetV3-S, cos only (1 seed) | 25.1 | 55.2 | 22.0 | 52.2 | 36, 45 |

Notes: my 10 random 1K splits are not the Karpathy 5-fold 1K test, so do not present these as identical to published
tables. The built-in sanity check re-computes the 1-caption CLIP numbers (i2t R@1 52.00 vs 51.95 earlier, t2i R@1
47.86, identical); the 0.05 difference is numerical noise from re-embedding on MPS.

**(b) TinyCLIP ViT-8M/16 as a reference point** (`wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M`, own text tower, zero-shot).
Image tower 8.28M parameters, 33 MB, 3.18 GFLOPs; text tower 15.2M parameters. 1-caption COCO: i2t R@1 44.6,
t2i R@1 39.9. It is better than EfficientNet-B0 at i2t R@1 (59.6 vs 51.7 in the 5-caption protocol) and slightly worse
at t2i R@1 (41.3 vs 43.0). It is a reference, not a competition: TinyCLIP was trained on 15M YFCC pairs and is
zero-shot on COCO, while the students were trained on 20K COCO images and tested on COCO (in-domain advantage). Its
latency was measured with PyTorch only (CPU 15.3 ms at batch 1, MPS 2.9 ms/img at batch 32), so it is not directly
comparable with the ONNX Runtime CPU numbers of the students.

**(c) Flickr30k transfer** (Karpathy test split, 1000 images x 5 captions, one 1K gallery, 5-caption protocol; students
trained on COCO only; nothing trained or tuned on Flickr30k).

| Model | i2t R@1 | i2t R@5 | t2i R@1 | t2i R@5 | % of CLIP R@1 (i2t, t2i) |
|---|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | 78.8 | 94.9 | 58.8 | 83.5 | 100, 100 |
| TinyCLIP ViT-8M/16, zero-shot | 61.9 | 86.2 | 42.6 | 71.5 | 79, 72 |
| EfficientNet-B0 | 38.0 +- 1.4 | 64.1 +- 0.8 | 32.6 +- 0.4 | 61.1 +- 0.2 | 48, 55 |
| MobileNetV3-S, cos+con+sim | 26.9 +- 0.9 | 50.3 +- 0.3 | 21.4 +- 0.0 | 46.4 +- 0.1 | 34, 36 |
| MobileNetV3-S, cos+con | 25.0 +- 0.6 | 49.3 +- 0.8 | 20.6 +- 0.3 | 45.0 +- 0.5 | 32, 35 |
| MobileNetV3-S, con only | 25.1 +- 0.6 | 49.3 +- 0.4 | 19.8 +- 0.3 | 44.0 +- 0.7 | 32, 34 |
| MobileNetV3-S, cos only (1 seed) | 16.2 | 36.4 | 14.3 | 35.3 | 21, 24 |

This is a negative transfer result and must be reported as such: the COCO-trained students keep far less of CLIP's
accuracy on Flickr30k (EfficientNet-B0 48% / 55%, MobileNetV3-S 34% / 36%) than on COCO (75% / 88% and 59% / 66%),
while the zero-shot TinyCLIP keeps 79% / 72%. The data-scaling run in B2d tested the obvious explanation (only 20K
training images) and only partly supports it. On Flickr30k, `sim` gives MobileNetV3-S a small but consistent
gain over cos+con (+1.9 i2t R@1, +0.8 t2i R@1, higher in all 3 seeds each), unlike on COCO where it gave none; with 3
seeds this is tentative.

**(d) Data scaling** (MobileNetV3-S, cos+con+sim, first 5K / 10K / 20K cached training images, 3 seeds each, 15 epochs;
`26_eval_scaling.py`, `SCALING_TABLE.md`, `fig_scaling.png`; 5-caption protocol; R@1 and % of CLIP R@1 retained).

| Train images | COCO i2t R@1 (retained) | COCO t2i R@1 (retained) | Flickr i2t R@1 (retained) | Flickr t2i R@1 (retained) |
|---|---|---|---|---|
| 5K | 29.1 +- 0.7 (42%) | 23.4 +- 0.2 (48%) | 17.2 +- 1.0 (22%) | 15.4 +- 0.2 (26%) |
| 10K | 34.8 +- 0.5 (50%) | 28.1 +- 0.2 (58%) | 21.4 +- 0.8 (27%) | 18.9 +- 0.4 (32%) |
| 20K | 40.5 +- 0.6 (59%) | 32.4 +- 0.2 (66%) | 26.9 +- 0.9 (34%) | 21.4 +- 0.0 (36%) |

- More data clearly helps both datasets, and neither curve has levelled off between 5K and 20K (about +4 to +6 R@1 per
  doubling of data on COCO i2t and Flickr i2t). So the students are data-limited, and more training data would very
  likely raise both numbers.
- But the transfer gap does NOT shrink with data in this range: the COCO-minus-Flickr difference in % of CLIP R@1
  retained goes from 20 to 23 to 25 points for i2t and from 22 to 26 to 30 points for t2i. So "20K images is why transfer is
  weak" is not supported by this experiment; the gap persists, and slightly widens, as COCO training data grows.
  With only three sizes and a 4x range, I cannot say whether it would close at much larger scale (TinyCLIP keeps 72-79%
  with 15M pairs).
- Caveat: epochs were fixed at 15, so fewer images also meant fewer optimiser steps (585 / 1170 / 2340), so "less data"
  and "less training" are mixed. The cos+con+sim configuration and MobileNetV3-S only; EfficientNet-B0 was not rerun.

**(e) Variety experiment: adding web-style data (Conceptual Captions, CC3M)** (MobileNetV3-S, cos+con+sim, 15 epochs,
3 seeds each; `27_cache_cc3m.py`, `28_eval_variety.py`, `VARIETY_TABLE.md`, `fig_variety.png`). "COCO 10K + CC3M 10K" uses
the same first 10K COCO images as the COCO-10K runs plus the first 10,000 images of CC3M (2 shards of
`pixparse/cc3m-wds`; 1 noisy web caption per image, repeated 5x in the cache), so it has the same number of images and
optimiser steps as COCO 20K. Flickr30k and COCO test sets were never trained on. 5-caption protocol.

| Training data | Flickr i2t R@1 (retained) | Flickr t2i R@1 (retained) | COCO i2t R@1 (retained) | COCO t2i R@1 (retained) |
|---|---|---|---|---|
| COCO 10K | 21.4 +- 0.8 (27%) | 18.9 +- 0.4 (32%) | 34.8 +- 0.5 (50%) | 28.1 +- 0.2 (58%) |
| COCO 10K + CC3M 10K | 25.1 +- 1.2 (32%) | 20.0 +- 0.3 (34%) | 36.0 +- 0.6 (52%) | 28.0 +- 0.3 (58%) |
| COCO 20K | 26.9 +- 0.9 (34%) | 21.4 +- 0.0 (36%) | 40.5 +- 0.6 (59%) | 32.4 +- 0.2 (66%) |
| COCO 20K + CC3M 20K (option C) | 30.1 +- 0.7 (38%) | 22.9 +- 0.6 (39%) | 40.9 +- 0.3 (59%) | 31.4 +- 0.1 (64%) |

Option C (40K images; 20K COCO + the first 20,000 CC3M images, 4 shards; 4,680 optimiser steps, twice COCO 20K) was added
later, with the same recipe and 3 seeds. A COCO-only 40K control does not exist (only about 28K COCO train images are
available locally), so C's gain over COCO 20K mixes "more variety" with "more data and twice the training steps".

- Option C: adding 20K CC3M images to COCO 20K raises Flickr30k R@1 by +3.2 (i2t) and +1.5 (t2i) over COCO 20K (R@5 +5.0 /
  +2.5), while COCO in-domain stays flat or drops slightly (i2t +0.4, t2i -1.0). The gap COCO-minus-Flickr retention is
  21 / 25 points for C against 25 / 30 for COCO 20K. The Flickr30k gain from CC3M data is about the same size at 10K and at
  20K CC3M images (+3.7 / +1.1 over COCO 10K, +3.2 / +1.5 over COCO 20K), i.e. it did not clearly grow when the CC3M
  amount doubled. Even so, the students retain only 38% / 39% of CLIP's Flickr30k R@1, against 72-79% for TinyCLIP.
- Adding 10K CC3M images gives a clear Flickr30k gain over COCO 10K (+3.7 i2t R@1, +1.1 t2i R@1; +4.5 / +2.8 at R@5),
  higher in all 3 seeds. Variety therefore does help transfer somewhat.
- It does not beat the same amount of extra COCO data on Flickr30k (COCO 20K: +5.5 / +2.5), and it barely helps
  in-domain (COCO i2t +1.2, t2i -0.1, against +5.7 / +4.3 for extra COCO data). So CC3M data is worth less per image
  than COCO data on both test sets, but proportionally more of its value shows up on Flickr30k.
- The COCO-minus-Flickr retention gap (i2t / t2i) is 23 / 26 points for COCO 10K, 20 / 24 for the mix and 25 / 30 for COCO
  20K:   the mix has the smallest gap, but only by 3-5 points. This is a modest, not a decisive, effect. After all of this
  the students still keep only 32-39% of CLIP's Flickr30k R@1, against 72-79% for TinyCLIP.
- Caveats: only 10K-20K CC3M images and one data source; CC3M captions are noisy; CC3M web photos may simply look more like
  Flickr30k than COCO does, so this cannot separate "variety in general" from "this particular dataset resembles
  Flickr30k"; a small overlap between CC3M and Flickr30k images cannot be ruled out; MobileNetV3-S only.

Files:
- Tables: `phase_1_5k_poc/results/distill/RESULTS_TABLES.md`
- Plots: `fig_loss_ablation.png`, `fig_learning_curves.png`, `fig_tradeoff.png` (same folder)
- Raw results: `mb_all_s{0,1,2}.json`, `eb0_all_s{0,1,2}.json`, `mb_cos_s0.json`, `mb_cos_con_s{0,1,2}.json`,
  `mb_con_s{0,1,2}.json`, `efficiency.json`, `efficiency_onnx_cpu.json`, `reference_clip_check.json`,
  `reference_tinyclip_8m.json`, `fivecap_results.json`, `flickr30k_results.json`, `mb_all_n{5000,10000}_s{0,1,2}.json`,
  `scaling_results.json`, `SCALING_TABLE.md`, `fig_scaling.png`, `mb_all_mixB_s{0,1,2}.json`, `mb_all_mixC_s{0,1,2}.json`, `variety_results.json`,
  `VARIETY_TABLE.md`, `fig_variety.png`
- Scripts: `phase_1_5k_poc/scripts/18_cache_teacher.py`, `19_distill_train.py`, `20_benchmark_efficiency.py`,
  `21_benchmark_onnx_cpu.py`, `22_aggregate_results.py`, `23_eval_reference_model.py`, `24_eval_5caption.py`,
  `25_eval_flickr30k.py`, `26_eval_scaling.py`, `27_cache_cc3m.py`, `28_eval_variety.py` (`19_distill_train.py` also gained
  optional `--extra-cache` / `--n-extra` arguments; defaults unchanged, so earlier results are reproducible)
- Data used outside the repo: Flickr30k test parquet (141.5 MB, `AnyModal/flickr30k`), TinyCLIP weights (about 94 MB) and
  four CC3M shards (about 1.9 GB, `pixparse/cc3m-wds`, shards 0000-0003) in the Hugging Face cache
  (`~/.cache/huggingface`); teacher/eval caches in `~/mtp_cache` (including `cc3m_10000.pt`, 1.63 GB, and
  `cc3m_20000.pt`, 3.26 GB).
- Logs: `phase_1_5k_poc/logs/`

### B3. Cascade retrieval: student shortlists, CLIP re-ranks (Nov 17; no training, saved checkpoints)

- Method: for text -> image (t2i), the distilled student scores all 1000 gallery images, keeps the top K, and CLIP
  re-scores only those K images (frozen CLIP text tower shared by both). Scripts: `29_eval_cascade.py` (COCO),
  `31_eval_cascade_flickr30k.py` (Flickr30k), `30_cascade_flops.py` (FLOPs). Tables: `CASCADE_TABLE.md`,
  `CASCADE_FLICKR30K_TABLE.md`, `CASCADE_FLOPS_TABLE.md`, raw numbers in `cascade_results.json` and
  `cascade_flickr30k_results.json` (all in `phase_1_5k_poc/results/distill/`). Logs: `cascade_eval.log`,
  `cascade_flickr30k_eval.log`.
- Protocol: COCO = 5-caption, 10 random 1K splits (as B2a), mean over 3 seeds; Flickr30k = standard 1K test, one gallery,
  mean over 3 seeds (std across seeds only). Sanity checks passed: K = 1000 reproduces CLIP-only exactly, and CLIP-only
  matches the earlier numbers (COCO 69.0 / 48.8, Flickr30k 78.8 / 58.8).
- Cost model: image-encoder cost of one query over N = 1000 images with nothing precomputed, N x F_student + K x F_clip,
  against N x F_clip (GFLOPs: CLIP 8.73, EfficientNet-B0 0.77, MobileNetV3-S 0.11). Text tower excluded (shared).

t2i R@1 (CLIP alone: COCO 48.8, Flickr30k 58.8). "% of CLIP" = cascade R@1 / CLIP R@1.

| Student | K | COCO recall@K | COCO cascade R@1 (% of CLIP) | Flickr30k recall@K | Flickr30k cascade R@1 (% of CLIP) | GFLOPs vs CLIP-only |
|---|---|---|---|---|---|---|
| MobileNetV3-S (student alone: COCO 32.4, Flickr 21.4) | 20 | 90.4 | 48.3 (99) | 70.2 | 50.8 (86) | 0.03x |
| MobileNetV3-S | 50 | 97.2 | 48.6 (100) | 83.5 | 55.6 (95) | 0.06x |
| MobileNetV3-S | 100 | 98.9 | 48.7 (100) | 91.0 | 57.5 (98) | 0.11x |
| EfficientNet-B0 (student alone: COCO 43.0, Flickr 32.6) | 20 | 95.1 | 49.0 (101) | 81.6 | 55.6 (95) | 0.11x |
| EfficientNet-B0 | 50 | 98.8 | 48.8 (100) | 90.8 | 57.7 (98) | 0.14x |
| EfficientNet-B0 | 100 | 99.5 | 48.8 (100) | 95.3 | 58.3 (99) | 0.19x |

- On COCO a small K is enough: MobileNetV3-S recovers 99% of CLIP's t2i R@1 at K = 20 (student alone 67%), with CLIP
  encoding 20 images per query instead of 1000. By latency (batch-1 CPU, ONNX Runtime) the one-off query costs 0.10x
  (MobileNetV3-S) and 0.39x (EfficientNet-B0) of CLIP-only; by FLOPs 0.03x and 0.11x.
- On Flickr30k the cascade works but needs a larger K, because the shortlist recall drops (MobileNetV3-S: 70% at K = 20
  vs 90% on COCO). The cascade lifts the students from 36% / 55% of CLIP's t2i R@1 (alone) to 95% / 98% at K = 50.
- i2t (accuracy only, no image-encoder saving, because CLIP must embed every query image): COCO, MobileNetV3-S K = 50
  reaches 97% of CLIP's i2t R@1 and EfficientNet-B0 K = 20 reaches 98%; Flickr30k, K = 100 reaches 90% and 96%.
- EfficientNet-B0 reads 100-101% of CLIP on COCO. This is within noise and plausible (a shortlist can drop wrong images
  that CLIP alone would rank above the target); it is not evidence that the cascade beats CLIP.

## Part C. Long-text graph pilot (Nov 30): negative, graph direction concluded

- Question: do graphs help when the text is long, so CLIP (77-token limit) cannot read all of it?
- Data: Urban1K, 1,000 images, one description each (107 words on average; all exceed 77 tokens). No training.
- Graphs from a spaCy dependency parser: 24.3 nodes and 14.5 relation triples per description (COCO: 2.95 / 0.38).
- Script `phase_1_5k_poc/scripts/35_longtext_graph_pilot.py`; results in `phase_1_5k_poc/results/longtext/`
  (`URBAN1K_PILOT.md`, `urban1k_pilot.json`, `urban1k_graphs.json`).

R@1 (i2t / t2i), 1K gallery, fusion weight 0.5:

| Text representation | CLIP B/32 | CLIP B/16 | Long-CLIP-B |
|---|---|---|---|
| Full description (truncated at the model's limit) | 61.2 / 46.9 | 67.7 / 53.4 | 79.3 / 79.4 |
| Full + sentence average | 60.7 / 43.7 | 65.1 / 49.6 | 76.2 / 80.4 |
| Full + graph | 53.2 / 40.3 | 59.5 / 43.9 | 75.3 / 77.9 |
| Full + random graph (control) | 45.0 / 29.6 | 51.0 / 31.5 | 56.6 / 56.4 |

- Full + graph is worse than full + sentences for all three models (paired bootstrap, mean R@1 difference: -5.5 [-6.8, -4.1]
  for CLIP B/32, -5.7 for B/16, -1.7 [-3.1, -0.3] for Long-CLIP). With a tuned fusion weight (2-fold), the weight on the
  full text is 0.7-1.0, so the graph gets little or no weight.
- The graphs are informative (correct graph beats random graph by 9-20 R@1), but CLIP already has that information.
- Native long-text encoding works: Long-CLIP beats its base CLIP B/16 by +11.6 / +26.0 R@1. Our Long-CLIP numbers are
  close to the published ones, which checks the implementation.
- Limit: training-free fusion only; a trained graph-to-region matcher is not ruled out.
- Decision: the graph direction is concluded as a negative result (Parts A and C agree).
- Future work (not run): long-text distillation, i.e. Long-CLIP as teacher, long captions (for example ShareGPT4V) for
  COCO images, small long-text students evaluated on Urban1K and used as the first stage of the cascade.
- Data outside the repo: `~/mtp_cache/longtext` (Urban1K, 81 MB; Long-CLIP-B weights, 600 MB) and CLIP ViT-B/16
  (about 600 MB) in the Hugging Face cache.

## Claims you can make, and claims you should not

Supported (cascade, B3):
- "A MobileNetV3-S student plus a CLIP re-rank of the top 20 recovers 99% of CLIP's COCO t2i R@1 while CLIP encodes 20
  of 1000 gallery images per query" (best-case cost model, COCO, 3 seeds).
- "On Flickr30k the cascade recovers most of CLIP's t2i accuracy (95-98% at K = 50) but needs a larger K than on COCO,
  because the shortlist recall drops under transfer."

Not supported (cascade, B3):
- "The cascade beats CLIP" (the 101% on COCO is within noise), "the student replaces CLIP", or any cost saving for
  i2t. The saving also disappears if the gallery's CLIP embeddings are already stored, and shrinks when many queries
  share one gallery (re-ranked embeddings can be cached). FLOPs overstate EfficientNet-B0's saving relative to its
  measured CPU latency (about 9x fewer FLOPs vs 2.6x lower latency at K = 20); quote both. Latency is one laptop.

Supported:
- Most of the benefit comes from the contrastive loss against CLIP's caption embeddings: cos-only gets 19-21% R@1,
  con-only gets 30-31%, cos+con gets 32%. Matching the teacher's image embedding (`cos`) adds only a small gain on
  top of `con` (+1.2 points i2t R@1, +0.7 t2i R@1; positive in all 3 seeds and on all 6 metrics), and a con-only
  student sits far from CLIP's image embeddings (cosine 0.30) yet retrieves almost as well. So the accurate framing is
  "align a small image tower to CLIP's text space"; image-embedding imitation is a minor extra.
- On COCO, the `sim` loss gives no gain over cos+con (3 seeds each): R@1 is the same within noise and R@5 is slightly
  lower with `sim` (about 0.6 points). On Flickr30k it gives a small consistent gain (see B2c), so the accurate statement
  is "no gain in-domain, a possible small gain under transfer (tentative, 3 seeds)".
- In the 5-caption COCO protocol the same conclusions hold: EfficientNet-B0 keeps 75% / 88% of CLIP R@1 and
  MobileNetV3-S 59% / 66%.
- EfficientNet-B0 keeps 77% / 89% of CLIP R@1 with 15x fewer parameters; MobileNetV3-S keeps 61% / 67% with 43x fewer.
- FLOPs drop 11x (EfficientNet-B0) and 79x (MobileNetV3-S).
- MobileNetV3-S is 13x faster than CLIP on CPU at batch 1 with ONNX Runtime and 4.9x faster on MPS at batch 32.

Not supported / must be qualified:
- "The student matches CLIP": it does not at R@1. EfficientNet-B0 matches CLIP only at t2i R@5 / R@10 (99% and 101%).
- "The students generalise / are a drop-in CLIP replacement": they do not, on Flickr30k they keep only 34-55% of CLIP's
  R@1. The claim is limited to in-domain (COCO) retrieval with a small training budget.
- "The students beat or match a published small CLIP": no. TinyCLIP-8M is better at i2t R@1 on COCO and much better on
  Flickr30k. EfficientNet-B0 is slightly ahead of it only at COCO t2i R@1 (43.0 vs 41.3), which is an in-domain effect
  (TinyCLIP is zero-shot) and not evidence of a better method.
- "sim loss helps": not on COCO. With 3 seeds each, cos+con and cos+con+sim have the same R@1 within noise there. The
  small Flickr30k gain is tentative.
- "EfficientNet is much faster": it is 2.7x faster on CPU at batch 1 and only 1.1-1.2x at batch 32 or on MPS; its
  main gain is size.
- Latency is one laptop only. PyTorch's CPU backend runs the students slower than CLIP (slow depthwise convolutions),
  so CPU speed-ups require ONNX Runtime. At CPU batch 32, CLIP is faster in PyTorch than in ONNX Runtime, so quote
  the speed-up against CLIP's best number (about 5x for MobileNetV3-S, 1.2x for EfficientNet-B0).
- Only the image tower is compressed.

## Known limitations
- Training on one dataset (COCO), one teacher, 20K training images. Evaluated on COCO and Flickr30k; the Flickr30k
  transfer is weak (Part B2c). The data-scaling run (B2d) shows more data helps both datasets but does not close the
  COCO-vs-Flickr gap between 5K and 20K images. Adding web-style CC3M images (10K or 20K, B2e) improves Flickr30k transfer
  modestly (up to 38% / 39% of CLIP's R@1 retained) and not as much as extra COCO data per image, so the weak transfer is
  only partly explained by training-data variety; the rest is still open (fixed epochs also confound the scaling run).
- EfficientNet-B0 and the MobileNet con / cos+con / cos+con+sim runs have 3 seeds each; the cos-only run has 1 seed.
- The EfficientNet-B0 con-only ablation was not run (MobileNet only).
- The TinyCLIP reference is a single published model, zero-shot, with a different text tower and training data; its
  latency was measured with PyTorch only, not ONNX Runtime.
- COCO 1K splits are my own 10 random splits, not the Karpathy 5-fold 1K test. Flickr30k uses a single standard
  1K gallery, so it has no split-level std.

## Superseded / invalid material in this folder
- Week 1-2 root-level results (`WEEK2_FINAL_RESULTS.md`, `ABLATION_STUDY_RESULTS.md`): 500 images, six experiments
  that all show identical numbers for different methods (54.4% in the Week 2 table) and one JSON that was later
  overwritten by a 5K evaluation. Do not quote these numbers.
- Experiment 7 (`models/caption_enhanced_clip.py`, `eval_caption_enhanced.py`, `results/exp7_caption_enhanced.json`):
  the fusion layer was never trained, so its near-zero result (0.04%) reflects a broken setup rather than evidence
  against caption retrieval. Do not cite it as a result.
- `phase_1_5k_poc/SCRIPTS_READY.md`, `IMPLEMENTATION_SUMMARY.md`, `START_HERE.md`, `INDEX.md`, `README.md`:
  planning documents written before the experiments; their expected numbers (for example "3.5x faster",
  "29.1% vs 32.4%") are plans or old runs, not results.
- The efficiency numbers in `MTP_GUIDE_SUMMARY.md` section 4.5 (MobileNet 17%, EfficientNet 20% R@1) are frozen
  backbones with a trained head, not the distilled students.
