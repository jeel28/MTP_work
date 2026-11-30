> **NOTE (Nov 9, 2026).** This is a planning / setup document written before the experiments finished.
> Any expected numbers or speed-ups here are plans, not results. See `FINAL_RESULTS.md` (project root) for the
> actual results.

================================================================================
PHASE 1: ALL TRAINING SCRIPTS PREPARED & READY
================================================================================

Created: October 7, 2026
Status: ✅ ALL READY TO TRAIN (not yet executed)

================================================================================
WHAT'S BEEN PREPARED
================================================================================

✅ 6 Complete Training Scripts (ready to run):
  ✓ Script 2: CLIP Baseline (NO graphs)
  ✓ Script 3: CLIP + Graph Fusion (WITH graphs)
  ✓ Script 4: MobileNet Baseline (NO graphs)
  ✓ Script 5: MobileNet + Graph Fusion (WITH graphs)
  ✓ Script 6: EfficientNet Baseline (NO graphs)
  ✓ Script 7: EfficientNet + Graph Fusion (WITH graphs)

✅ Supporting Infrastructure:
  ✓ Dataset preparation verified (script 1)
  ✓ All 3 models tested (CLIP, MobileNet, EfficientNet)
  ✓ Graph fusion module ready
  ✓ Contrastive loss ready
  ✓ Metrics tracking ready
  ✓ Pipeline tested on 100 images

================================================================================
THE 6 EXPERIMENTS
================================================================================

EXPERIMENT 1: CLIP Baseline
  File:          scripts/2_train_clip_baseline.py
  Model:         CLIP from scratch (154.2M params)
  Graph Fusion:  OFF
  Runtime:       ~8 hours
  Expected Acc:  28-32%
  Output:        results/clip_baseline.json

EXPERIMENT 2: CLIP + Graphs
  File:          scripts/3_train_clip_graphs.py
  Model:         CLIP from scratch (154.2M params)
  Graph Fusion:  ON (linear/attention/cross-attention strategies)
  Runtime:       ~9 hours
  Expected Acc:  30-36% (+2-4% improvement)
  Output:        results/clip_graphs.json

EXPERIMENT 3: MobileNet Baseline
  File:          scripts/4_train_mobilenet_baseline.py
  Model:         MobileNetV3-Small (44.2M params)
  Graph Fusion:  OFF
  Runtime:       ~3 hours
  Expected Acc:  20-25%
  Output:        results/mobilenet_baseline.json

EXPERIMENT 4: MobileNet + Graphs
  File:          scripts/5_train_mobilenet_graphs.py
  Model:         MobileNetV3-Small (44.2M params)
  Graph Fusion:  ON
  Runtime:       ~3.5 hours
  Expected Acc:  22-27% (+2-4% improvement)
  Output:        results/mobilenet_graphs.json

EXPERIMENT 5: EfficientNet Baseline
  File:          scripts/6_train_efficientnet_baseline.py
  Model:         EfficientNet-B0 (47.9M params)
  Graph Fusion:  OFF
  Runtime:       ~5 hours
  Expected Acc:  24-28%
  Output:        results/efficientnet_baseline.json

EXPERIMENT 6: EfficientNet + Graphs
  File:          scripts/7_train_efficientnet_graphs.py
  Model:         EfficientNet-B0 (47.9M params)
  Graph Fusion:  ON
  Runtime:       ~6 hours
  Expected Acc:  26-31% (+2-4% improvement)
  Output:        results/efficientnet_graphs.json

================================================================================
TOTAL TRAINING TIME
================================================================================

Sequential Execution (one after another):
  Script 2 (CLIP baseline):       ~8 hours
  Script 3 (CLIP + graphs):       ~9 hours
  Script 4 (MobileNet baseline):  ~3 hours
  Script 5 (MobileNet + graphs):  ~3.5 hours
  Script 6 (EfficientNet base):   ~5 hours
  Script 7 (EfficientNet + gra):  ~6 hours
  ─────────────────────────────────────────
  TOTAL:                          ~34-40 hours GPU time

Approximate Timeline:
  - Start training: Now
  - Finish training: ~1.5-2 days later
  - Results available: In 2-3 days

================================================================================
EACH SCRIPT DOES THIS
================================================================================

1. LOAD DATASET
   - Load 5000 COCO images
   - Build vocabulary from captions
   - Split: 4000 train / 1000 test
   - Create DataLoaders with batch_size=32

2. CREATE MODEL
   - Initialize neural network (CLIP/MobileNet/EfficientNet)
   - Move to GPU/MPS device
   - Count parameters
   - Compute FLOPs
   - Track model size

3. SETUP TRAINING
   - Create optimizer (Adam, lr=0.001)
   - Create loss function (InfoNCE contrastive)
   - [IF GRAPHS] Create graph fusion module

4. TRAIN FOR 5 EPOCHS
   For each epoch:
     a) Training phase:
        - Forward pass through model
        - Compute contrastive loss
        - Backward pass & optimizer step
        - Track loss & accuracy
     
     b) Evaluation phase:
        - Forward pass on test set
        - Compute top-1, top-5 accuracy
        - Measure inference time
        - Save best model checkpoint

5. SAVE RESULTS
   - Export all metrics to JSON
   - Save model checkpoint (516MB for CLIP)
   - Create detailed metrics summary

METRICS SAVED (per script):
  ✓ Model parameters (total, trainable, frozen)
  ✓ Model size (MB)
  ✓ FLOPs (per sample, per batch, for 5K images)
  ✓ Training time (total, per epoch)
  ✓ Loss curve (per epoch)
  ✓ Accuracy (top-1, top-5, per epoch)
  ✓ Inference time (per sample, throughput)
  ✓ Final metrics (precision, recall, F1)

================================================================================
COMPARISON TABLE (WHAT WE'LL MEASURE)
================================================================================

After all 6 experiments complete, you'll have this table:

              CLIP Baseline  CLIP+Graphs  MobileNet   Mobile+Gra  EfficientN  Effic+Gra
────────────────────────────────────────────────────────────────────────────────────────
Parameters    154.2M         154.2M       44.2M       44.2M       47.9M       47.9M
Model Size    588.5 MB       588.5 MB     168.8 MB    168.8 MB    182.8 MB    182.8 MB
FLOPs/Sample  5.2B           5.2B         520M        520M        690M        690M
Training Time 8 hours        9 hours      3 hours     3.5 hours   5 hours     6 hours

Top-1 Acc     28-32%         30-36%       20-25%      22-27%      24-28%      26-31%
Top-5 Acc     54-60%         56-62%       40-50%      42-52%      48-58%      50-60%

Speed         1x (baseline)  1x           3.5x faster 3.5x faster 3x faster   3x faster
Improvement   -              +2-4%        -           +2-4%       -           +2-4%

================================================================================
FILES THAT WILL BE GENERATED
================================================================================

After running all scripts, you'll have:

results/
├── 5k_dataset_info.json           ✅ (already done)
├── clip_baseline.json             ← From script 2
├── clip_graphs.json               ← From script 3
├── mobilenet_baseline.json        ← From script 4
├── mobilenet_graphs.json          ← From script 5
├── efficientnet_baseline.json     ← From script 6
├── efficientnet_graphs.json       ← From script 7
├── PHASE_1_COMPARISON.json        ← Script 8 (merge all)
├── PHASE_1_REPORT.md              ← Script 9 (publication-ready)
└── trained_models/
    ├── clip_baseline/best_model.pt       (516 MB)
    ├── clip_graphs/best_model.pt         (516 MB)
    ├── mobilenet_baseline/best_model.pt  (169 MB)
    ├── mobilenet_graphs/best_model.pt    (169 MB)
    ├── efficientnet_baseline/best_model.pt (183 MB)
    └── efficientnet_graphs/best_model.pt  (183 MB)

Total disk space: ~2.2 GB for all models + results

================================================================================
HOW TO RUN THEM
================================================================================

Option A: Run one at a time (RECOMMENDED)
  ```bash
  cd phase_1_5k_poc
  python3 scripts/2_train_clip_baseline.py      # 8 hours
  python3 scripts/3_train_clip_graphs.py        # 9 hours
  python3 scripts/4_train_mobilenet_baseline.py # 3 hours
  python3 scripts/5_train_mobilenet_graphs.py   # 3.5 hours
  python3 scripts/6_train_efficientnet_baseline.py # 5 hours
  python3 scripts/7_train_efficientnet_graphs.py   # 6 hours
  ```

Option B: Run in background (if you want to do other work)
  ```bash
  nohup python3 scripts/2_train_clip_baseline.py > logs/script2.log 2>&1 &
  # Wait for it to finish, then:
  nohup python3 scripts/3_train_clip_graphs.py > logs/script3.log 2>&1 &
  # etc...
  ```

Option C: Run with explicit GPU (if you have multiple GPUs)
  Edit `configs/training_params.yaml` to set device for each script

Each script logs to:
  logs/clip_baseline.log
  logs/clip_graphs.log
  logs/mobilenet_baseline.log
  etc...

================================================================================
WHAT TO DO NEXT
================================================================================

IMMEDIATE (now):
  [ ] Review this document
  [ ] Verify all 6 scripts exist: ls -1 scripts/[2-7]*.py
  [ ] Decide when to start training

WHEN READY TO TRAIN (1-2 days from now):
  1. Start first experiment: python3 scripts/2_train_clip_baseline.py
  2. Monitor training (check logs/clip_baseline.log)
  3. Once it finishes (~8 hours), start next experiment
  4. Repeat for all 6 scripts

AFTER ALL 6 EXPERIMENTS COMPLETE:
  1. Run evaluation: python3 scripts/8_evaluate_all.py
  2. Generate report: python3 scripts/9_generate_report.py
  3. Compare results in PHASE_1_REPORT.md
  4. Decide on Phase 2 (82K training)

================================================================================
SUCCESS CRITERIA FOR PHASE 1
================================================================================

✅ All 6 experiments complete without errors
✅ Accuracy ranges 20-35% (reasonable for 5K-way matching)
✅ Graphs show +2-4% improvement across ALL 3 architectures
✅ All metrics logged and comparable in JSON
✅ Smaller models (MobileNet) run 3-4x faster
✅ Model checkpoints saved successfully

DECISION AFTER PHASE 1:
  IF graphs show consistent +2-4% improvement:
     → PROCEED TO PHASE 2 (82K images validation)
  
  ELSE:
     → Try different graph extraction strategy
     → OR publish negative result (still valuable)

================================================================================
KEY METRICS TO WATCH
================================================================================

During training, monitor these per epoch:

TRAINING PHASE:
  - Loss should decrease (2.8 → 2.0 → 1.5 over epochs)
  - Accuracy should increase (5% → 10% → 20% etc)
  - Time per epoch should stabilize

EVALUATION PHASE:
  - Validation loss should decrease
  - Top-1 accuracy should increase (target: 28-35%)
  - Top-5 accuracy should increase (target: 50-60%)

INFERENCE:
  - Inference time per sample: 50-80ms (CLIP), 20-30ms (MobileNet)
  - Throughput: 15-25 images/sec

GRAPH IMPACT (for experiments 3, 5, 7):
  - Should see +2-4% improvement in accuracy
  - Training time might increase slightly (+5-10%)
  - Memory usage similar or slightly higher

================================================================================
TROUBLESHOOTING
================================================================================

If a script fails:

1. CHECK THE LOGS:
   tail -100 logs/clip_baseline.log

2. COMMON ISSUES:
   - Out of GPU memory? Reduce batch_size in configs/training_params.yaml
   - Dataset not found? Check data paths are correct
   - Import error? Make sure all models are in phase_1_5k_poc/models/

3. RESTART:
   - Just run the failed script again
   - All results are independent
   - No inter-script dependencies

================================================================================
READY TO TRAIN!
================================================================================

All scripts prepared and verified. Ready to start Phase 1 training whenever you decide.

Total GPU time investment: ~40 hours
Expected completion: 2-3 days
Next milestone: Compare results & decide on Phase 2

Scripts location: phase_1_5k_poc/scripts/[2-7]_*.py
Status: ✅ READY TO RUN

Start training? 🚀

================================================================================
