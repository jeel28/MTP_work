> **NOTE (Nov 9, 2026).** This is a planning / setup document written before the experiments finished.
> Any expected numbers or speed-ups here are plans, not results. See `FINAL_RESULTS.md` (project root) for the
> actual results.

# Phase 1: 5K Proof of Concept - Complete Index

## 📍 You Are Starting Here

This folder contains everything needed to run Phase 1 experiments.

---

## 🎯 What is Phase 1?

**Goal:** Train 6 model variants on 5K COCO images to validate that graphs improve accuracy across different neural network architectures.

**Models:** 
- CLIP (transformer-based vision-language)
- MobileNet (lightweight mobile model)
- EfficientNet (efficient CNN)

**Each model trained in 2 variants:**
- Baseline (no graphs)
- With graphs (+ graph fusion layer)

**Expected Result:** Graphs should show +2-4% accuracy improvement across all models.

---

## 📂 Folder Layout

```
phase_1_5k_poc/
│
├── 📄 INDEX.md                          ← You are here
├── 📄 PHASE_1_GUIDE.md                  ← Detailed walkthrough (read this next!)
├── 📄 README.md                         ← Quick start commands
│
├── configs/                             ← Configuration files
│   ├── training_params.yaml             ← Global training settings
│   ├── clip_config.yaml                 ← CLIP architecture params
│   ├── mobilenet_config.yaml            ← MobileNet architecture params
│   └── efficientnet_config.yaml         ← EfficientNet architecture params
│
├── scripts/                             ← Training scripts (run in order 1→9)
│   ├── 0_TRAINING_TEMPLATE.py           ← Template showing structure
│   ├── 1_prepare_dataset.py             ← Extract and validate 5K images
│   ├── 2_train_clip_baseline.py         ← Train CLIP (no graphs)
│   ├── 3_train_clip_graphs.py           ← Train CLIP + graphs
│   ├── 4_train_mobilenet_baseline.py    ← Train MobileNet (no graphs)
│   ├── 5_train_mobilenet_graphs.py      ← Train MobileNet + graphs
│   ├── 6_train_efficientnet_baseline.py ← Train EfficientNet (no graphs)
│   ├── 7_train_efficientnet_graphs.py   ← Train EfficientNet + graphs
│   ├── 8_evaluate_all.py                ← Compute final metrics
│   └── 9_generate_report.py             ← Create publishable report
│
├── models/                              ← Model implementations
│   ├── clip_scratch.py                  ← CLIP from scratch
│   ├── mobilenet_scratch.py             ← MobileNet from scratch
│   ├── efficientnet_scratch.py          ← EfficientNet from scratch
│   ├── graph_fusion.py                  ← Graph fusion module (used by all)
│   └── contrastive_loss.py              ← Contrastive loss implementation
│
├── results/                             ← Output directory
│   ├── 5k_dataset_info.json             ← Dataset metadata (from script 1)
│   ├── clip_baseline.json               ← CLIP results (from script 2)
│   ├── clip_graphs.json                 ← CLIP+Graphs results (from script 3)
│   ├── mobilenet_baseline.json          ← MobileNet results (from script 4)
│   ├── mobilenet_graphs.json            ← MobileNet+Graphs results (from script 5)
│   ├── efficientnet_baseline.json       ← EfficientNet results (from script 6)
│   ├── efficientnet_graphs.json         ← EfficientNet+Graphs results (from script 7)
│   ├── PHASE_1_COMPARISON.json          ← Summary table (from script 8)
│   ├── PHASE_1_REPORT.md                ← Final report (from script 9)
│   ├── trained_models/                  ← Saved model checkpoints
│   │   ├── clip_baseline/
│   │   ├── clip_graphs/
│   │   ├── mobilenet_baseline/
│   │   ├── mobilenet_graphs/
│   │   ├── efficientnet_baseline/
│   │   └── efficientnet_graphs/
│   └── PHASE_1_ARTIFACTS.zip            ← Downloadable results archive
│
├── logs/                                ← Training logs
│   ├── clip_baseline.log
│   ├── clip_graphs.log
│   ├── mobilenet_baseline.log
│   ├── mobilenet_graphs.log
│   ├── efficientnet_baseline.log
│   └── efficientnet_graphs.log
│
└── notebooks/                           ← Jupyter analysis notebooks
    ├── phase_1_analysis.ipynb           ← Visualize results
    └── accuracy_vs_efficiency.ipynb     ← FLOPs/parameters comparison
```

---

## 🚀 Quick Start (3 Commands)

### Step 1: Prepare Data
```bash
cd phase_1_5k_poc
python3 scripts/1_prepare_dataset.py
```

### Step 2: Train All Models (Choose One Method)

**Option A - Sequential (Stable, takes ~1 week):**
```bash
for i in {2..7}; do
  python3 scripts/${i}_*.py
done
```

**Option B - Parallel (Fast, takes ~2-3 days on single GPU):**
```bash
# Run in separate terminals or use & to background
python3 scripts/2_train_clip_baseline.py &
python3 scripts/3_train_clip_graphs.py &
python3 scripts/4_train_mobilenet_baseline.py &
python3 scripts/5_train_mobilenet_graphs.py &
python3 scripts/6_train_efficientnet_baseline.py &
python3 scripts/7_train_efficientnet_graphs.py &
wait
```

### Step 3: Evaluate & Report
```bash
python3 scripts/8_evaluate_all.py
python3 scripts/9_generate_report.py

# View results
cat results/PHASE_1_REPORT.md
```

---

## 📋 Execution Sequence

| Script | Purpose | Input | Output | Time |
|--------|---------|-------|--------|------|
| 1 | Prepare 5K dataset | COCO data on disk | `5k_dataset_info.json` | 2-3 min |
| 2 | Train CLIP baseline | Dataset prepared | `clip_baseline.json` | 8h |
| 3 | Train CLIP+graphs | Dataset prepared | `clip_graphs.json` | 9h |
| 4 | Train MobileNet baseline | Dataset prepared | `mobilenet_baseline.json` | 4h |
| 5 | Train MobileNet+graphs | Dataset prepared | `mobilenet_graphs.json` | 5h |
| 6 | Train EfficientNet baseline | Dataset prepared | `efficientnet_baseline.json` | 6h |
| 7 | Train EfficientNet+graphs | Dataset prepared | `efficientnet_graphs.json` | 7h |
| 8 | Evaluate all models | All training done | `PHASE_1_COMPARISON.json` | 15 min |
| 9 | Generate report | Metrics computed | `PHASE_1_REPORT.md` | 5 min |

**Total time:** ~42 hours of GPU training + overhead = ~2-3 days actual elapsed time

---

## 📖 Documentation

### For Different Readers:

**Quick Start** → Read `README.md` (5 min)
```bash
# Copy-paste commands from README to run everything
```

**Detailed Understanding** → Read `PHASE_1_GUIDE.md` (20 min)
```bash
# Complete walkthrough of each step with explanations
```

**Architecture Details** → Read each script's header (5 min per script)
```bash
# Each training script (2-7) has detailed docstrings
```

**Full Technical Spec** → Read `0_TRAINING_TEMPLATE.py` (10 min)
```bash
# Shows complete training pipeline structure
```

---

## 🔍 What Each File Does

### Configuration Files
- `training_params.yaml` - Global settings (batch size, epochs, learning rate)
- `clip_config.yaml` - CLIP architecture (vision transformer parameters)
- `mobilenet_config.yaml` - MobileNet architecture (lightweight model params)
- `efficientnet_config.yaml` - EfficientNet architecture (efficient CNN params)

### Training Scripts
- **Script 1** - Validates COCO data exists and can be loaded
- **Scripts 2-7** - Train models (baseline and graph variants)
  - Load 5K images
  - Split 80% train / 20% test
  - Initialize model from scratch
  - Train for 5 epochs
  - Save checkpoint and results
- **Script 8** - Loads all saved models, computes final metrics
- **Script 9** - Generates human-readable report from metrics

### Model Files
- `clip_scratch.py` - CLIP implementation from scratch
- `mobilenet_scratch.py` - MobileNet implementation from scratch
- `efficientnet_scratch.py` - EfficientNet implementation from scratch
- `graph_fusion.py` - Reusable graph fusion module (used by scripts 3, 5, 7)

---

## 💾 Output Files Explained

### Results JSON Files
Each model training produces a JSON file with:
```json
{
  "model_name": "clip",
  "use_graphs": false,
  "final_accuracy": 29.5,
  "epochs": 5,
  "train_losses": [...],
  "train_accuracies": [...],
  "val_losses": [...],
  "val_accuracies": [...]
}
```

### PHASE_1_COMPARISON.json (Final Result)
Comparison table suitable for paper:
```json
{
  "models": [
    {
      "name": "CLIP",
      "baseline_accuracy": 29.1,
      "graphs_accuracy": 32.4,
      "improvement": 3.3,
      "parameters": 154000000,
      "flops": 5200000000
    },
    ...
  ]
}
```

### PHASE_1_REPORT.md (Publication-Ready)
Markdown report with:
- Executive summary
- Accuracy table
- Efficiency comparison
- Key findings
- Conclusions

---

## ⚙️ Customization

### Change Training Duration
Edit `configs/training_params.yaml`:
```yaml
num_epochs: 5      # Change to 3 for faster testing, 10 for better results
batch_size: 32     # Reduce if out of memory
```

### Change Models to Train
Edit each script's top section:
```python
MODEL_NAME = 'clip'     # Also try: 'mobilenet', 'efficientnet'
USE_GRAPHS = False      # Try True for graph variant
```

### Use Different Dataset
Edit `configs/training_params.yaml`:
```yaml
num_images: 5000       # Change to 1000 for quick test
image_size: 224        # Change to 256 for higher resolution
```

---

## 📊 Expected Results

| Model | Baseline | +Graphs | Improvement |
|-------|----------|---------|------------|
| CLIP | ~29% | ~32% | +3% |
| MobileNet | ~20% | ~23% | +3% |
| EfficientNet | ~28% | ~31% | +3% |

If your results differ significantly, check:
1. GPU/CPU performance (should be deterministic)
2. Dataset integrity (`5k_dataset_info.json`)
3. Training logs (`logs/*.log`)

---

## 🆘 Troubleshooting

### Error: "No such file or directory"
```bash
# Make sure you're in the right directory
cd /path/to/graph_rag_blip/phase_1_5k_poc
```

### Error: "CUDA out of memory"
```bash
# Reduce batch size in training_params.yaml
batch_size: 16  # Was 32
```

### Script takes too long
```bash
# Check if GPU is being used
nvidia-smi  # Or check MPS on Apple Silicon
```

### Results show 0% accuracy
```bash
# Check training log for errors
tail -100 logs/clip_baseline.log
```

---

## 🎓 Learning Resources

- `0_TRAINING_TEMPLATE.py` - Complete training loop template
- Each script has inline comments explaining every step
- `PHASE_1_GUIDE.md` - Detailed pedagogical walkthrough

---

## 📞 Next Steps After Phase 1

1. **Review Results** - Check `PHASE_1_REPORT.md`
2. **Validate Findings** - Are graphs showing +2-4% improvement?
3. **If YES:**
   - Proceed to Phase 2 (train on 82K images)
   - Validate hypothesis scales
4. **If NO:**
   - Debug in notebooks/
   - Check logs for training issues
   - Re-run with different hyperparameters

---

## 📄 Citation

If you publish results from Phase 1:

```
Phase 1: 5K Proof of Concept
@inproceedings{...
  title={Graph-Augmented Vision-Language Models: Scaling Across Architectures},
  author={...},
  booktitle={...},
  year={2024},
  note={Phase 1: Experiments on 5000 COCO images with CLIP, MobileNet, EfficientNet}
}
```

---

## 📝 Document Map

```
START HERE ← index.md (this file)
      ↓
README.md (quick start - 5 min)
      ↓
PHASE_1_GUIDE.md (detailed walkthrough - 20 min)
      ↓
configs/training_params.yaml (global settings)
      ↓
scripts/1_prepare_dataset.py ← Run first
      ↓
scripts/2-7_train_*.py ← Run in order or parallel
      ↓
scripts/8_evaluate_all.py ← Run after all training
      ↓
scripts/9_generate_report.py ← Run last
      ↓
results/PHASE_1_REPORT.md ← Your paper-ready output
```

---

**Good luck! 🚀**

Any questions? Read PHASE_1_GUIDE.md for detailed explanations.
