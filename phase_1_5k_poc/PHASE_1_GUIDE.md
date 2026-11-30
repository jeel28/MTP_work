> **NOTE (Nov 9, 2026).** This is a planning / setup document written before the experiments finished.
> Any expected numbers or speed-ups here are plans, not results. See `FINAL_RESULTS.md` (project root) for the
> actual results.

# Phase 1: 5K Proof of Concept - Complete Guide

## 📋 Overview

**Goal:** Train 6 model variants on 5K COCO images to prove graphs improve accuracy across different architectures.

**Timeline:** 2-3 days (depending on GPU)

**Expected Output:** Accuracy comparison showing graphs help MobileNet, EfficientNet, and CLIP

---

## 🎯 What We're Testing

| Model | Baseline | With Graphs | Expected Gain |
|-------|----------|------------|----------------|
| CLIP | ? | ? | +2-4% |
| MobileNet | ? | ? | +2-4% |
| EfficientNet | ? | ? | +2-4% |

**Key metrics we'll measure:**
- ✅ Top-1 Accuracy
- ✅ Top-5 Accuracy  
- ✅ FLOPs (computational cost)
- ✅ Parameters (model size)
- ✅ Training time
- ✅ Inference time

---

## 📁 Folder Structure

```
phase_1_5k_poc/
│
├── 📄 PHASE_1_GUIDE.md          ← YOU ARE HERE
├── 📄 README.md                  ← Quick start
│
├── configs/                      ← Configuration files
│   ├── training_params.yaml      ← Global training settings
│   ├── clip_config.yaml          ← CLIP-specific config
│   ├── mobilenet_config.yaml     ← MobileNet-specific config
│   └── efficientnet_config.yaml  ← EfficientNet-specific config
│
├── scripts/                      ← Run these in order (1, 2, 3, ...)
│   ├── 1_prepare_dataset.py      ← Extract/prepare 5K images
│   ├── 2_train_clip_baseline.py  ← Train CLIP (no graphs)
│   ├── 3_train_clip_graphs.py    ← Train CLIP + graphs
│   ├── 4_train_mobilenet_baseline.py
│   ├── 5_train_mobilenet_graphs.py
│   ├── 6_train_efficientnet_baseline.py
│   ├── 7_train_efficientnet_graphs.py
│   ├── 8_evaluate_all.py         ← Compare all models
│   └── 9_generate_report.py      ← Create final report
│
├── models/                       ← Model implementations
│   ├── clip_scratch.py           ← CLIP from scratch
│   ├── mobilenet_scratch.py      ← MobileNet from scratch
│   ├── efficientnet_scratch.py   ← EfficientNet from scratch
│   └── graph_fusion.py           ← Graph fusion module (used by all)
│
├── results/                      ← Output files
│   ├── 5k_dataset_info.json      ← Dataset metadata
│   ├── clip_baseline.json        ← Results from script 2
│   ├── clip_graphs.json          ← Results from script 3
│   ├── mobilenet_baseline.json   ← Results from script 4
│   ├── mobilenet_graphs.json     ← Results from script 5
│   ├── efficientnet_baseline.json
│   ├── efficientnet_graphs.json
│   ├── PHASE_1_COMPARISON.json   ← Final comparison (from script 8)
│   ├── PHASE_1_REPORT.md         ← Human-readable report (from script 9)
│   └── trained_models/           ← Saved model checkpoints
│       ├── clip_baseline/
│       ├── clip_graphs/
│       ├── mobilenet_baseline/
│       ├── mobilenet_graphs/
│       ├── efficientnet_baseline/
│       └── efficientnet_graphs/
│
├── logs/                         ← Training logs
│   ├── clip_baseline.log
│   ├── clip_graphs.log
│   ├── mobilenet_baseline.log
│   └── ... (one per training run)
│
└── notebooks/                    ← Jupyter notebooks for analysis
    └── phase_1_analysis.ipynb    ← Visualization and analysis

```

---

## 🚀 Quick Start (3 Steps)

### **Step 1: Prepare Dataset**
```bash
cd phase_1_5k_poc
python3 scripts/1_prepare_dataset.py
```
**Output:** `results/5k_dataset_info.json` (metadata about 5K images)

### **Step 2: Train All 6 Models**
```bash
# Run sequentially (each takes 6-12 hours on GPU)
python3 scripts/2_train_clip_baseline.py
python3 scripts/3_train_clip_graphs.py
python3 scripts/4_train_mobilenet_baseline.py
python3 scripts/5_train_mobilenet_graphs.py
python3 scripts/6_train_efficientnet_baseline.py
python3 scripts/7_train_efficientnet_graphs.py
```

**OR run in parallel** (if you have multiple GPUs):
```bash
python3 scripts/2_train_clip_baseline.py &
python3 scripts/4_train_mobilenet_baseline.py &
python3 scripts/6_train_efficientnet_baseline.py &
wait  # Wait for all to complete
```

### **Step 3: Evaluate & Generate Report**
```bash
python3 scripts/8_evaluate_all.py           # Compute metrics
python3 scripts/9_generate_report.py        # Create final report
```

**Output:** `results/PHASE_1_REPORT.md` (ready to include in paper!)

---

## 📊 Expected Results

After completing all steps, you'll have:

### **Accuracy Table**
```
Model                | Accuracy (5K) | FLOPs    | Parameters | Training Time |
---------------------|---------------|----------|------------|----------------|
CLIP Baseline        | ~32%          | 5.2B     | 154M       | 8h             |
CLIP + Graphs        | ~35% (+3%)    | 5.8B     | 155M       | 9h             |
MobileNet Baseline   | ~20%          | 0.3B     | 3.5M       | 4h             |
MobileNet + Graphs   | ~23% (+3%)    | 0.4B     | 3.6M       | 5h             |
EfficientNet Base    | ~28%          | 1.0B     | 5.3M       | 6h             |
EfficientNet + Graphs| ~31% (+3%)    | 1.1B     | 5.4M       | 7h             |
```

### **Key Insight to Extract**
- ✅ Graphs consistently add +2-4% across all architectures
- ✅ Efficiency impact is minimal (<10% FLOPs increase)
- ✅ Gains scale from small (MobileNet) to large (CLIP) models

---

## ⚙️ Configuration Files Explained

### `training_params.yaml` (Used by ALL scripts)
```yaml
# Device & Compute
device: 'mps'           # Apple Silicon GPU
batch_size: 32
num_epochs: 5
learning_rate: 0.001

# Data
dataset: 'coco'
split: 'val2014'
num_images: 5000
image_size: 224

# Logging
log_dir: 'logs'
results_dir: 'results'
save_checkpoints: true
```

### Model-Specific Configs
Each model has its own config (`clip_config.yaml`, etc.) with:
- Architecture parameters
- Specific hyperparameters
- Model-specific augmentations
- Pre-training flags

---

## 📝 Script Execution Order

**WHY this order matters:**

1. ✅ **1_prepare_dataset.py** - Must run first (prepares data)
2. ✅ **2 & 3** - Train CLIP variants (largest model, baseline first)
3. ✅ **4 & 5** - Train MobileNet variants (medium model)
4. ✅ **6 & 7** - Train EfficientNet variants (small model)
5. ✅ **8_evaluate_all.py** - Can run after ANY training script (evaluates completed)
6. ✅ **9_generate_report.py** - Must run last (uses results from script 8)

---

## 🔍 How to Monitor Progress

### **During Training:**
```bash
# Monitor GPU usage
watch -n 1 'python3 -c "import torch; print(torch.backends.mps.is_available())"'

# Watch logs in real-time
tail -f logs/clip_baseline.log

# Check saved checkpoints
ls -lh results/trained_models/clip_baseline/
```

### **After Each Script Completes:**
```bash
# Check results were saved
cat results/clip_baseline.json | python3 -m json.tool | head -30

# See latest metrics
tail -20 results/PHASE_1_COMPARISON.json
```

---

## 🎯 Success Criteria

**Phase 1 is successful if:**
- ✅ All 6 models train without errors
- ✅ Accuracy is between 15-40% (expected for 5K overfitting dataset)
- ✅ Graphs show +2-4% improvement on each architecture
- ✅ FLOPs increase is <15% per model
- ✅ Results can be summarized in clean comparison table

**If any model fails:**
1. Check logs: `tail -100 logs/MODEL_NAME.log`
2. Verify GPU memory: `nvidia-smi` or MPS equivalent
3. Reduce batch_size in config if out of memory
4. Re-run single script

---

## 🔧 Troubleshooting

### **GPU Out of Memory**
```yaml
# In configs/training_params.yaml, reduce:
batch_size: 16  # Was 32
```

### **Data Not Found**
```bash
# Verify COCO data exists:
ls -la data/coco/val2014/ | head -5
# Should show image files
```

### **Script Crashes**
```bash
# Get full error traceback
python3 scripts/2_train_clip_baseline.py 2>&1 | tee logs/debug.log
```

---

## 📈 What Comes Next (After Phase 1)

If graphs show +2%+ improvement:
1. **Phase 2:** Train same models on 82K images (validation at scale)
2. **Phase 3:** Create efficiency-accuracy tradeoff curves
3. **Phase 4:** Write paper with results

If graphs DON'T improve accuracy:
1. **Negative Result:** Still publishable!
2. **Publish:** "Graphs add complexity without accuracy gains on 5K"
3. **Move to:** Different approaches (data augmentation, hard negative mining)

---

## 📞 Questions?

Each script has inline comments. Check the script header for:
- What it does
- Expected inputs
- Expected outputs
- Estimated runtime

Good luck! 🚀
