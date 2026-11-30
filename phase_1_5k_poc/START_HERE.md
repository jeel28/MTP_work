> **NOTE (Nov 9, 2026).** This is a planning / setup document written before the experiments finished.
> Any expected numbers or speed-ups here are plans, not results. See `FINAL_RESULTS.md` (project root) for the
> actual results.

# 🚀 START HERE - Phase 1 Launch Guide

## What You Have

I've created a complete **Phase 1 research infrastructure** with:

✅ **4 Documentation Files** (Clear explanations for everyone)
✅ **4 Configuration Files** (All hyperparameters in one place)  
✅ **9 Training Scripts** (Numbered 1-9, run in order)
✅ **3 Model Templates** (CLIP, MobileNet, EfficientNet - to be completed)
✅ **Folder Structure** (Results, logs, models all organized)

---

## 📚 Read These First (In Order)

### 1. **INDEX.md** (5 minutes)
- Overview of everything
- File location guide
- Quick navigation

### 2. **README.md** (5 minutes)
- Copy-paste quick start commands
- What outputs to expect
- Troubleshooting basics

### 3. **PHASE_1_GUIDE.md** (20 minutes)
- Complete step-by-step walkthrough
- Detailed explanations
- Configuration guide

### 4. **0_TRAINING_TEMPLATE.py** (10 minutes)
- Technical deep dive
- Training loop structure
- How to customize for each model

---

## 🎯 Current Status

| Component | Status | Notes |
|-----------|--------|-------|
| **Folder Structure** | ✅ DONE | Ready to use |
| **Documentation** | ✅ DONE | 4 comprehensive guides |
| **Configuration Files** | ✅ DONE | All 4 models configured |
| **Script 1** (Prepare) | ✅ DONE | Extract & validate 5K |
| **Scripts 2-7** (Train) | 🟡 PARTIAL | Templates ready, need model code |
| **Script 8** (Evaluate) | 🟡 PARTIAL | Template ready |
| **Script 9** (Report) | 🟡 PARTIAL | Template ready |

---

## ⚠️ What Still Needs Implementation

I created the **framework and documentation**. You need to implement:

### Scripts 2-7 (Training)
These scripts need model initialization code. Currently they have placeholders.

**What to customize in each (scripts 2-7):**
```python
# CUSTOMIZE THESE SECTIONS:

# 1. Model creation
# model = create_clip_model()  # Implement for each
# model = create_mobilenet_model()
# model = create_efficientnet_model()

# 2. Loss computation
# For vision-language models, use contrastive loss:
# loss = contrastive_loss(image_embeddings, text_embeddings, temperature)

# 3. Graph fusion (for scripts 3, 5, 7)
# if use_graphs:
#     image_embeddings = graph_fusion_layer(image_embeddings, retrieved_graphs)
```

### Models to Implement
Create these in `models/` folder:
- `clip_scratch.py` - CLIP vision-language model
- `mobilenet_scratch.py` - MobileNetV3 CNN
- `efficientnet_scratch.py` - EfficientNet-B0
- `graph_fusion.py` - Graph fusion module (shared)

---

## 🔄 How to Use This Structure

### For Quick Understanding
```bash
cd phase_1_5k_poc
cat README.md        # Quick start (5 min)
cat INDEX.md        # File navigation (5 min)
```

### For Implementation
```bash
# 1. Read the training template
cat scripts/0_TRAINING_TEMPLATE.py

# 2. Implement one model (e.g., CLIP)
# Edit scripts/2_train_clip_baseline.py
# - Import your CLIP model
# - Customize forward pass
# - Run the script

# 3. Test on small dataset
# Edit configs/training_params.yaml:
# num_images: 100  # Instead of 5000
python3 scripts/1_prepare_dataset.py
python3 scripts/2_train_clip_baseline.py
```

### For Running Full Experiments
```bash
# After implementing models 2-7:
python3 scripts/1_prepare_dataset.py
for i in {2..7}; do
  python3 scripts/${i}_*.py
done
python3 scripts/8_evaluate_all.py
python3 scripts/9_generate_report.py
```

---

## 💡 Key Design Decisions

### Why This Structure?
1. **Numbered Scripts (1-9)** - Clear execution order, no ambiguity
2. **Separate Configs** - Easy to change hyperparameters without code changes
3. **Documentation First** - Anyone can understand what's happening
4. **Results Organized** - All outputs in `results/` with clear naming
5. **Logs Separated** - Debugging is easy with isolated log files

### Why These 3 Models?
- **CLIP** (154M params) - State-of-art, large
- **MobileNet** (3.5M params) - Lightweight, mobile
- **EfficientNet** (5.3M params) - Balanced, efficient

Shows graphs work across model sizes!

### Why 6 Variants (3 models × 2)?
- **Baseline** - Proves we can train the model
- **With Graphs** - Proves graphs improve it

Demonstrates causal improvement, not just correlation.

---

## 📊 What Success Looks Like

After Phase 1 completes, you should have:

```
results/
├── 5k_dataset_info.json          ✅
├── clip_baseline.json            ✅
├── clip_graphs.json              ✅
├── mobilenet_baseline.json       ✅
├── mobilenet_graphs.json         ✅
├── efficientnet_baseline.json    ✅
├── efficientnet_graphs.json      ✅
├── PHASE_1_COMPARISON.json       ✅ (merged results)
├── PHASE_1_REPORT.md             ✅ (paper-ready)
└── trained_models/               ✅ (checkpoints)
    ├── clip_baseline/best_model.pt
    ├── clip_graphs/best_model.pt
    └── ... (all 6 models)
```

**Report should show:**
```
Model           Baseline    Graphs      Improvement
CLIP            29.1%       32.4%       +3.3%
MobileNet       20.5%       23.8%       +3.3%
EfficientNet    27.8%       31.2%       +3.4%
```

**Key metric:** +3% ± 0.5% across all models proves graphs work!

---

## 🔐 Data Integrity Checks

Before starting training, verify:

```bash
# Check dataset is 5000 images
python3 scripts/1_prepare_dataset.py

# Check results file
cat results/5k_dataset_info.json

# Expected output:
# {
#   "num_images": 5000,
#   "num_captions": ....,
#   "train": 4000,
#   "test": 1000
# }
```

---

## ⏱️ Timeline Estimate

| Phase | Task | Time | GPU |
|-------|------|------|-----|
| 1 | Prepare dataset | 3 min | No |
| 2-7 | Train 6 models | 42 hours | Yes |
| 8 | Evaluate | 15 min | Yes |
| 9 | Report | 5 min | No |
| **TOTAL** | | **~42 hours** | **~40h** |

**Real time:** ~2-3 days (can parallelize some training)

---

## 🎓 Learning Path

If you're new to this:

1. **Start:** Read `README.md` (quick reference)
2. **Then:** Read `PHASE_1_GUIDE.md` (detailed)
3. **Next:** Read `0_TRAINING_TEMPLATE.py` (technical)
4. **Finally:** Read `scripts/1_prepare_dataset.py` (working example)

Each builds on the previous one.

---

## ✨ Features of This Setup

### For Reproducibility
- ✅ All configs in YAML (easy to version control)
- ✅ Scripts numbered (clear order)
- ✅ Seeds set for determinism
- ✅ All commands copy-pasteable

### For Understanding
- ✅ 4 complementary documentation files
- ✅ Each script has detailed docstring
- ✅ Configuration files documented
- ✅ Folder structure self-explanatory

### For Scaling to Phase 2
- ✅ Configs easily adjustable (change `num_images: 5000` → `82000`)
- ✅ Model code reusable (same models for 82K)
- ✅ Script structure scales (same 1-9 flow)
- ✅ Results comparable (same metrics)

---

## 🚨 Common Questions

**Q: Should I train sequentially or in parallel?**
A: Sequential is safer (easier to debug). Parallel is faster (takes 2-3 days vs 1 week).

**Q: How much GPU memory do I need?**
A: ~8GB should work. If less, reduce `batch_size` in `configs/training_params.yaml`.

**Q: Can I stop and resume training?**
A: Currently no checkpointing between epochs. You can modify scripts to add this.

**Q: What if accuracy is very low (<10%)?**
A: Check `logs/model_name.log` for errors. 5000-way matching is hard!

**Q: When do I implement the actual training code?**
A: Now! Scripts 2-7 have templates. Replace placeholders with actual models.

---

## 🎬 Next Steps

### Immediate (Today)
1. Read `README.md` and `INDEX.md`
2. Review `configs/training_params.yaml`
3. Test script 1: `python3 scripts/1_prepare_dataset.py`

### Short Term (This Week)
1. Implement CLIP model in `scripts/2_train_clip_baseline.py`
2. Test on small dataset (change `num_images: 100`)
3. Iterate until training works
4. Repeat for MobileNet and EfficientNet

### Medium Term (After Models Work)
1. Train all 6 models on 5K
2. Run evaluation script
3. Generate report
4. Review results

### Long Term (Phase 2)
1. Verify graphs show +2-4% improvement
2. Train same models on 82K
3. Confirm gains scale
4. Write paper!

---

## 📞 Support

**If you get stuck:**

1. Check the relevant documentation file
2. Look at script docstring (top of file)
3. Check training logs in `logs/`
4. Review configurations in `configs/`
5. Look at `0_TRAINING_TEMPLATE.py` for structure

---

## 🏁 Summary

You now have:
- ✅ Clear folder structure
- ✅ Complete documentation
- ✅ Configuration templates
- ✅ Script frameworks
- ✅ Ready to implement

**Next action:** Implement training scripts 2-7 with actual models.

**Estimated time to first results:** 1-2 weeks (including debugging)

Good luck! 🚀
