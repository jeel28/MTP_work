> **NOTE (Nov 9, 2026).** This is a planning / setup document written before the experiments finished.
> Any expected numbers or speed-ups here are plans, not results. See `FINAL_RESULTS.md` (project root) for the
> actual results.

# Week 2 - Pre-Execution Checklist

## ✅ Infrastructure Setup (100% Complete)

### Environment & Dependencies
- [x] Python 3.14.7 verified
- [x] PyTorch 2.14.1 installed
- [x] Transformers 4.38.2 installed
- [x] spaCy 3.8.16 + language model installed
- [x] FAISS CPU installed
- [x] All 40+ dependencies installed
- [x] No import errors

### Data Preparation
- [x] COCO train2014 images extracted (65K images)
- [x] COCO val2014 images extracted (27K images)
- [x] Total 92K images ready
- [x] Annotations available (JSON format)
- [x] Data symlinked to `data/coco/`
- [x] Data access verified

### Code Quality
- [x] Import paths fixed in `models/graph_rag_model.py`
- [x] All Python files compile without syntax errors
- [x] All modules import successfully
- [x] Project structure complete and organized

### Scripts Created
- [x] `experiments/train_baseline.py` (350+ lines) - Exp 1
- [x] `experiments/train_with_graphs.py` (360+ lines) - Exp 2-6
- [x] `experiments/ablation_study.py` (320+ lines) - Runner
- [x] `experiments/eval.py` (180+ lines) - Evaluation
- [x] `test_setup.py` (150+ lines) - Verification

### Documentation
- [x] `WEEK2_EXECUTION_PLAN.md` created (detailed guide)
- [x] README files updated
- [x] Configuration documented

### Verification
- [x] All components pass `test_setup.py` checks
- [x] Data paths verified and accessible
- [x] No remaining blockers

---

## 🎯 Ready to Execute

### Status: 🟢 PRODUCTION READY

All infrastructure is in place. You can now proceed with Week 2 experiments.

### Next Steps:

```bash
cd graph_rag_blip

# Verify everything is working
python3 test_setup.py

# Start Experiment 1 (Baseline)
python3 experiments/train_baseline.py
```

### Expected Timeline:

- **Exp 1 (Baseline)**: 4-6 hours (CPU) or 2-3 hours (GPU)
- **Exp 2-6 (With graphs)**: ~3-4 hours each (CPU) or ~1.5-2 hours each (GPU)
- **Total for all 6**: 1-2 days continuous (GPU) or 2-4 days continuous (CPU)

### Success Criteria:

✓ Exp 1 completes successfully
✓ Model checkpoints saved
✓ Results JSON files created
✓ No errors during training
✓ Loss values improving over epochs

---

## 📊 File Inventory

### Created (Week 2 Setup)
```
NEW FILES (5):
├─ experiments/train_baseline.py         (350 lines) ✓
├─ experiments/train_with_graphs.py      (360 lines) ✓
├─ experiments/ablation_study.py         (320 lines) ✓
├─ experiments/eval.py                   (180 lines) ✓
└─ test_setup.py                         (150 lines) ✓

TOTAL NEW CODE: ~1,360 lines
```

### Fixed (Week 2 Setup)
```
MODIFIED FILES (2):
├─ models/graph_rag_model.py             (Import paths) ✓
└─ requirements.txt                      (Updated versions) ✓
```

### Symlinked (Week 2 Setup)
```
DATA LINK:
└─ data/coco/ → ~/.../clip_models/data/coco ✓
   ├─ train2014/         (65K images) ✓
   ├─ val2014/           (27K images) ✓
   └─ annotations/       (JSON files) ✓
```

---

## ✨ Summary

**What was fixed:**
1. ✅ COCO images extracted (92K total)
2. ✅ Dependencies updated & installed
3. ✅ Import paths corrected
4. ✅ 4 training/eval scripts created
5. ✅ Data properly linked
6. ✅ Everything verified working

**What's ready:**
- ✅ Full training pipeline
- ✅ Ablation study framework
- ✅ Evaluation tools
- ✅ Result tracking
- ✅ Documentation

**Time to start:** Immediate 🚀

---

**Prepared**: October 6, 2024
**Status**: Ready for Week 2 Experiments
**Next**: Run `python3 experiments/train_baseline.py`

