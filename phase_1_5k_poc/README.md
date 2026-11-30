> **NOTE (Nov 9, 2026).** This is a planning / setup document written before the experiments finished.
> Any expected numbers or speed-ups here are plans, not results. See `FINAL_RESULTS.md` (project root) for the
> actual results.

# Phase 1: 5K Proof of Concept

## Quick Start (Copy & Paste Commands)

```bash
cd phase_1_5k_poc

# Step 1: Prepare dataset
python3 scripts/1_prepare_dataset.py

# Step 2: Train all 6 models (choose one method)

# Option A: Sequential (one at a time, takes ~1-2 weeks)
for i in {2..7}; do
  python3 scripts/${i}_*.py
done

# Option B: Parallel on GPU (if you have multiple GPUs, takes ~2-3 days)
python3 scripts/2_train_clip_baseline.py &
python3 scripts/4_train_mobilenet_baseline.py &
python3 scripts/6_train_efficientnet_baseline.py &
wait

python3 scripts/3_train_clip_graphs.py &
python3 scripts/5_train_mobilenet_graphs.py &
python3 scripts/7_train_efficientnet_graphs.py &
wait

# Step 3: Evaluate and generate report
python3 scripts/8_evaluate_all.py
python3 scripts/9_generate_report.py

# Step 4: Check results
cat results/PHASE_1_REPORT.md
```

---

## What You'll Get

| File | Contents |
|------|----------|
| `results/5k_dataset_info.json` | 5K image metadata |
| `results/clip_baseline.json` | CLIP (no graphs) - accuracy, efficiency, parameters |
| `results/clip_graphs.json` | CLIP + graphs - accuracy, efficiency, parameters |
| `results/mobilenet_baseline.json` | MobileNet (no graphs) |
| `results/mobilenet_graphs.json` | MobileNet + graphs |
| `results/efficientnet_baseline.json` | EfficientNet (no graphs) |
| `results/efficientnet_graphs.json` | EfficientNet + graphs |
| `results/PHASE_1_COMPARISON.json` | Comparison table (used for paper) |
| `results/PHASE_1_REPORT.md` | Final report (ready to publish) |
| `results/trained_models/` | Saved model checkpoints |

---

## File Structure

```
phase_1_5k_poc/
├── PHASE_1_GUIDE.md              ← Detailed guide (read this first!)
├── README.md                      ← You are here
│
├── configs/
│   ├── training_params.yaml       ← Global settings (batch size, epochs, etc.)
│   ├── clip_config.yaml           ← CLIP architecture
│   ├── mobilenet_config.yaml      ← MobileNet architecture
│   └── efficientnet_config.yaml   ← EfficientNet architecture
│
├── scripts/
│   ├── 1_prepare_dataset.py       ← Extract/validate 5K images
│   ├── 2_train_clip_baseline.py   ← CLIP without graphs
│   ├── 3_train_clip_graphs.py     ← CLIP with graphs
│   ├── 4_train_mobilenet_baseline.py
│   ├── 5_train_mobilenet_graphs.py
│   ├── 6_train_efficientnet_baseline.py
│   ├── 7_train_efficientnet_graphs.py
│   ├── 8_evaluate_all.py          ← Compute metrics
│   └── 9_generate_report.py       ← Create final report
│
├── models/
│   ├── clip_scratch.py            ← CLIP from scratch
│   ├── mobilenet_scratch.py       ← MobileNet from scratch
│   ├── efficientnet_scratch.py    ← EfficientNet from scratch
│   └── graph_fusion.py            ← Graph fusion module
│
├── results/
│   ├── trained_models/            ← Saved checkpoints
│   ├── *.json                     ← Results files
│   └── PHASE_1_REPORT.md         ← Final report
│
└── logs/
    └── *.log                      ← Training logs
```

---

## Step-by-Step Walkthrough

### 1. Prepare Dataset (5 mins)
```bash
python3 scripts/1_prepare_dataset.py
```
**Checks:** COCO data is accessible, 5000 images can be loaded, saves dataset info

**Output:** `results/5k_dataset_info.json`

### 2. Train Models (Choose your method)

#### Sequential (Slow, stable)
```bash
python3 scripts/2_train_clip_baseline.py     # ~8 hours
python3 scripts/3_train_clip_graphs.py       # ~9 hours
python3 scripts/4_train_mobilenet_baseline.py # ~4 hours
# ... etc
```

#### Parallel (Fast, uses multiple GPUs)
```bash
# Terminal 1:
python3 scripts/2_train_clip_baseline.py

# Terminal 2 (wait for GPU memory to free up):
python3 scripts/4_train_mobilenet_baseline.py

# Terminal 3:
python3 scripts/6_train_efficientnet_baseline.py

# Repeat with graph versions (scripts 3, 5, 7)
```

**Monitoring:**
```bash
# Watch logs
tail -f logs/clip_baseline.log

# Check GPU usage (terminal 4)
while true; do nvidia-smi; sleep 2; done  # or check MPS equivalent
```

### 3. Evaluate & Report (10 mins)
```bash
python3 scripts/8_evaluate_all.py    # Loads trained models, computes metrics
python3 scripts/9_generate_report.py # Creates readable report
```

**Output:** `results/PHASE_1_REPORT.md` (ready to include in paper!)

### 4. Review Results
```bash
cat results/PHASE_1_REPORT.md

# Or check JSON for programmatic access:
python3 -c "import json; print(json.dumps(json.load(open('results/PHASE_1_COMPARISON.json')), indent=2))"
```

---

## Expected Results

### Accuracy (5K Images)
| Model | Baseline | With Graphs | Improvement |
|-------|----------|-------------|------------|
| CLIP | 29-32% | 32-36% | +2-4% |
| MobileNet | 18-22% | 21-25% | +2-3% |
| EfficientNet | 26-30% | 29-34% | +2-4% |

### Efficiency (Parameters & FLOPs)
| Model | Parameters | FLOPs | Training Time |
|-------|-----------|-------|----------------|
| CLIP | 154M | 5.2B | 8h |
| MobileNet | 3.5M | 0.3B | 4h |
| EfficientNet | 5.3M | 1.0B | 6h |

**Key Metric:** Graphs should increase both accuracy AND computational cost by similar percentage:
- Accuracy: +3%
- FLOPs: +10-15%
- Parameters: +1-5%

---

## Troubleshooting

### Error: `No such file or directory: data/coco/...`
**Solution:** Make sure you're running from the repository root:
```bash
cd graph_rag_blip
python3 phase_1_5k_poc/scripts/1_prepare_dataset.py
```

### Error: `CUDA out of memory`
**Solution:** Reduce batch size in `configs/training_params.yaml`:
```yaml
batch_size: 16  # Was 32
```

### Script hangs or takes too long
**Solution:** Check if GPU is being used:
```bash
# Apple Silicon
python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available())"

# NVIDIA GPU
nvidia-smi
```

### Results file is empty or shows 0% accuracy
**Solution:** Check the log file:
```bash
tail -100 logs/clip_baseline.log  # Look for errors
grep "ERROR\|Traceback\|Exception" logs/clip_baseline.log
```

---

## Next Phase

Once Phase 1 completes successfully:

1. **Phase 2:** Train same models on 82K images
2. **Phase 3:** Verify graphs show consistent +2-4% improvement at scale
3. **Phase 4:** Write paper section: "Graph-Augmented Models Scale Across Architectures"

---

## Citation

When publishing results, cite this setup:
```
Phase 1: 5K Proof of Concept
- Dataset: COCO val2014 subset (5,000 images)
- Models: CLIP, MobileNetV3-Small, EfficientNet-B0
- Training: From scratch (no pre-training)
- Metrics: Top-1 accuracy, FLOPs, parameters
- Code: phase_1_5k_poc/
```

---

## Questions?

1. **PHASE_1_GUIDE.md** - Detailed explanation of what's happening
2. **Each script has comments** - Look at line 1-50 of any script for detailed documentation
3. **Check log files** - Logs contain step-by-step training progress

Good luck! 🚀
