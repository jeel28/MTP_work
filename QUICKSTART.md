> **NOTE (Nov 9, 2026).** This is a planning / setup document written before the experiments finished.
> Any expected numbers or speed-ups here are plans, not results. See `FINAL_RESULTS.md` (project root) for the
> actual results.

# Quick Start Guide: Graph RAG Project

## ✅ What We've Created (Week 1, Days 1-3)

Your project structure is now ready:

```
graph_rag_blip/
├── models/
│   ├── clip_baseline.py          ✅ Pre-trained CLIP model
│   ├── gnn_module.py             ✅ Graph Neural Networks
│   └── graph_rag_model.py        ✅ Integrated Graph RAG
├── utils/
│   ├── text_to_graph.py          ✅ Caption → Knowledge Graph
│   └── graph_retrieval.py        ✅ Fast graph retrieval (FAISS)
├── configs/
│   └── default.yaml              ✅ Configuration file
├── requirements.txt              ✅ Dependencies
├── README.md                     ✅ Full documentation
└── QUICKSTART.md                 ✅ This file
```

## 🚀 Next Steps (Week 1, Days 4-7)

### Step 1: Install Dependencies
```bash
cd graph_rag_blip

# Install all requirements
pip install -r requirements.txt -q

# Install spaCy model for NER
python -m spacy download en_core_web_sm -q

# Verify installation
python -c "from models.clip_baseline import CLIPBaseline; print('✓ Setup OK')"
```

**Time**: 10-15 minutes
**Expected**: No errors, confirmation message

---

### Step 2: Test Individual Components (Day 4)

```bash
# Test 1: Text-to-Graph Conversion
python utils/text_to_graph.py

# Expected output:
# Caption: "A dog sitting with a person in outdoor park"
# Nodes: ['dog', 'person', 'outdoor', 'park']
# Edges: [('dog', 'person', 'sitting'), ...]
# Graph size: 4 nodes, 2 edges
```

```bash
# Test 2: Graph Retrieval
python utils/graph_retrieval.py

# Expected output:
# Adding 3 graphs to knowledge base...
# ✓ Knowledge base built with 3 vectors
# Retrieved 2 graphs
```

```bash
# Test 3: GNN Module
python models/gnn_module.py

# Expected output:
# Graph embedding shape: torch.Size([512])
# ✓ GNN test passed
```

**Time**: 5 minutes per test
**Expected**: All tests pass without errors

---

### Step 3: Test Full Model (Day 5)

Create a test script: `test_graph_rag.py`

```python
import torch
from models.graph_rag_model import create_graph_rag

# Create model
print("Creating Graph RAG model...")
model = create_graph_rag(use_graph=True, device="cpu")

# Build knowledge base
captions = [
    "A dog sitting with a person in outdoor park",
    "Person holding a cat near a tree",
    "Two dogs playing together in grass"
]
print(f"\nBuilding knowledge base from {len(captions)} captions...")
model.build_graph_knowledge_base(captions)

# Test forward pass
print("\nTesting forward pass...")
batch_size = 2
dummy_images = torch.randn(batch_size, 3, 224, 224)
test_texts = ["a dog", "a person"]

logits, metadata = model.forward(dummy_images, test_texts, use_graph=True)

print(f"✅ Forward pass successful!")
print(f"  Logits shape: {logits.shape}")
print(f"  Metadata keys: {list(metadata.keys())}")

# Test classification
print("\nTesting classification...")
probs = model.classify(dummy_images, ["dog", "person", "outdoor"], use_graph=True)
print(f"✅ Classification successful!")
print(f"  Probabilities shape: {probs.shape}")
print(f"  Probabilities: {probs}")
```

Run it:
```bash
cd graph_rag_blip
python test_graph_rag.py
```

**Time**: 5-10 minutes
**Expected**: All tests pass, model outputs correct shapes

---

### Step 4: Prepare Data (Day 6)

Link existing COCO data:
```bash
cd graph_rag_blip

# Create symlink to existing COCO data
ln -s clip_models/data/coco data/coco

# Verify
ls -la data/coco/
# Should show: images/ annotations/
```

**Time**: 2 minutes
**Expected**: Symlink created, data accessible

---

### Step 5: Create Training Script (Day 7)

Create `train_baseline.py`:

```python
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from models.graph_rag_model import create_graph_rag
import logging

logging.basicConfig(level=logging.INFO)

# Create model
device = "cpu"  # Change to "cuda" or "mps" if available
model = create_graph_rag(use_graph=False, device=device)  # Baseline: no graph

# Dummy data for testing
class DummyDataset(Dataset):
    def __init__(self, num_samples=10):
        self.num_samples = num_samples
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        image = torch.randn(3, 224, 224)
        text = f"object_{idx % 5}"
        return image, text

# Test training loop
dataset = DummyDataset(num_samples=10)
dataloader = DataLoader(dataset, batch_size=2)

optimizer = Adam(model.parameters(), lr=1e-5)

for epoch in range(1):
    for batch_idx, (images, texts) in enumerate(dataloader):
        # Forward pass
        logits, _ = model.forward(images.to(device), list(texts), use_graph=False)
        
        # Compute loss
        loss = model.compute_loss(logits)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if batch_idx % 5 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")

print("✅ Training loop test passed!")
```

Run it:
```bash
python train_baseline.py
```

**Time**: 10-15 minutes
**Expected**: Training loop runs without errors

---

## 📊 Week 1 Completion Checklist

After Week 1 (Days 1-7), you should have:

- ✅ Folder structure created
- ✅ All dependencies listed in requirements.txt
- ✅ CLIP baseline model implemented
- ✅ Text-to-graph converter working
- ✅ Graph retrieval system functional
- ✅ GNN module tested
- ✅ Full Graph RAG model integrated
- ✅ Configuration file ready
- ✅ README and documentation complete
- ✅ Data access configured
- ✅ Training loop tested

**Status**: Ready for Week 2 full experiments!

---

## 🎯 Week 2 Preview (Days 8-14)

Next week you'll:

1. **Days 8-9**: Run Experiment 1 (Baseline, no graph)
   - Train on 500 COCO images
   - Measure: mAP, FLOPs, memory, speed
   - Expected: 48-50% mAP

2. **Days 10-11**: Run Experiments 2-4 (Progressive components)
   - Test entity extraction, relations, retrieval
   - Each should add 1-2% mAP

3. **Days 12-14**: Full ablation + efficiency analysis
   - Run all 6 experiments
   - Measure FLOPs breakdown
   - Cross-dataset testing (Pascal VOC)
   - Create results table

**Goal**: Have complete ablation table by end of Week 2 ✓

---

## 🔧 Troubleshooting

**Q: Installation fails on dependencies**
```bash
# Try installing one by one
pip install torch
pip install transformers
pip install clip
# etc.
```

**Q: spaCy download is slow**
```bash
# Use offline mode
python -m spacy download en_core_web_sm --offline
```

**Q: CLIP download fails**
```bash
# Set custom cache
export HF_HOME=/path/to/cache
python -c "from transformers import CLIPModel; ..."
```

**Q: Memory issues on training test**
```python
# Reduce batch size in dataloader
DataLoader(dataset, batch_size=1)  # Was 2, now 1
```

---

## 📞 Need Help?

1. Check README.md for full documentation
2. Review code comments in each module
3. Look at default.yaml for configuration options
4. Test individual components (see Step 2 above)

---

**Status**: 🚀 Ready to go! You have all foundation pieces.

**Next Action**: Run `python test_graph_rag.py` to verify everything works!
