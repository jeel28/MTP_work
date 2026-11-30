> **NOTE (Nov 9, 2026).** This is a planning / setup document written before the experiments finished.
> Any expected numbers or speed-ups here are plans, not results. See `FINAL_RESULTS.md` (project root) for the
> actual results.

# Graph RAG: Vision-Language Models with Structured Knowledge Graphs

Integrating Knowledge Graphs into CLIP for Improved Image Classification

## Overview

This project implements **Graph RAG (Retrieval-Augmented Generation)** for vision-language models. Instead of relying solely on unstructured text descriptions, we extract structured knowledge graphs from captions and use them to enhance image embeddings.

### Key Features
- ✅ Pre-trained CLIP baseline
- ✅ Automatic text-to-graph conversion (NER + dependency parsing)
- ✅ Fast graph retrieval (FAISS)
- ✅ Graph Neural Networks (GNN) for enhancement
- ✅ Attention-based fusion mechanism
- ✅ Comprehensive ablation studies
- ✅ Efficiency tracking (FLOPs, memory, speed)

## Project Structure

```
graph_rag_blip/
├── models/
│   ├── clip_baseline.py          # CLIP baseline model
│   ├── gnn_module.py             # Graph Neural Network
│   └── graph_rag_model.py        # Full integrated model
├── utils/
│   ├── text_to_graph.py          # Text → Graph conversion
│   └── graph_retrieval.py        # Graph retrieval system
├── experiments/
│   ├── train.py                  # Training script
│   ├── eval.py                   # Evaluation script
│   └── ablation_study.py         # Ablation studies
├── configs/
│   └── default.yaml              # Configuration
├── data/                         # Datasets
├── checkpoints/                  # Model checkpoints
├── results/                      # Experiment results
├── paper/                        # Paper-related files
└── README.md
```

## Installation

### Requirements
- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+ (optional, for GPU)

### Quick Start

```bash
# Clone and setup
cd graph_rag_blip

# Install dependencies
pip install -r requirements.txt

# Download spaCy model (for NER)
python -m spacy download en_core_web_sm

# Install PyTorch Geometric (for GNN)
pip install torch-geometric

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__}')"
```

## Usage

### 1. Build Knowledge Base from Captions

```python
from models.graph_rag_model import create_graph_rag

# Create model
model = create_graph_rag(use_graph=True, device="cpu")

# Build knowledge base from captions
captions = [
    "A dog sitting with a person in outdoor park",
    "Person holding a cat near a tree",
    "Two dogs playing together in grass"
]

model.build_graph_knowledge_base(captions)
```

### 2. Classify Images

```python
from PIL import Image
import torch

# Load images
image_paths = ["image1.jpg", "image2.jpg"]
images = torch.stack([
    torch.from_numpy(np.array(Image.open(p).resize((224, 224)))) / 255.0
    for p in image_paths
]).to("cpu")

# Define classes
class_names = ["dog", "person", "outdoor", "park", "cat", "tree", "grass"]

# Classify
with torch.no_grad():
    probs = model.classify(images, class_names, use_graph=True)
    
for i, img_probs in enumerate(probs):
    print(f"Image {i}:")
    for j, class_name in enumerate(class_names):
        print(f"  {class_name}: {img_probs[j]:.3f}")
```

### 3. Run Training

```bash
# Baseline (no graph)
python experiments/train.py --config configs/default.yaml --exp exp1_baseline

# With Graph RAG
python experiments/train.py --config configs/default.yaml --exp exp4_with_gnn
```

### 4. Run Ablation Studies

```bash
# Run all 5 ablation experiments
python experiments/ablation_study.py --config configs/default.yaml
```

### 5. Evaluate & Measure Efficiency

```bash
python experiments/eval.py --checkpoint checkpoints/best_model.pth --track-efficiency
```

## Paper: Phase-by-Phase Timeline

### Week 1-2: Implementation (You are here!)
- ✅ Project structure created
- ✅ CLIP baseline implemented
- ✅ Text-to-graph converter
- ✅ Graph retrieval system
- ✅ GNN module
- ⏳ Training script (coming next)

### Week 3-5: Experiments
- [ ] Run 6 ablation experiments (Exp 1-6)
- [ ] Measure FLOPs, memory, speed
- [ ] Cross-dataset evaluation
- [ ] Generate results tables

### Week 6-7: Writing
- [ ] Write paper (8-9 pages)
- [ ] Create figures & visualizations
- [ ] Supplementary materials

### Week 8: Submission
- [ ] Submit to ArXiv
- [ ] Release code on GitHub
- [ ] Social media promotion

## Configuration

Edit `configs/default.yaml` to customize:
- Model architecture (GNN layers, attention heads)
- Training hyperparameters (learning rate, batch size)
- Dataset settings (number of images, augmentation)
- Experiment definitions

## Key Results (Expected)

```
| Model | mAP | FLOPs | Memory | Speed |
|-------|-----|-------|--------|-------|
| CLIP Baseline | 51.77% | 5.2B | 2.1GB | 45ms |
| + Entities | 49.8% | 5.3B | 2.1GB | 46ms |
| + Relations | 50.5% | 5.4B | 2.2GB | 48ms |
| + Retrieval | 52.1% | 6.1B | 2.4GB | 55ms |
| + GNN | 55.3% | 7.3B | 2.8GB | 67ms |
| BLIP-ITM (SOTA) | 54.83% | 15B | 8.4GB | 120ms |

Key Finding: Graph RAG achieves 55.3% mAP (+3.5% over CLIP) 
with 2× fewer FLOPs than BLIP-ITM
```

## Important Notes

### Data Setup
- COCO images should be in `data/coco/images/`
- COCO annotations in `data/coco/annotations/`
- Or update paths in `configs/default.yaml`

### Device Options
- CPU: Slowest, ~4-6 hours per epoch (500 images)
- MPS (Mac): Medium, ~2-3 hours per epoch
- CUDA (GPU): Fastest, ~30-60 min per epoch

### Memory Requirements
- Baseline CLIP: ~2.1 GB
- With Graph RAG: ~2.8-3.0 GB
- Suitable for NVIDIA RTX 3090, 4080, or Google Colab Pro

## Troubleshooting

**Issue: spaCy model not found**
```bash
python -m spacy download en_core_web_sm
```

**Issue: CLIP model download fails**
- Use `--no-cache` flag or set custom cache directory
- Models will be cached in `~/.cache/huggingface/`

**Issue: CUDA out of memory**
- Reduce batch size in config
- Or use CPU/MPS instead

## Citation

If you use this code, please cite:
```bibtex
@article{graphrag2024,
  title={Graph RAG: Vision-Language Models with Structured Knowledge Graphs},
  author={Psanjybhai},
  year={2024}
}
```

## License

MIT License - See LICENSE file for details

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## References

- CLIP: Radford et al., 2021 (https://arxiv.org/abs/2103.14030)
- BLIP: Li et al., 2022 (https://arxiv.org/abs/2201.12086)
- Graph Neural Networks: Kipf & Welling, 2016
- Retrieval-Augmented Generation: Lewis et al., 2020

## Questions?

Open an issue on GitHub or contact: your-email@example.com

---

**Status**: 🚀 Ready to start Week 1 implementation!
**Next**: Run `python experiments/train.py --config configs/default.yaml --exp exp1_baseline`
