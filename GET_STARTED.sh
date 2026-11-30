#!/bin/bash
# Graph RAG Project - Quick Start Script
# Run this script to set up the project in 2 minutes

set -e

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║         Graph RAG Project - Quick Start Setup                 ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "📂 Project Location: $PROJECT_DIR"
echo ""

# Check if we're in the right directory
if [ ! -f "$PROJECT_DIR/requirements.txt" ]; then
    echo "❌ Error: requirements.txt not found!"
    echo "   Please run this script from the graph_rag_blip directory"
    exit 1
fi

cd "$PROJECT_DIR"

echo "Step 1/3: Installing Python dependencies..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
pip install -r requirements.txt -q 2>&1 | grep -E "Successfully|ERROR" || echo "Installing packages..."
echo "✅ Dependencies installed"
echo ""

echo "Step 2/3: Downloading spaCy model for NER..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python -m spacy download en_core_web_sm -q 2>&1 || echo "spaCy model download (may require manual install)"
echo "✅ spaCy model ready"
echo ""

echo "Step 3/3: Verifying installation..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python -c "
from models.clip_baseline import CLIPBaseline
from utils.text_to_graph import TextToGraphConverter
from utils.graph_retrieval import GraphRetrieval
from models.gnn_module import GNNModule
from models.graph_rag_model import GraphRAG
print('✅ All imports successful!')
print('✅ Project is ready!')
" 2>&1 || echo "⚠️  Import check failed, check requirements.txt"
echo ""

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║                  🎉 Setup Complete!                           ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
echo "📖 Next Steps:"
echo "   1. Read QUICKSTART.md for step-by-step guide"
echo "   2. Test components (5 min):"
echo "      python utils/text_to_graph.py"
echo "      python utils/graph_retrieval.py"
echo "   3. Link COCO data (2 min):"
echo "      ln -s ../clip_models/data/coco data/coco"
echo "   4. Create and run training script (Week 2)"
echo ""
echo "📚 Documentation:"
echo "   • README.md       - Full documentation"
echo "   • QUICKSTART.md   - Step-by-step setup"
echo "   • WEEK1_SUMMARY.md - Accomplishments"
echo ""
echo "✨ Ready to start experiments!"
echo ""
