#!/bin/bash
# ============================================================================
# Skin Cancer Detection — Training Launcher (Full Pipeline)
# ============================================================================
# One-click script:  Data → Train → Evaluate → TTA → Export → Done
# Total budget: 7 hours on H100
#
# Usage:
#   bash scripts/train.sh                    # Default config
#   bash scripts/train.sh --resume ckpt.pt   # Resume from checkpoint
# ============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

PIPELINE_START=$(date +%s)

echo ""
echo -e "${CYAN}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${CYAN}║   🔬 Skin Cancer Detection — Full Training Pipeline    ║${NC}"
echo -e "${CYAN}║   Optimized for NVIDIA H100 GPU  |  Budget: 7 hours   ║${NC}"
echo -e "${CYAN}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""

# ── Environment Setup ──────────────────────────────────────────────────────
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

CONFIG="configs/config.yaml"

# ── Phase 1: Prerequisites ────────────────────────────────────────────────
echo -e "${YELLOW}[Phase 1/6] Checking prerequisites...${NC}"

if ! command -v python &> /dev/null; then
    echo -e "${RED}[ERROR] Python not found!${NC}"
    exit 1
fi
echo -e "  ${GREEN}✓${NC} Python: $(python --version 2>&1)"

python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" 2>/dev/null
if [ $? -eq 0 ]; then
    GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
    GPU_MEM=$(python -c "import torch; print(f'{torch.cuda.get_device_properties(0).total_mem / (1024**3):.1f} GB')")
    echo -e "  ${GREEN}✓${NC} GPU: ${GPU_NAME} (${GPU_MEM})"
else
    echo -e "  ${RED}✗${NC} CUDA not available! Training will be very slow."
fi

python -c "import timm, albumentations, torchmetrics" 2>/dev/null
if [ $? -ne 0 ]; then
    echo -e "${YELLOW}  Installing dependencies...${NC}"
    pip install -r requirements.txt
fi
echo -e "  ${GREEN}✓${NC} Dependencies OK"

# ── Phase 2: Data Preparation ─────────────────────────────────────────────
echo -e "\n${YELLOW}[Phase 2/6] Preparing data...${NC}"

if [ ! -f "data/splits/train.csv" ]; then
    echo -e "  Data not prepared. Running download & preparation..."
    python data/download_data.py --config ${CONFIG}
else
    TRAIN_COUNT=$(wc -l < "data/splits/train.csv")
    echo -e "  ${GREEN}✓${NC} Training data ready (${TRAIN_COUNT} samples)"
fi

# ── Phase 3: Model Training ───────────────────────────────────────────────
echo -e "\n${YELLOW}[Phase 3/6] Training model (budget: 5.5 hours)...${NC}"
echo -e "  Config:     ${CONFIG}"
echo -e "  Start time: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

python src/trainer.py --config ${CONFIG} "$@"
TRAIN_EXIT=$?

if [ ${TRAIN_EXIT} -ne 0 ]; then
    echo -e "${RED}[ERROR] Training failed!${NC}"
    exit ${TRAIN_EXIT}
fi

# ── Phase 4: Evaluation + TTA ─────────────────────────────────────────────
echo -e "\n${YELLOW}[Phase 4/6] Evaluating on test set...${NC}"
python src/evaluate.py --config ${CONFIG} --checkpoint outputs/checkpoints/best.pt

echo -e "\n${YELLOW}         Running TTA evaluation...${NC}"
python -c "
import yaml, torch, sys
sys.path.insert(0, '.')
from src.models import SkinCancerEnsemble
from src.dataset import create_dataloaders
from src.tta import evaluate_with_tta

with open('${CONFIG}') as f:
    config = yaml.safe_load(f)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SkinCancerEnsemble(num_classes=config['model']['num_classes'], config=config, pretrained=False).to(device)
ckpt = torch.load('outputs/checkpoints/best.pt', map_location=device, weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

dataloaders = create_dataloaders(config)
results = evaluate_with_tta(model, dataloaders['test'], device, config['model']['num_classes'], config['gpu']['bf16'])
print(f\"\\nTTA Accuracy:  {results['tta_metrics']['val_acc']:.2f}%\")
print(f\"TTA AUROC:     {results['tta_metrics']['val_auroc']:.4f}\")
print(f\"TTA F1:        {results['tta_metrics']['val_f1']:.4f}\")
"

# ── Phase 5: Grad-CAM Visualizations ──────────────────────────────────────
echo -e "\n${YELLOW}[Phase 5/6] Generating Grad-CAM visualizations...${NC}"
python src/gradcam.py --config ${CONFIG} --checkpoint outputs/checkpoints/best.pt --num-samples 5

# ── Phase 6: ONNX Export ──────────────────────────────────────────────────
echo -e "\n${YELLOW}[Phase 6/6] Exporting model to ONNX...${NC}"
python src/export.py --config ${CONFIG} --checkpoint outputs/checkpoints/best.pt --benchmark

# ── Summary ────────────────────────────────────────────────────────────────
PIPELINE_END=$(date +%s)
TOTAL_SECS=$((PIPELINE_END - PIPELINE_START))
TOTAL_HRS=$(echo "scale=2; ${TOTAL_SECS}/3600" | bc)

echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║   ✅ Full Pipeline Complete!                            ║${NC}"
echo -e "${GREEN}║                                                          ║${NC}"
echo -e "${GREEN}║   Total time:  ${TOTAL_HRS} hours                              ║${NC}"
echo -e "${GREEN}║                                                          ║${NC}"
echo -e "${GREEN}║   📁 Outputs:                                           ║${NC}"
echo -e "${GREEN}║   ├── outputs/checkpoints/best.pt      (model)          ║${NC}"
echo -e "${GREEN}║   ├── outputs/logs/                     (TensorBoard)   ║${NC}"
echo -e "${GREEN}║   ├── outputs/visualizations/           (plots)         ║${NC}"
echo -e "${GREEN}║   ├── outputs/exported/                 (ONNX)          ║${NC}"
echo -e "${GREEN}║   └── outputs/visualizations/gradcam/   (heatmaps)     ║${NC}"
echo -e "${GREEN}║                                                          ║${NC}"
echo -e "${GREEN}║   🌐 Launch web demo:                                   ║${NC}"
echo -e "${GREEN}║      python app.py --share                              ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""
