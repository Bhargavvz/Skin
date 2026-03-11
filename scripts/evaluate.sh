#!/bin/bash
# ============================================================================
# Skin Cancer Detection — Evaluation Launcher
# ============================================================================
# Run full evaluation: metrics + TTA + Grad-CAM + ONNX export
#
# Usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh outputs/checkpoints/epoch_25.pt
# ============================================================================

set -e

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo ""
echo -e "${CYAN}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${CYAN}║   📊 Skin Cancer Detection — Full Evaluation Pipeline  ║${NC}"
echo -e "${CYAN}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""

CONFIG="configs/config.yaml"
CHECKPOINT="${1:-outputs/checkpoints/best.pt}"

if [ ! -f "${CHECKPOINT}" ]; then
    echo -e "${YELLOW}[ERROR] Checkpoint not found: ${CHECKPOINT}${NC}"
    echo "  Run training first: bash scripts/train.sh"
    exit 1
fi

echo -e "${YELLOW}[1/5] Running standard evaluation...${NC}"
python src/evaluate.py --config ${CONFIG} --checkpoint ${CHECKPOINT}

echo -e "\n${YELLOW}[2/5] Running TTA evaluation...${NC}"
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
ckpt = torch.load('${CHECKPOINT}', map_location=device, weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

dataloaders = create_dataloaders(config)
results = evaluate_with_tta(model, dataloaders['test'], device, config['model']['num_classes'], config['gpu']['bf16'])
"

echo -e "\n${YELLOW}[3/5] Generating Grad-CAM visualizations...${NC}"
python src/gradcam.py --config ${CONFIG} --checkpoint ${CHECKPOINT} --num-samples 5

echo -e "\n${YELLOW}[4/5] Exporting to ONNX...${NC}"
python src/export.py --config ${CONFIG} --checkpoint ${CHECKPOINT} --benchmark

echo -e "\n${YELLOW}[5/5] Done!${NC}"
echo -e "${GREEN}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║   ✅ Full Evaluation Complete!                          ║${NC}"
echo -e "${GREEN}║                                                          ║${NC}"
echo -e "${GREEN}║   Reports:   outputs/visualizations/                    ║${NC}"
echo -e "${GREEN}║   Grad-CAM:  outputs/visualizations/gradcam/            ║${NC}"
echo -e "${GREEN}║   ONNX:      outputs/exported/                         ║${NC}"
echo -e "${GREEN}║                                                          ║${NC}"
echo -e "${GREEN}║   🌐 Launch demo: python app.py --share                ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════════╝${NC}"
