#!/bin/bash
# ============================================================================
# Skin Cancer Detection — Evaluation Launcher
# ============================================================================
# Run full evaluation on the test set with visualizations.
#
# Usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh --checkpoint outputs/checkpoints/epoch_25.pt
# ============================================================================

set -e

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo ""
echo -e "${CYAN}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${CYAN}║   📊 Skin Cancer Detection — Evaluation Pipeline       ║${NC}"
echo -e "${CYAN}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""

CONFIG="configs/config.yaml"
CHECKPOINT="${1:-outputs/checkpoints/best.pt}"

# Check checkpoint exists
if [ ! -f "${CHECKPOINT}" ]; then
    echo -e "${YELLOW}[ERROR] Checkpoint not found: ${CHECKPOINT}${NC}"
    echo "  Run training first: bash scripts/train.sh"
    exit 1
fi

echo -e "${YELLOW}[1/3] Running evaluation...${NC}"
python src/evaluate.py --config ${CONFIG} --checkpoint ${CHECKPOINT}

echo -e "\n${YELLOW}[2/3] Generating Grad-CAM visualizations...${NC}"
python src/gradcam.py --config ${CONFIG} --checkpoint ${CHECKPOINT} --num-samples 5

echo -e "\n${YELLOW}[3/3] Done!${NC}"
echo -e "${GREEN}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║   ✅ Evaluation Complete!                               ║${NC}"
echo -e "${GREEN}║                                                          ║${NC}"
echo -e "${GREEN}║   Reports:  outputs/visualizations/                     ║${NC}"
echo -e "${GREEN}║   Grad-CAM: outputs/visualizations/gradcam/             ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════════╝${NC}"
