#!/bin/bash
# ============================================================================
# Skin Cancer Detection — Training Launcher
# ============================================================================
# One-click script to launch H100-optimized training.
#
# Usage:
#   bash scripts/train.sh                    # Default config
#   bash scripts/train.sh --resume ckpt.pt   # Resume from checkpoint
# ============================================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo ""
echo -e "${CYAN}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${CYAN}║   🔬 Skin Cancer Detection — Training Pipeline         ║${NC}"
echo -e "${CYAN}║   Optimized for NVIDIA H100 GPU                        ║${NC}"
echo -e "${CYAN}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""

# ── Environment Setup ──────────────────────────────────────────────────────
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1
export TOKENIZERS_PARALLELISM=false

# Maximize GPU performance
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_ASYNC_ERROR_HANDLING=1

# Memory optimization
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ── Check Prerequisites ───────────────────────────────────────────────────
echo -e "${YELLOW}[1/4] Checking prerequisites...${NC}"

# Check Python
if ! command -v python &> /dev/null; then
    echo -e "${RED}[ERROR] Python not found!${NC}"
    exit 1
fi
echo -e "  ${GREEN}✓${NC} Python: $(python --version 2>&1)"

# Check CUDA
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" 2>/dev/null
if [ $? -eq 0 ]; then
    GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
    GPU_MEM=$(python -c "import torch; print(f'{torch.cuda.get_device_properties(0).total_mem / (1024**3):.1f} GB')")
    echo -e "  ${GREEN}✓${NC} GPU: ${GPU_NAME} (${GPU_MEM})"
else
    echo -e "  ${RED}✗${NC} CUDA not available! Training will be very slow."
fi

# Check dependencies
python -c "import timm, albumentations, torchmetrics" 2>/dev/null
if [ $? -ne 0 ]; then
    echo -e "${YELLOW}  Installing dependencies...${NC}"
    pip install -r requirements.txt
fi
echo -e "  ${GREEN}✓${NC} Dependencies OK"

# ── Check Data ─────────────────────────────────────────────────────────────
echo -e "\n${YELLOW}[2/4] Checking data...${NC}"

CONFIG="configs/config.yaml"
DATA_DIR="data/splits"

if [ ! -f "${DATA_DIR}/train.csv" ]; then
    echo -e "  ${YELLOW}Data not prepared. Running download & preparation...${NC}"
    python data/download_data.py --config ${CONFIG}
else
    TRAIN_COUNT=$(wc -l < "${DATA_DIR}/train.csv")
    echo -e "  ${GREEN}✓${NC} Training data ready (${TRAIN_COUNT} samples)"
fi

# ── Launch Training ────────────────────────────────────────────────────────
echo -e "\n${YELLOW}[3/4] Launching training...${NC}"
echo -e "  Config:     ${CONFIG}"
echo -e "  Start time: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# Pass any extra arguments (e.g., --resume checkpoint.pt)
python src/trainer.py --config ${CONFIG} "$@"

TRAIN_EXIT=$?

# ── Post-Training ─────────────────────────────────────────────────────────
echo ""
if [ ${TRAIN_EXIT} -eq 0 ]; then
    echo -e "${YELLOW}[4/4] Running evaluation on test set...${NC}"
    python src/evaluate.py --config ${CONFIG} --checkpoint outputs/checkpoints/best.pt
    
    echo ""
    echo -e "${GREEN}╔══════════════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║   ✅ Training & Evaluation Complete!                    ║${NC}"
    echo -e "${GREEN}║                                                          ║${NC}"
    echo -e "${GREEN}║   Best model:   outputs/checkpoints/best.pt             ║${NC}"
    echo -e "${GREEN}║   Logs:         outputs/logs/                           ║${NC}"
    echo -e "${GREEN}║   Visuals:      outputs/visualizations/                 ║${NC}"
    echo -e "${GREEN}╚══════════════════════════════════════════════════════════╝${NC}"
else
    echo -e "${RED}[ERROR] Training failed with exit code ${TRAIN_EXIT}${NC}"
    exit ${TRAIN_EXIT}
fi
