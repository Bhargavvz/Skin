# 🔬 Skin Cancer Detection

**State-of-the-art skin cancer detection using a 3-backbone ensemble model trained on the ISIC 2019 dataset, optimized for NVIDIA H100 GPUs.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🏗️ Architecture

This project uses a **SOTA ensemble model** inspired by SkinEHDLF and MedFusionNet architectures:

```
Input Image (384×384)
         │
    ┌────┴─────┬──────────────┐
    ▼          ▼              ▼
ConvNeXt-L  EfficientNetV2-L  Swin-V2-Base
 (197M)       (118M)           (87M)
    │          │              │
    └────┬─────┴──────────────┘
         │
  Attention-Based Feature Fusion
         │
    Classification Head
         │
    8 Skin Lesion Classes
```

### Backbones
| Backbone | Params | Pretrained | Strength |
|----------|--------|------------|----------|
| ConvNeXt-Large | 197M | ImageNet-22K | Strong spatial features |
| EfficientNetV2-L | 118M | ImageNet-21K | Efficient multi-scale |
| Swin-V2-Base | 87M | ImageNet-22K | Global self-attention |

### Classes (ISIC 2019)
| Code | Full Name | Type |
|------|-----------|------|
| MEL | Melanoma | ⚠️ Malignant |
| BCC | Basal Cell Carcinoma | ⚠️ Malignant |
| SCC | Squamous Cell Carcinoma | ⚠️ Malignant |
| AK | Actinic Keratosis | ⚠️ Pre-malignant |
| NV | Melanocytic Nevus | ✅ Benign |
| BKL | Benign Keratosis | ✅ Benign |
| DF | Dermatofibroma | ✅ Benign |
| VASC | Vascular Lesion | ✅ Benign |

---

## 📁 Project Structure

```
├── configs/
│   └── config.yaml              # All hyperparameters & paths
├── data/
│   └── download_data.py         # Kaggle download + data preparation
├── src/
│   ├── dataset.py               # Dataset + augmentations (Albumentations)
│   ├── models.py                # Ensemble model + Focal Loss
│   ├── trainer.py               # H100-optimized training loop
│   ├── evaluate.py              # Metrics, confusion matrix, ROC curves
│   ├── gradcam.py               # Grad-CAM visualizations
│   └── inference.py             # Production inference pipeline
├── scripts/
│   ├── train.sh                 # One-click training launcher
│   └── evaluate.sh              # One-click evaluation launcher
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Setup Kaggle API

```bash
# Place your Kaggle API key at:
# ~/.kaggle/kaggle.json
# Get it from: https://www.kaggle.com/settings → API → Create New Token
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Download & Prepare Data

```bash
python data/download_data.py --config configs/config.yaml
```

### 4. Train (One-Click)

```bash
bash scripts/train.sh
```

Or manually:
```bash
python src/trainer.py --config configs/config.yaml
```

### 5. Evaluate

```bash
bash scripts/evaluate.sh
```

### 6. Inference

```bash
# Single image
python src/inference.py --image path/to/skin_lesion.jpg --gradcam

# Batch
python src/inference.py --image-dir path/to/images/ --output-json results.json
```

---

## ⚡ H100 GPU Optimizations

This pipeline is specifically optimized for NVIDIA H100 (80GB HBM3):

| Optimization | Setting | Speedup |
|-------------|---------|---------|
| **BF16 Mixed Precision** | `torch.amp.autocast(dtype=bfloat16)` | ~2× |
| **torch.compile** | `mode='reduce-overhead'` | ~1.3× |
| **TF32 MatMul** | `allow_tf32=True` | ~1.2× |
| **Large Batch** | 128 × 2 accumulation = 256 effective | Throughput |
| **Optimized DataLoader** | 16 workers, pin_memory, persistent, prefetch=4 | I/O |
| **cuDNN Benchmark** | `cudnn.benchmark=True` | Kernels |

### 8-Hour Training Budget

```
Phase 1:  ~1 hour   → Data download & preprocessing
Phase 2:  ~6 hours  → Model training (50 epochs, early stop)
Phase 3:  ~1 hour   → Evaluation + Grad-CAM + Reports
```

Auto time-budget enforcement stops training before the 8h limit.

---

## 🧪 Training Features

- **Focal Loss** — Handles severe class imbalance (NV:MEL ≈ 15:1)
- **Class Weights** — Inverse frequency weighting per class
- **Mixup + CutMix** — Advanced batch-level regularization
- **Label Smoothing** — 0.1 smoothing for better calibration
- **Cosine Warmup LR** — 5-epoch warmup → cosine decay to 1e-6
- **Gradient Clipping** — Max norm 1.0 for stable training
- **Early Stopping** — Patience=7 on validation AUROC
- **TensorBoard** — Real-time loss, accuracy, AUROC, LR curves

### Data Augmentation Pipeline

| Transform | Purpose |
|-----------|---------|
| RandomResizedCrop (384×384) | Scale/crop invariance |
| HorizontalFlip + VerticalFlip | Rotational invariance |
| ShiftScaleRotate | Geometric robustness |
| HueSaturationValue | Color variation in dermoscopy |
| RandomBrightnessContrast | Lighting invariance |
| CLAHE | Enhance dermoscopic structures |
| CoarseDropout | Regularization (cutout-style) |
| GaussianNoise | Noise robustness |

---

## 📊 Evaluation Outputs

After training, you'll find:

```
outputs/
├── checkpoints/
│   ├── best.pt                      # Best model (by AUROC)
│   └── last.pt                      # Last epoch model
├── logs/
│   ├── tensorboard/                 # TensorBoard logs
│   └── training_log.csv             # Epoch-level metrics
└── visualizations/
    ├── confusion_matrix.png         # Raw + normalized
    ├── roc_curves.png               # Per-class ROC curves
    ├── training_curves.png          # Loss, accuracy, AUROC, LR
    ├── classification_report.txt    # Per-class precision/recall/F1
    └── gradcam/                     # Attention heatmaps per class
```

---

## 🔍 Inference API

```python
from src.inference import SkinCancerPredictor

predictor = SkinCancerPredictor(
    config_path="configs/config.yaml",
    checkpoint_path="outputs/checkpoints/best.pt",
)

result = predictor.predict_from_path("skin_lesion.jpg")
print(result["prediction"])        # "Melanoma"
print(result["confidence"])        # 0.94
print(result["is_potentially_malignant"])  # True
print(result["malignancy_probability"])    # 0.96
```

---

## 📋 Configuration

All hyperparameters are in `configs/config.yaml`. Key settings:

```yaml
model:
  backbones: [convnext_large, efficientnetv2_l, swinv2_base]
  fusion: attention-based

training:
  epochs: 50
  batch_size: 128
  optimizer: AdamW (lr=1e-4, wd=0.05)
  scheduler: cosine_warmup (warmup=5 epochs)
  loss: focal (gamma=2.0)

gpu:
  bf16: true
  torch_compile: true
  compile_mode: reduce-overhead
```

---

## 📜 Dataset

**ISIC 2019** — International Skin Imaging Collaboration Challenge 2019
- **25,331** dermoscopic images
- **8 diagnostic classes**
- Ground truth confirmed by histopathology
- Source: [Kaggle](https://www.kaggle.com/datasets/andrewmvd/isic-2019)

---

## ⚠️ Disclaimer

This tool is for **research and educational purposes only**. It is NOT a medical device and should NOT be used for clinical diagnosis. Always consult a qualified dermatologist for skin cancer screening.

---

## 📄 License

MIT License — See [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [ISIC Archive](https://www.isic-archive.com/) for the dermoscopic image dataset
- [timm](https://github.com/huggingface/pytorch-image-models) for pretrained model zoo
- Architecture inspired by [SkinEHDLF](https://doi.org/10.1016/j.artmed.2025.102925) and [MedFusionNet](https://doi.org/10.1038/s41598-025-88735-5)
