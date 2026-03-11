# 🔬 Skin Cancer Detection

**State-of-the-art skin cancer detection using a 3-backbone ensemble model trained on the ISIC 2019 dataset, optimized for NVIDIA H100 GPUs.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🏗️ Architecture

**SOTA ensemble model** inspired by SkinEHDLF and MedFusionNet:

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
├── app.py                           # 🌐 Gradio web demo
├── configs/
│   └── config.yaml                  # All hyperparameters & paths
├── data/
│   └── download_data.py             # Kaggle download + data preparation
├── src/
│   ├── dataset.py                   # Dataset + augmentations (Albumentations)
│   ├── models.py                    # Ensemble model + Focal Loss
│   ├── trainer.py                   # H100-optimized training loop
│   ├── evaluate.py                  # Metrics, confusion matrix, ROC curves
│   ├── tta.py                       # Test-Time Augmentation
│   ├── gradcam.py                   # Grad-CAM visualizations
│   ├── export.py                    # ONNX & TensorRT export
│   └── inference.py                 # Production inference pipeline
├── scripts/
│   ├── train.sh                     # One-click full pipeline (7 hours)
│   └── evaluate.sh                  # One-click evaluation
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
# Place your Kaggle API key at ~/.kaggle/kaggle.json
# Get it from: https://www.kaggle.com/settings → API → Create New Token
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Full Pipeline (One-Click — 7 hours on H100)

```bash
bash scripts/train.sh
```

This runs the complete pipeline:
1. **Data download & preparation** (~30 min)
2. **Model training** (~5.5 hours, early stopping)
3. **Standard evaluation** (metrics + confusion matrix + ROC)
4. **TTA evaluation** (+1-2% accuracy boost)
5. **Grad-CAM visualizations** (model interpretability)  
6. **ONNX export** (production deployment)

### 4. Launch Web Demo

```bash
python app.py --share  # Creates a public Gradio link
```

---

## ⚡ H100 GPU Optimizations

| Optimization | Setting | Speedup |
|-------------|---------|---------|
| **BF16 Mixed Precision** | `torch.amp.autocast(dtype=bfloat16)` | ~2× |
| **torch.compile** | `mode='reduce-overhead'` | ~1.3× |
| **TF32 MatMul** | `allow_tf32=True` | ~1.2× |
| **Large Batch** | 128 × 2 accumulation = 256 effective | Throughput |
| **Optimized DataLoader** | 16 workers, pin_memory, persistent, prefetch=4 | I/O |
| **cuDNN Benchmark** | `cudnn.benchmark=True` | Kernels |

### 7-Hour Pipeline Budget

```
Phase 1:  ~30 min    → Data download & preprocessing
Phase 2:  ~5.5 hours → Model training (50 epochs, early stop)
Phase 3:  ~30 min    → Evaluation + TTA + Grad-CAM
Phase 4:  ~30 min    → ONNX export + benchmarking
```

---

## 🧪 Training Features

- **Focal Loss** — Handles severe class imbalance (NV:MEL ≈ 15:1)
- **Class Weights** — Inverse frequency weighting per class
- **Mixup + CutMix** — Advanced batch-level regularization
- **Label Smoothing** — 0.1 smoothing for calibration
- **Cosine Warmup LR** — 5-epoch warmup → cosine decay
- **Gradient Clipping** — Max norm 1.0 for stability
- **Early Stopping** — Patience=7 on validation AUROC
- **TensorBoard** — Real-time training curves

### Data Augmentation Pipeline

| Transform | Purpose |
|-----------|---------|
| RandomResizedCrop (384×384) | Scale/crop invariance |
| HorizontalFlip + VerticalFlip | Rotational invariance |
| ShiftScaleRotate | Geometric robustness |
| HueSaturationValue | Color variation in dermoscopy |
| CLAHE | Enhance dermoscopic structures |
| CoarseDropout | Regularization (cutout-style) |
| GaussianNoise | Noise robustness |

---

## � Test-Time Augmentation (TTA)

Boosts accuracy by **1-2%** by averaging predictions over 6 geometric views:

| Augmentation | Description |
|-------------|-------------|
| Original | No modification |
| HFlip | Horizontal flip |
| VFlip | Vertical flip |
| HVFlip | Both flips |
| Rot90 | 90° rotation |
| Rot270 | 270° rotation |

```python
from src.tta import TTAPredictor

tta = TTAPredictor(model, device)
probs = tta.predict(images)  # Averaged probabilities
```

---

## 📦 Model Export

### ONNX Export
```bash
python src/export.py --checkpoint outputs/checkpoints/best.pt --benchmark
```

### TensorRT (Optional — for max inference speed on NVIDIA GPUs)
```bash
python src/export.py --checkpoint outputs/checkpoints/best.pt --tensorrt
```

### ONNX Runtime Inference (no PyTorch needed)
```python
from src.export import ONNXPredictor

predictor = ONNXPredictor("outputs/exported/skin_cancer_model.onnx")
probs = predictor.predict(preprocessed_image)
```

---

## 🌐 Web Demo (Gradio)

Interactive web application with:
- 📸 Drag & drop image upload
- 🔍 Real-time prediction with confidence scores
- ⚠️ Malignancy risk assessment
- 🔄 TTA toggle for higher accuracy
- 📊 Detailed per-class breakdown

```bash
python app.py              # Local (http://localhost:7860)
python app.py --share      # Public link
python app.py --port 8080  # Custom port
```

---

## 📊 Evaluation Outputs

```
outputs/
├── checkpoints/
│   ├── best.pt                          # Best model (by AUROC)
│   └── last.pt                          # Last epoch
├── exported/
│   └── skin_cancer_model.onnx           # ONNX model
├── logs/
│   ├── tensorboard/                     # TensorBoard logs
│   └── training_log.csv                 # Epoch metrics
└── visualizations/
    ├── confusion_matrix.png             # Raw + normalized
    ├── roc_curves.png                   # Per-class ROC
    ├── training_curves.png              # Loss, acc, AUROC, LR
    ├── classification_report.txt        # Full report
    └── gradcam/                         # Attention heatmaps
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
print(result["prediction"])              # "Melanoma"
print(result["confidence"])              # 0.94
print(result["is_potentially_malignant"])# True
print(result["malignancy_probability"])  # 0.96
```

CLI:
```bash
python src/inference.py --image lesion.jpg --gradcam
python src/inference.py --image-dir ./images/ --output-json results.json
```

---

## 📜 Dataset

**ISIC 2019** — International Skin Imaging Collaboration
- **25,331** dermoscopic images
- **8 diagnostic classes**
- Ground truth confirmed by histopathology
- Source: [Kaggle](https://www.kaggle.com/datasets/andrewmvd/isic-2019)

---

## ⚠️ Disclaimer

This tool is for **research and educational purposes only**. It is NOT a medical device and should NOT be used for clinical diagnosis. Always consult a qualified dermatologist for skin cancer screening.

---

## 📄 License

MIT License

## 🙏 Acknowledgments

- [ISIC Archive](https://www.isic-archive.com/) for the dermoscopic image dataset
- [timm](https://github.com/huggingface/pytorch-image-models) for pretrained model zoo
- Architecture inspired by [SkinEHDLF](https://doi.org/10.1016/j.artmed.2025.102925) and [MedFusionNet](https://doi.org/10.1038/s41598-025-88735-5)
