"""
Skin Cancer Detection — Grad-CAM Visualization
===============================================
Generate Grad-CAM heatmaps showing which regions of the dermoscopic
image the model focuses on for its predictions. Useful for
interpretability and clinical trust.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import SkinCancerEnsemble
from src.dataset import get_val_transforms

import albumentations as A


class BackboneWrapper(torch.nn.Module):
    """
    Wrapper to extract a single backbone from the ensemble
    for Grad-CAM visualization.
    """

    def __init__(self, ensemble: SkinCancerEnsemble, backbone_idx: int):
        super().__init__()
        self.backbone = ensemble.backbones[backbone_idx]
        self.ensemble = ensemble
        self.backbone_idx = backbone_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the full ensemble but only return logits."""
        return self.ensemble(x)


def get_target_layer(model: SkinCancerEnsemble, backbone_idx: int):
    """
    Get the target layer for Grad-CAM from a specific backbone.
    """
    backbone = model.backbones[backbone_idx]
    backbone_name = model.backbone_names[backbone_idx]

    # Different architectures have different feature layer names
    if "convnext" in backbone_name:
        # ConvNeXt: last stage
        if hasattr(backbone, "stages"):
            return [backbone.stages[-1]]
        elif hasattr(backbone, "features"):
            return [backbone.features[-1]]
    elif "efficientnet" in backbone_name:
        # EfficientNet: conv_head or last blocks
        if hasattr(backbone, "conv_head"):
            return [backbone.conv_head]
        elif hasattr(backbone, "blocks"):
            return [backbone.blocks[-1]]
    elif "swin" in backbone_name:
        # Swin: last layer
        if hasattr(backbone, "layers"):
            return [backbone.layers[-1]]
        elif hasattr(backbone, "features"):
            return [backbone.features[-1]]

    # Fallback: try to find the last convolution-like layer
    target = None
    for name, module in backbone.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.LayerNorm)):
            target = module
    if target is not None:
        return [target]

    raise ValueError(f"Could not find target layer for backbone: {backbone_name}")


def generate_gradcam(
    model: SkinCancerEnsemble,
    image_path: str,
    config: dict,
    device: torch.device,
    target_class: Optional[int] = None,
) -> dict:
    """
    Generate Grad-CAM heatmaps for each backbone.
    
    Args:
        model: The ensemble model
        image_path: Path to input image
        config: Configuration dictionary
        device: Torch device
        target_class: Target class index (None = use predicted class)
        
    Returns:
        Dictionary with results for each backbone
    """
    # Load and preprocess image
    original_image = cv2.imread(image_path)
    if original_image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

    # Get transforms
    transform = get_val_transforms(config)
    transformed = transform(image=original_image)
    input_tensor = transformed["image"].unsqueeze(0).to(device)

    # Get prediction
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=-1)
        pred_class = logits.argmax(dim=-1).item()
        confidence = probs[0, pred_class].item()

    if target_class is None:
        target_class = pred_class

    results = {
        "predicted_class": pred_class,
        "target_class": target_class,
        "confidence": confidence,
        "probabilities": probs[0].cpu().numpy(),
        "heatmaps": {},
    }

    # Generate Grad-CAM for each backbone
    for idx, backbone_name in enumerate(model.backbone_names):
        try:
            target_layers = get_target_layer(model, idx)
            cam = GradCAM(model=model, target_layers=target_layers)

            targets = [ClassifierOutputTarget(target_class)]
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
            grayscale_cam = grayscale_cam[0]

            # Create overlay
            img_size = config["data"]["image_size"]
            resized_original = cv2.resize(original_image, (img_size, img_size))
            resized_float = resized_original.astype(np.float32) / 255.0
            overlay = show_cam_on_image(resized_float, grayscale_cam, use_rgb=True)

            results["heatmaps"][backbone_name] = {
                "cam": grayscale_cam,
                "overlay": overlay,
            }

            cam.batch_size = 1

        except Exception as e:
            print(f"  [WARN] Grad-CAM failed for {backbone_name}: {e}")

    return results


def visualize_gradcam_grid(
    results: dict,
    original_image: np.ndarray,
    class_names: List[str],
    save_path: str,
    img_size: int = 384,
) -> None:
    """
    Create a visualization grid with original image and Grad-CAM overlays.
    """
    num_backbones = len(results["heatmaps"])
    fig, axes = plt.subplots(1, num_backbones + 1, figsize=(6 * (num_backbones + 1), 6))

    if num_backbones == 0:
        return

    pred_class = results["predicted_class"]
    target_class = results["target_class"]
    confidence = results["confidence"]

    pred_name = class_names[pred_class] if pred_class < len(class_names) else f"Class {pred_class}"
    target_name = class_names[target_class] if target_class < len(class_names) else f"Class {target_class}"

    # Original image
    resized = cv2.resize(original_image, (img_size, img_size))
    axes[0].imshow(resized)
    axes[0].set_title(f"Original\nPred: {pred_name} ({confidence:.1%})", fontsize=12)
    axes[0].axis("off")

    # Grad-CAM overlays
    for i, (backbone_name, heatmap_data) in enumerate(results["heatmaps"].items()):
        axes[i + 1].imshow(heatmap_data["overlay"])
        short_name = backbone_name.split("_")[0].title()
        axes[i + 1].set_title(f"Grad-CAM: {short_name}\nTarget: {target_name}", fontsize=12)
        axes[i + 1].axis("off")

    plt.suptitle("Skin Cancer Detection — Model Attention", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_gradcam_on_samples(
    config: dict,
    checkpoint_path: str,
    image_dir: Optional[str] = None,
    num_samples: int = 5,
) -> None:
    """
    Run Grad-CAM on sample images from each class in the test set.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vis_dir = Path(config["project"]["visualization_dir"]) / "gradcam"
    vis_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  🔍 Grad-CAM Visualization — Skin Cancer Detection")
    print("=" * 70)

    # Load model
    model = SkinCancerEnsemble(
        num_classes=config["model"]["num_classes"],
        config=config,
        pretrained=False,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    class_names = config["data"]["classes"]

    # Get test images
    import pandas as pd
    test_csv = Path(config["data"]["csv_dir"]) / "test.csv"
    if not test_csv.exists():
        print("[ERROR] Test CSV not found. Run data preparation first.")
        return

    test_df = pd.read_csv(test_csv)

    # Sample images from each class
    total_generated = 0
    for class_idx, class_name in enumerate(class_names):
        class_df = test_df[test_df["label_idx"] == class_idx]
        if len(class_df) == 0:
            continue

        sample_df = class_df.sample(n=min(num_samples, len(class_df)), random_state=42)

        class_dir = vis_dir / class_name
        class_dir.mkdir(exist_ok=True)

        for i, (_, row) in enumerate(sample_df.iterrows()):
            img_path = row["image"]
            if not os.path.exists(img_path):
                continue

            try:
                original = cv2.imread(img_path)
                original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

                results = generate_gradcam(model, img_path, config, device)

                save_path = class_dir / f"{class_name}_sample_{i+1}.png"
                visualize_gradcam_grid(
                    results, original, class_names,
                    save_path=str(save_path),
                    img_size=config["data"]["image_size"],
                )
                total_generated += 1

            except Exception as e:
                print(f"  [WARN] Failed for {img_path}: {e}")

    print(f"\n  ✅ Generated {total_generated} Grad-CAM visualizations")
    print(f"  Saved to: {vis_dir}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM visualizations")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--image", type=str, default=None, help="Single image to visualize")
    parser.add_argument("--num-samples", type=int, default=5, help="Samples per class")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.image:
        # Single image mode
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SkinCancerEnsemble(
            num_classes=config["model"]["num_classes"],
            config=config,
            pretrained=False,
        ).to(device)

        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        original = cv2.imread(args.image)
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

        results = generate_gradcam(model, args.image, config, device)

        save_path = Path(config["project"]["visualization_dir"]) / "gradcam_single.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)

        visualize_gradcam_grid(
            results, original, config["data"]["classes"],
            save_path=str(save_path),
        )

        class_names = config["data"]["classes"]
        pred_name = class_names[results["predicted_class"]]
        print(f"\nPrediction: {pred_name} ({results['confidence']:.1%})")
        print(f"Grad-CAM saved to: {save_path}")
    else:
        # Batch mode on test set
        run_gradcam_on_samples(config, args.checkpoint, num_samples=args.num_samples)


if __name__ == "__main__":
    main()
