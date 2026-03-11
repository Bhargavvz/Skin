"""
Skin Cancer Detection — Inference Pipeline
===========================================
Production-ready inference for single images or batches.
Outputs predicted class, confidence scores, and optional Grad-CAM overlay.

Usage:
    # Single image
    python src/inference.py --image path/to/image.jpg
    
    # Batch directory
    python src/inference.py --image-dir path/to/images/
    
    # With Grad-CAM
    python src/inference.py --image path/to/image.jpg --gradcam
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import SkinCancerEnsemble
from src.dataset import get_val_transforms
from src.gradcam import generate_gradcam, visualize_gradcam_grid


class SkinCancerPredictor:
    """
    Production-ready predictor for skin cancer detection.
    
    Loads a trained ensemble model and provides easy-to-use
    prediction methods for single images or batches.
    """

    def __init__(
        self,
        config_path: str = "configs/config.yaml",
        checkpoint_path: str = "outputs/checkpoints/best.pt",
        device: Optional[str] = None,
    ):
        """
        Initialize the predictor.
        
        Args:
            config_path: Path to configuration file
            checkpoint_path: Path to model checkpoint
            device: Device to use ('cuda' or 'cpu'). Auto-detected if None.
        """
        # Load config
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # Setup device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load model
        print(f"[Predictor] Loading model on {self.device}...")
        self.model = SkinCancerEnsemble(
            num_classes=self.config["model"]["num_classes"],
            config=self.config,
            pretrained=False,
        ).to(self.device)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # Get transforms
        self.transform = get_val_transforms(self.config)

        # Class information
        self.class_names = self.config["data"]["classes"]
        self.class_full_names = self.config["data"]["class_full_names"]
        self.num_classes = self.config["model"]["num_classes"]

        # BF16 support
        self.use_bf16 = self.config["gpu"]["bf16"] and self.device.type == "cuda"

        print(f"[Predictor] Ready! ({self.num_classes} classes, BF16={self.use_bf16})")

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess a single image for model input."""
        if image.shape[-1] == 4:  # RGBA
            image = image[:, :, :3]
        transformed = self.transform(image=image)
        return transformed["image"].unsqueeze(0)

    @torch.no_grad()
    def predict(
        self,
        image: np.ndarray,
        top_k: int = 3,
    ) -> Dict:
        """
        Predict skin lesion class for a single image.
        
        Args:
            image: RGB image as numpy array [H, W, 3]
            top_k: Number of top predictions to return
            
        Returns:
            Dictionary with prediction results
        """
        input_tensor = self.preprocess(image).to(self.device)

        if self.use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(input_tensor)
        else:
            logits = self.model(input_tensor)

        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()

        # Top-k predictions
        top_indices = np.argsort(probs)[::-1][:top_k]

        predictions = []
        for idx in top_indices:
            predictions.append({
                "class": self.class_names[idx],
                "full_name": self.class_full_names.get(self.class_names[idx], ""),
                "confidence": float(probs[idx]),
                "class_idx": int(idx),
            })

        # Risk assessment
        pred_class = self.class_names[top_indices[0]]
        malignant_classes = {"MEL", "BCC", "SCC", "AK"}
        is_malignant = pred_class in malignant_classes
        malignant_prob = sum(probs[i] for i, c in enumerate(self.class_names) if c in malignant_classes)

        return {
            "prediction": predictions[0]["full_name"],
            "class": predictions[0]["class"],
            "confidence": predictions[0]["confidence"],
            "is_potentially_malignant": is_malignant,
            "malignancy_probability": float(malignant_prob),
            "top_predictions": predictions,
            "all_probabilities": {
                self.class_names[i]: float(probs[i]) for i in range(self.num_classes)
            },
        }

    def predict_from_path(
        self,
        image_path: str,
        top_k: int = 3,
    ) -> Dict:
        """Predict from an image file path."""
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.predict(image, top_k=top_k)
        result["image_path"] = image_path
        return result

    def predict_batch(
        self,
        image_dir: str,
        top_k: int = 3,
        extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
    ) -> List[Dict]:
        """
        Predict on all images in a directory.
        
        Args:
            image_dir: Directory containing images
            top_k: Number of top predictions per image
            extensions: Allowed file extensions
            
        Returns:
            List of prediction dictionaries
        """
        image_dir = Path(image_dir)
        image_paths = []
        for ext in extensions:
            image_paths.extend(image_dir.glob(f"*{ext}"))
            image_paths.extend(image_dir.glob(f"*{ext.upper()}"))

        image_paths = sorted(set(image_paths))
        print(f"[Predictor] Found {len(image_paths)} images in {image_dir}")

        results = []
        for img_path in image_paths:
            try:
                result = self.predict_from_path(str(img_path), top_k=top_k)
                results.append(result)
            except Exception as e:
                print(f"  [WARN] Failed on {img_path.name}: {e}")

        return results


def format_prediction(result: dict) -> str:
    """Format a prediction result for console output."""
    lines = []
    lines.append("─" * 60)
    if "image_path" in result:
        lines.append(f"  Image: {Path(result['image_path']).name}")
    lines.append(f"  Prediction: {result['prediction']}")
    lines.append(f"  Confidence: {result['confidence']:.1%}")

    if result["is_potentially_malignant"]:
        lines.append(f"  ⚠️  POTENTIALLY MALIGNANT (prob: {result['malignancy_probability']:.1%})")
    else:
        lines.append(f"  ✅ Likely benign (malignancy prob: {result['malignancy_probability']:.1%})")

    lines.append("")
    lines.append("  Top predictions:")
    for i, pred in enumerate(result["top_predictions"], 1):
        bar = "█" * int(pred["confidence"] * 30)
        lines.append(f"    {i}. {pred['full_name']:30s} {pred['confidence']:6.1%} {bar}")

    lines.append("─" * 60)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Skin Cancer Detection — Inference")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--image", type=str, default=None, help="Path to a single image")
    parser.add_argument("--image-dir", type=str, default=None, help="Directory of images")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM visualization")
    parser.add_argument("--output-json", type=str, default=None, help="Save results to JSON")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    args = parser.parse_args()

    # Initialize predictor
    predictor = SkinCancerPredictor(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    results = []

    if args.image:
        # Single image prediction
        result = predictor.predict_from_path(args.image, top_k=args.top_k)
        results.append(result)
        print(format_prediction(result))

        # Grad-CAM
        if args.gradcam:
            print("\nGenerating Grad-CAM visualization...")
            original = cv2.imread(args.image)
            original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

            cam_results = generate_gradcam(
                predictor.model, args.image, predictor.config, predictor.device
            )

            save_dir = Path(predictor.config["project"]["visualization_dir"])
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"gradcam_{Path(args.image).stem}.png"

            visualize_gradcam_grid(
                cam_results, original, predictor.class_names,
                save_path=str(save_path),
                img_size=predictor.config["data"]["image_size"],
            )
            print(f"Grad-CAM saved to: {save_path}")

    elif args.image_dir:
        # Batch prediction
        results = predictor.predict_batch(args.image_dir, top_k=args.top_k)

        print(f"\n{'='*60}")
        print(f"  Batch Results — {len(results)} images")
        print(f"{'='*60}\n")

        for result in results:
            print(format_prediction(result))

        # Summary statistics
        malignant_count = sum(1 for r in results if r["is_potentially_malignant"])
        print(f"\n{'='*60}")
        print(f"  Summary")
        print(f"{'='*60}")
        print(f"  Total images:          {len(results)}")
        print(f"  Potentially malignant: {malignant_count}")
        print(f"  Likely benign:         {len(results) - malignant_count}")
        print(f"{'='*60}\n")

    else:
        parser.print_help()
        return

    # Save to JSON
    if args.output_json and results:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to: {args.output_json}")


if __name__ == "__main__":
    main()
