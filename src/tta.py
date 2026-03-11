"""
Skin Cancer Detection — Test-Time Augmentation (TTA)
====================================================
Boosts accuracy by 1-2% by averaging predictions over multiple
augmented views of the same image at inference time.

Augmentations applied:
    - Original
    - Horizontal flip
    - Vertical flip
    - Horizontal + Vertical flip
    - 90° rotation
    - 270° rotation

All predictions are averaged (soft ensemble) for the final output.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, List


class TTAPredictor:
    """
    Test-Time Augmentation wrapper for any image classification model.
    
    Applies geometric augmentations at inference and averages the
    softmax predictions for improved accuracy and calibration.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        use_bf16: bool = True,
        augmentations: Optional[List[str]] = None,
    ):
        """
        Args:
            model: Trained classification model
            device: Torch device
            use_bf16: Use BF16 for inference
            augmentations: List of augmentation names to apply.
                Options: 'original', 'hflip', 'vflip', 'hvflip', 'rot90', 'rot270'
                Default: all of the above
        """
        self.model = model
        self.device = device
        self.use_bf16 = use_bf16

        if augmentations is None:
            self.augmentations = [
                "original",
                "hflip",
                "vflip",
                "hvflip",
                "rot90",
                "rot270",
            ]
        else:
            self.augmentations = augmentations

        self.model.eval()
        print(f"[TTA] Initialized with {len(self.augmentations)} augmentations: "
              f"{', '.join(self.augmentations)}")

    @staticmethod
    def apply_augmentation(images: torch.Tensor, aug_name: str) -> torch.Tensor:
        """Apply a single augmentation to a batch of images."""
        if aug_name == "original":
            return images
        elif aug_name == "hflip":
            return torch.flip(images, dims=[3])  # Flip W
        elif aug_name == "vflip":
            return torch.flip(images, dims=[2])  # Flip H
        elif aug_name == "hvflip":
            return torch.flip(images, dims=[2, 3])  # Flip both
        elif aug_name == "rot90":
            return torch.rot90(images, k=1, dims=[2, 3])
        elif aug_name == "rot270":
            return torch.rot90(images, k=3, dims=[2, 3])
        elif aug_name == "rot180":
            return torch.rot90(images, k=2, dims=[2, 3])
        else:
            raise ValueError(f"Unknown augmentation: {aug_name}")

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """
        Run TTA prediction on a batch of images.
        
        Args:
            images: Input tensor [B, C, H, W] (already preprocessed)
            
        Returns:
            Averaged softmax probabilities [B, num_classes]
        """
        images = images.to(self.device)
        all_probs = []

        for aug_name in self.augmentations:
            augmented = self.apply_augmentation(images, aug_name)

            if self.use_bf16 and self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(augmented)
            else:
                logits = self.model(augmented)

            probs = F.softmax(logits.float(), dim=-1)
            all_probs.append(probs)

        # Average all predictions
        avg_probs = torch.stack(all_probs, dim=0).mean(dim=0)

        return avg_probs

    @torch.no_grad()
    def predict_with_details(self, images: torch.Tensor) -> dict:
        """
        Run TTA with detailed per-augmentation outputs.
        
        Returns:
            Dictionary with averaged probs and individual augmentation results
        """
        images = images.to(self.device)
        aug_results = {}

        for aug_name in self.augmentations:
            augmented = self.apply_augmentation(images, aug_name)

            if self.use_bf16 and self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(augmented)
            else:
                logits = self.model(augmented)

            probs = F.softmax(logits.float(), dim=-1)
            aug_results[aug_name] = {
                "probs": probs.cpu(),
                "preds": probs.argmax(dim=-1).cpu(),
            }

        # Average
        all_probs = torch.stack([r["probs"] for r in aug_results.values()], dim=0)
        avg_probs = all_probs.mean(dim=0)

        # Agreement score: how many augmentations agree on the prediction
        all_preds = torch.stack([r["preds"] for r in aug_results.values()], dim=0)
        final_preds = avg_probs.argmax(dim=-1)
        agreement = (all_preds == final_preds.unsqueeze(0)).float().mean(dim=0)

        return {
            "avg_probs": avg_probs,
            "final_preds": final_preds,
            "agreement_score": agreement,  # 1.0 = all augmentations agree
            "per_augmentation": aug_results,
            "num_augmentations": len(self.augmentations),
        }


def evaluate_with_tta(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int,
    use_bf16: bool = True,
    augmentations: Optional[List[str]] = None,
) -> dict:
    """
    Run evaluation with TTA on an entire dataloader.
    
    Returns:
        Dictionary with TTA metrics and comparison to non-TTA metrics
    """
    from src.evaluate import compute_metrics
    from tqdm import tqdm

    tta = TTAPredictor(model, device, use_bf16, augmentations)

    all_probs = []
    all_labels = []
    all_probs_no_tta = []

    for images, labels in tqdm(dataloader, desc="TTA Evaluation", dynamic_ncols=True):
        images = images.to(device)

        # TTA prediction
        tta_probs = tta.predict(images)
        all_probs.append(tta_probs.cpu())

        # Non-TTA prediction (baseline comparison)
        with torch.no_grad():
            if use_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(images)
            else:
                logits = model(images)
        baseline_probs = F.softmax(logits.float(), dim=-1)
        all_probs_no_tta.append(baseline_probs.cpu())

        all_labels.append(labels)

    all_probs = torch.cat(all_probs)
    all_probs_no_tta = torch.cat(all_probs_no_tta)
    all_labels = torch.cat(all_labels)

    # Convert probs to logits for compute_metrics (it expects logits)
    tta_logits = torch.log(all_probs + 1e-8)
    baseline_logits = torch.log(all_probs_no_tta + 1e-8)

    tta_metrics = compute_metrics(tta_logits, all_labels, num_classes)
    baseline_metrics = compute_metrics(baseline_logits, all_labels, num_classes)

    # Print comparison
    print("\n" + "=" * 60)
    print("  TTA vs Baseline Comparison")
    print("=" * 60)
    print(f"  {'Metric':<20s} {'Baseline':>10s} {'TTA':>10s} {'Δ':>10s}")
    print("  " + "-" * 50)
    for key in ["val_acc", "val_auroc", "val_f1"]:
        base_val = baseline_metrics.get(key, 0)
        tta_val = tta_metrics.get(key, 0)
        delta = tta_val - base_val
        sign = "+" if delta > 0 else ""
        print(f"  {key:<20s} {base_val:>10.4f} {tta_val:>10.4f} {sign}{delta:>9.4f}")
    print("=" * 60)

    return {
        "tta_metrics": tta_metrics,
        "baseline_metrics": baseline_metrics,
        "improvement": {
            key: tta_metrics.get(key, 0) - baseline_metrics.get(key, 0)
            for key in ["val_acc", "val_auroc", "val_f1"]
        },
    }
