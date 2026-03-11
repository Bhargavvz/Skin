"""
Skin Cancer Detection — Evaluation Pipeline
============================================
Comprehensive evaluation with per-class metrics, confusion matrix,
ROC curves, and AUROC computation.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import SkinCancerEnsemble
from src.dataset import create_dataloaders, get_val_transforms, SkinLesionDataset


def compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> Dict[str, float]:
    """
    Compute comprehensive metrics from logits and labels.
    
    Args:
        logits: Model output logits [N, C]
        labels: Ground truth labels [N]
        num_classes: Number of classes
        
    Returns:
        Dictionary of metric name -> value
    """
    probs = F.softmax(logits, dim=-1).numpy()
    preds = logits.argmax(dim=-1).numpy()
    labels_np = labels.numpy()

    metrics = {}

    # Accuracy
    metrics["val_acc"] = accuracy_score(labels_np, preds) * 100

    # F1 Score (macro)
    metrics["val_f1"] = f1_score(labels_np, preds, average="macro", zero_division=0)

    # Precision & Recall (macro)
    metrics["val_precision"] = precision_score(labels_np, preds, average="macro", zero_division=0)
    metrics["val_recall"] = recall_score(labels_np, preds, average="macro", zero_division=0)

    # AUROC (one-vs-rest, macro)
    try:
        # Create one-hot labels for AUROC
        labels_onehot = np.zeros((len(labels_np), num_classes))
        for i, l in enumerate(labels_np):
            labels_onehot[i, l] = 1

        # Handle classes that might not be present
        present_classes = np.unique(labels_np)
        if len(present_classes) >= 2:
            metrics["val_auroc"] = roc_auc_score(
                labels_onehot[:, present_classes],
                probs[:, present_classes],
                average="macro",
                multi_class="ovr",
            )
        else:
            metrics["val_auroc"] = 0.0
    except Exception:
        metrics["val_auroc"] = 0.0

    return metrics


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int,
    use_bf16: bool = True,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Run full evaluation on a dataloader.
    
    Returns:
        metrics: Dictionary of metrics
        all_preds: Predicted class indices
        all_labels: True labels
        all_probs: Class probabilities
    """
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating", dynamic_ncols=True):
            images = images.to(device, non_blocking=True)

            if use_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(images)
            else:
                logits = model(images)

            all_logits.append(logits.float().cpu())
            all_labels.append(labels)

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)

    # Compute metrics
    metrics = compute_metrics(all_logits, all_labels, num_classes)

    # Convert to numpy
    all_probs = F.softmax(all_logits, dim=-1).numpy()
    all_preds = all_logits.argmax(dim=-1).numpy()
    all_labels_np = all_labels.numpy()

    return metrics, all_preds, all_labels_np, all_probs


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str,
    title: str = "Confusion Matrix",
) -> None:
    """Plot and save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)

    # Normalize
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Raw counts
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
    )
    axes[0].set_title(f"{title} — Counts")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    # Normalized
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
    )
    axes[1].set_title(f"{title} — Normalized")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved to: {save_path}")


def plot_roc_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: List[str],
    save_path: str,
) -> None:
    """Plot per-class ROC curves."""
    num_classes = len(class_names)

    # Create one-hot labels
    y_onehot = np.zeros((len(y_true), num_classes))
    for i, l in enumerate(y_true):
        y_onehot[i, l] = 1

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    colors = plt.cm.Set3(np.linspace(0, 1, num_classes))

    for i in range(num_classes):
        if y_onehot[:, i].sum() == 0:
            continue

        fpr, tpr, _ = roc_curve(y_onehot[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr, tpr,
            color=colors[i],
            linewidth=2,
            label=f"{class_names[i]} (AUC = {roc_auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Per Class", fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ROC curves saved to: {save_path}")


def plot_training_curves(log_path: str, save_path: str) -> None:
    """Plot training loss/accuracy curves from CSV log."""
    if not os.path.exists(log_path):
        print(f"  Training log not found: {log_path}")
        return

    df = pd.read_csv(log_path)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Loss curves
    axes[0, 0].plot(df["epoch"], df["train_loss"], "b-", label="Train Loss", linewidth=2)
    axes[0, 0].plot(df["epoch"], df["val_loss"], "r-", label="Val Loss", linewidth=2)
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Loss Curves")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Accuracy curves
    axes[0, 1].plot(df["epoch"], df["train_acc"], "b-", label="Train Acc", linewidth=2)
    axes[0, 1].plot(df["epoch"], df["val_acc"], "r-", label="Val Acc", linewidth=2)
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].set_title("Accuracy Curves")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # AUROC curve
    axes[1, 0].plot(df["epoch"], df["val_auroc"], "g-", linewidth=2)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("AUROC")
    axes[1, 0].set_title("Validation AUROC")
    axes[1, 0].grid(True, alpha=0.3)

    # Learning rate
    axes[1, 1].plot(df["epoch"], df["lr"], "m-", linewidth=2)
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Learning Rate")
    axes[1, 1].set_title("Learning Rate Schedule")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("Training Progress — Skin Cancer Detection", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved to: {save_path}")


def run_full_evaluation(config: dict, checkpoint_path: str) -> None:
    """
    Run comprehensive evaluation on the test set.
    
    Generates:
        - Classification report (console + text file)
        - Confusion matrix heatmap
        - ROC curves
        - Training curves
        - Summary metrics
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vis_dir = Path(config["project"]["visualization_dir"])
    vis_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  📊 Full Evaluation — Skin Cancer Detection")
    print("=" * 70)

    # Load model
    print("\n[1/5] Loading model...")
    model = SkinCancerEnsemble(
        num_classes=config["model"]["num_classes"],
        config=config,
        pretrained=False,  # Will load from checkpoint
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"  Loaded checkpoint: {checkpoint_path}")
    print(f"  From epoch: {checkpoint.get('epoch', '?')}")

    # Create test dataloader
    print("\n[2/5] Loading test data...")
    dataloaders = create_dataloaders(config)
    test_loader = dataloaders["test"]

    # Evaluate
    print("\n[3/5] Running evaluation...")
    metrics, preds, labels, probs = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        num_classes=config["model"]["num_classes"],
        use_bf16=config["gpu"]["bf16"],
    )

    # Class names
    class_names = config["data"]["classes"]

    # Print classification report
    print("\n[4/5] Generating reports...")
    report = classification_report(
        labels, preds,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print("\n" + "=" * 60)
    print("  Classification Report")
    print("=" * 60)
    print(report)

    # Save report to file
    report_path = vis_dir / "classification_report.txt"
    with open(report_path, "w") as f:
        f.write("Skin Cancer Detection — Classification Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
        f.write(f"\nOverall Accuracy: {metrics['val_acc']:.2f}%\n")
        f.write(f"Macro AUROC:      {metrics['val_auroc']:.4f}\n")
        f.write(f"Macro F1:         {metrics['val_f1']:.4f}\n")
        f.write(f"Macro Precision:  {metrics['val_precision']:.4f}\n")
        f.write(f"Macro Recall:     {metrics['val_recall']:.4f}\n")

    # Generate visualizations
    print("\n[5/5] Creating visualizations...")

    plot_confusion_matrix(
        labels, preds, class_names,
        save_path=str(vis_dir / "confusion_matrix.png"),
    )

    plot_roc_curves(
        labels, probs, class_names,
        save_path=str(vis_dir / "roc_curves.png"),
    )

    plot_training_curves(
        log_path=str(Path(config["project"]["log_dir"]) / "training_log.csv"),
        save_path=str(vis_dir / "training_curves.png"),
    )

    # Summary
    print("\n" + "=" * 70)
    print("  ✅ Evaluation Complete!")
    print("=" * 70)
    print(f"  Accuracy:  {metrics['val_acc']:.2f}%")
    print(f"  AUROC:     {metrics['val_auroc']:.4f}")
    print(f"  F1 Score:  {metrics['val_f1']:.4f}")
    print(f"  Precision: {metrics['val_precision']:.4f}")
    print(f"  Recall:    {metrics['val_recall']:.4f}")
    print(f"\n  Reports saved to: {vis_dir}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Skin Cancer Detection Model")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    run_full_evaluation(config, args.checkpoint)


if __name__ == "__main__":
    main()
