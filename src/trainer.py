"""
Skin Cancer Detection — H100-Optimized Training Pipeline
========================================================
Full training loop with:
    - BF16 mixed precision (torch.amp)
    - torch.compile for graph optimization
    - Cosine annealing LR with linear warmup
    - Gradient accumulation
    - Mixup / CutMix batch augmentation
    - Early stopping on validation AUROC
    - Time budget tracking (auto-stop before 8h limit)
    - TensorBoard logging + CSV logging
    - Best & last checkpoint saving

Designed for NVIDIA H100 (80GB HBM3) with maximum throughput.
"""

import os
import sys
import csv
import time
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

# Local imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import create_model, create_loss_fn, SkinCancerEnsemble
from src.dataset import create_dataloaders, apply_mixup_cutmix
from src.evaluate import evaluate_model, compute_metrics


# ============================================================================
# H100 GPU Setup
# ============================================================================

def setup_h100_optimizations(config: dict) -> None:
    """Configure PyTorch for maximum H100 performance."""
    gpu_cfg = config["gpu"]

    print("\n" + "=" * 70)
    print("  H100 GPU Optimization Setup")
    print("=" * 70)

    # Enable TF32 for faster matmuls
    if gpu_cfg["tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("  ✓ TF32 enabled for matmul and cuDNN")

    # Set float32 matmul precision
    torch.set_float32_matmul_precision(gpu_cfg["matmul_precision"])
    print(f"  ✓ Float32 matmul precision: {gpu_cfg['matmul_precision']}")

    # Enable cuDNN benchmark for consistent input sizes
    if gpu_cfg["cudnn_benchmark"]:
        torch.backends.cudnn.benchmark = True
        print("  ✓ cuDNN benchmark mode enabled")

    # Print GPU info
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"  ✓ GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("  ⚠ CUDA not available — training will be very slow!")

    print("=" * 70 + "\n")


# ============================================================================
# Learning Rate Scheduler with Warmup
# ============================================================================

class CosineWarmupScheduler:
    """
    Cosine annealing learning rate with linear warmup.
    
    LR starts at warmup_start_lr, linearly increases to base_lr over
    warmup_epochs, then follows cosine decay to min_lr.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        base_lr: float,
        min_lr: float = 1e-6,
        warmup_start_lr: float = 1e-7,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        self.current_epoch = 0

    def step(self, epoch: Optional[int] = None) -> float:
        """Update learning rate and return the new LR."""
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1

        lr = self._compute_lr(self.current_epoch)

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        return lr

    def _compute_lr(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            # Linear warmup
            alpha = epoch / max(1, self.warmup_epochs)
            return self.warmup_start_lr + alpha * (self.base_lr - self.warmup_start_lr)
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs
            )
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1 + math.cos(math.pi * progress)
            )

    def get_last_lr(self) -> float:
        return self._compute_lr(self.current_epoch)


# ============================================================================
# Early Stopping
# ============================================================================

class EarlyStopping:
    """Early stopping based on validation metric."""

    def __init__(
        self,
        patience: int = 7,
        mode: str = "max",
        min_delta: float = 0.001,
    ):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_value = None
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "max":
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


# ============================================================================
# Training Engine
# ============================================================================

class Trainer:
    """
    H100-optimized training engine for skin cancer detection.
    """

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Setup directories
        self.output_dir = Path(config["project"]["output_dir"])
        self.checkpoint_dir = Path(config["project"]["checkpoint_dir"])
        self.log_dir = Path(config["project"]["log_dir"])
        self.vis_dir = Path(config["project"]["visualization_dir"])

        for d in [self.output_dir, self.checkpoint_dir, self.log_dir, self.vis_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Setup H100 optimizations
        setup_h100_optimizations(config)

        # Set seed
        self._set_seed(config["project"]["seed"])

        # Create model
        self.model = create_model(config).to(self.device)

        # Compile model for H100
        if config["gpu"]["torch_compile"] and torch.cuda.is_available():
            print("[Trainer] Compiling model with torch.compile...")
            compile_mode = config["gpu"]["compile_mode"]
            self.model = torch.compile(self.model, mode=compile_mode)
            print(f"[Trainer] Model compiled (mode={compile_mode})")

        # Load class weights
        class_weights = self._load_class_weights()

        # Create loss function
        self.loss_fn = create_loss_fn(config, class_weights).to(self.device)

        # Create optimizer
        self.optimizer = self._create_optimizer()

        # Create scheduler
        train_cfg = config["training"]
        sched_cfg = train_cfg["scheduler"]
        self.scheduler = CosineWarmupScheduler(
            optimizer=self.optimizer,
            warmup_epochs=sched_cfg["warmup_epochs"],
            total_epochs=train_cfg["epochs"],
            base_lr=train_cfg["optimizer"]["lr"],
            min_lr=sched_cfg["min_lr"],
            warmup_start_lr=sched_cfg["warmup_start_lr"],
        )

        # Create data loaders
        self.dataloaders = create_dataloaders(config)

        # Early stopping
        es_cfg = train_cfg["early_stopping"]
        self.early_stopping = EarlyStopping(
            patience=es_cfg["patience"],
            mode=es_cfg["mode"],
            min_delta=es_cfg["min_delta"],
        ) if es_cfg["enabled"] else None

        # BF16 setup
        self.use_bf16 = config["gpu"]["bf16"] and torch.cuda.is_available()
        self.scaler = None  # BF16 doesn't need GradScaler

        # Gradient accumulation
        self.grad_accum_steps = train_cfg["gradient_accumulation_steps"]

        # Logging
        self.writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))
        self.csv_log_path = self.log_dir / "training_log.csv"
        self._init_csv_log()

        # Time budget
        self.max_training_time = train_cfg.get("max_training_time_seconds", 21600)
        self.training_start_time = None

        # Best metric tracking  
        self.best_metric = 0.0
        self.best_epoch = 0

        print(f"\n[Trainer] Ready!")
        print(f"  Device:           {self.device}")
        print(f"  BF16:             {self.use_bf16}")
        print(f"  Batch size:       {train_cfg['batch_size']}")
        print(f"  Grad accum:       {self.grad_accum_steps}")
        print(f"  Effective batch:  {train_cfg['batch_size'] * self.grad_accum_steps}")
        print(f"  Time budget:      {self.max_training_time / 3600:.1f} hours")

    def _set_seed(self, seed: int) -> None:
        """Set random seed for reproducibility."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def _load_class_weights(self) -> Optional[list]:
        """Load class weights from the preprocessing step."""
        weights_path = Path(self.config["data"]["csv_dir"]) / "class_weights.csv"
        if weights_path.exists():
            df = pd.read_csv(weights_path)
            return df["weight"].tolist()
        print("[WARN] Class weights not found. Using uniform weights.")
        return None

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create AdamW optimizer with weight decay."""
        opt_cfg = self.config["training"]["optimizer"]

        # Separate parameters: no weight decay for bias and normalization layers
        decay_params = []
        no_decay_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "norm" in name or "bn" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        param_groups = [
            {"params": decay_params, "weight_decay": opt_cfg["weight_decay"]},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(
            param_groups,
            lr=opt_cfg["lr"],
            betas=tuple(opt_cfg["betas"]),
            eps=opt_cfg["eps"],
        )

        print(f"[Optimizer] AdamW (lr={opt_cfg['lr']}, wd={opt_cfg['weight_decay']})")
        print(f"  Decay params:    {len(decay_params)}")
        print(f"  No-decay params: {len(no_decay_params)}")

        return optimizer

    def _init_csv_log(self) -> None:
        """Initialize CSV log file."""
        with open(self.csv_log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                "val_auroc", "val_f1", "lr", "epoch_time", "total_time",
            ])

    def _check_time_budget(self) -> bool:
        """Check if we've exceeded the training time budget."""
        if self.training_start_time is None:
            return False
        elapsed = time.time() - self.training_start_time
        remaining = self.max_training_time - elapsed
        if remaining < 300:  # Less than 5 minutes remaining
            print(f"\n[TIME] Budget exhausted! Elapsed: {elapsed/3600:.2f}h")
            return True
        return False

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        train_loader = self.dataloaders["train"]

        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0

        self.optimizer.zero_grad()

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{self.config['training']['epochs']} [Train]",
            leave=False,
            dynamic_ncols=True,
        )

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Apply Mixup / CutMix
            images, soft_labels, _ = apply_mixup_cutmix(images, labels, self.config)

            # Forward pass with BF16
            if self.use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(images)
                    loss = self.loss_fn(logits, soft_labels)
            else:
                logits = self.model(images)
                loss = self.loss_fn(logits, soft_labels)

            # Scale loss for gradient accumulation
            loss = loss / self.grad_accum_steps

            # Backward pass
            loss.backward()

            # Optimizer step (every grad_accum_steps)
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()

            # Track metrics
            total_loss += loss.item() * self.grad_accum_steps
            preds = logits.argmax(dim=-1)
            true_labels = soft_labels.argmax(dim=-1) if soft_labels.dim() > 1 else labels
            correct += (preds == true_labels).sum().item()
            total += labels.size(0)
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                "loss": f"{total_loss / num_batches:.4f}",
                "acc": f"{correct / total * 100:.2f}%",
            })

        return {
            "train_loss": total_loss / max(num_batches, 1),
            "train_acc": correct / max(total, 1) * 100,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation and compute metrics."""
        self.model.eval()
        val_loader = self.dataloaders["val"]
        num_classes = self.config["model"]["num_classes"]

        all_logits = []
        all_labels = []
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(val_loader, desc="Validating", leave=False, dynamic_ncols=True)

        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if self.use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(images)
                    # Create one-hot for loss computation
                    labels_onehot = torch.zeros(labels.size(0), num_classes, device=self.device)
                    labels_onehot.scatter_(1, labels.unsqueeze(1), 1.0)
                    loss = self.loss_fn(logits, labels_onehot)
            else:
                logits = self.model(images)
                labels_onehot = torch.zeros(labels.size(0), num_classes, device=self.device)
                labels_onehot.scatter_(1, labels.unsqueeze(1), 1.0)
                loss = self.loss_fn(logits, labels_onehot)

            total_loss += loss.item()
            num_batches += 1

            all_logits.append(logits.float().cpu())
            all_labels.append(labels.cpu())

        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)

        # Compute metrics
        metrics = compute_metrics(all_logits, all_labels, num_classes)
        metrics["val_loss"] = total_loss / max(num_batches, 1)

        return metrics

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False) -> None:
        """Save model checkpoint."""
        # Handle compiled model
        model_to_save = self.model
        if hasattr(self.model, "_orig_mod"):
            model_to_save = self.model._orig_mod

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model_to_save.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }

        # Save last checkpoint
        last_path = self.checkpoint_dir / "last.pt"
        torch.save(checkpoint, last_path)

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            print(f"  💾 Saved best model (AUROC: {metrics.get('val_auroc', 0):.4f})")

        # Save periodic checkpoint
        save_every = self.config["training"].get("save_every_n_epochs", 5)
        if (epoch + 1) % save_every == 0:
            periodic_path = self.checkpoint_dir / f"epoch_{epoch+1}.pt"
            torch.save(checkpoint, periodic_path)

    def train(self) -> Dict[str, float]:
        """
        Full training loop.
        
        Returns:
            Dictionary with final metrics from the best epoch.
        """
        train_cfg = self.config["training"]
        epochs = train_cfg["epochs"]

        self.training_start_time = time.time()

        print("\n" + "=" * 70)
        print("  🚀 Starting Training — Skin Cancer Detection")
        print("=" * 70)
        print(f"  Epochs:    {epochs}")
        print(f"  Batch:     {train_cfg['batch_size']} × {self.grad_accum_steps} = "
              f"{train_cfg['batch_size'] * self.grad_accum_steps}")
        print(f"  BF16:      {self.use_bf16}")
        print(f"  Time limit: {self.max_training_time / 3600:.1f}h")
        print("=" * 70 + "\n")

        best_metrics = {}

        for epoch in range(epochs):
            epoch_start = time.time()

            # Check time budget
            if self._check_time_budget():
                print("[TIME] Stopping training — time budget exhausted.")
                break

            # Update learning rate
            current_lr = self.scheduler.step(epoch)

            # Train
            train_metrics = self.train_one_epoch(epoch)

            # Validate
            val_metrics = self.validate()

            # Compute epoch time
            epoch_time = time.time() - epoch_start
            total_time = time.time() - self.training_start_time

            # Check if best
            monitor_metric = val_metrics.get("val_auroc", 0)
            is_best = monitor_metric > self.best_metric
            if is_best:
                self.best_metric = monitor_metric
                self.best_epoch = epoch
                best_metrics = {**train_metrics, **val_metrics}

            # Save checkpoint
            self.save_checkpoint(
                epoch, {**train_metrics, **val_metrics}, is_best=is_best
            )

            # Log to TensorBoard
            self.writer.add_scalar("Train/Loss", train_metrics["train_loss"], epoch)
            self.writer.add_scalar("Train/Accuracy", train_metrics["train_acc"], epoch)
            self.writer.add_scalar("Val/Loss", val_metrics["val_loss"], epoch)
            self.writer.add_scalar("Val/Accuracy", val_metrics.get("val_acc", 0), epoch)
            self.writer.add_scalar("Val/AUROC", val_metrics.get("val_auroc", 0), epoch)
            self.writer.add_scalar("Val/F1", val_metrics.get("val_f1", 0), epoch)
            self.writer.add_scalar("LR", current_lr, epoch)

            # Log to CSV
            with open(self.csv_log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch + 1,
                    f"{train_metrics['train_loss']:.6f}",
                    f"{train_metrics['train_acc']:.2f}",
                    f"{val_metrics['val_loss']:.6f}",
                    f"{val_metrics.get('val_acc', 0):.2f}",
                    f"{val_metrics.get('val_auroc', 0):.4f}",
                    f"{val_metrics.get('val_f1', 0):.4f}",
                    f"{current_lr:.8f}",
                    f"{epoch_time:.1f}",
                    f"{total_time:.1f}",
                ])

            # Print epoch summary
            best_marker = " ⭐ BEST" if is_best else ""
            print(
                f"Epoch {epoch+1:>3d}/{epochs} │ "
                f"Train Loss: {train_metrics['train_loss']:.4f} │ "
                f"Train Acc: {train_metrics['train_acc']:.2f}% │ "
                f"Val Loss: {val_metrics['val_loss']:.4f} │ "
                f"Val Acc: {val_metrics.get('val_acc', 0):.2f}% │ "
                f"Val AUROC: {val_metrics.get('val_auroc', 0):.4f} │ "
                f"LR: {current_lr:.2e} │ "
                f"Time: {epoch_time:.0f}s{best_marker}"
            )

            # Early stopping
            if self.early_stopping is not None:
                if self.early_stopping(monitor_metric):
                    print(f"\n[Early Stopping] No improvement for "
                          f"{self.early_stopping.patience} epochs. Stopping.")
                    break

        # Training complete
        total_time = time.time() - self.training_start_time
        self.writer.close()

        print("\n" + "=" * 70)
        print("  ✅ Training Complete!")
        print("=" * 70)
        print(f"  Total time:    {total_time / 3600:.2f} hours")
        print(f"  Best epoch:    {self.best_epoch + 1}")
        print(f"  Best AUROC:    {self.best_metric:.4f}")
        if best_metrics:
            print(f"  Best Accuracy: {best_metrics.get('val_acc', 0):.2f}%")
            print(f"  Best F1:       {best_metrics.get('val_f1', 0):.4f}")
        print(f"  Checkpoint:    {self.checkpoint_dir / 'best.pt'}")
        print("=" * 70 + "\n")

        return best_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Skin Cancer Detection Model")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Create trainer and start training
    trainer = Trainer(config)

    # Resume from checkpoint if specified
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        if hasattr(trainer.model, "_orig_mod"):
            trainer.model._orig_mod.load_state_dict(checkpoint["model_state_dict"])
        else:
            trainer.model.load_state_dict(checkpoint["model_state_dict"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"[Resumed] From checkpoint: {args.resume}")

    # Train
    best_metrics = trainer.train()

    return best_metrics


if __name__ == "__main__":
    main()
