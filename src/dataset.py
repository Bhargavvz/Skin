"""
Skin Cancer Detection — PyTorch Dataset with Advanced Augmentations
===================================================================
Custom Dataset class with Albumentations-based augmentation pipeline
optimized for dermoscopic image classification.

Includes Mixup and CutMix implementations at the batch level.
"""

import os
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


class SkinLesionDataset(Dataset):
    """
    PyTorch Dataset for skin lesion images.
    
    Loads images from CSV split files and applies augmentations
    using the Albumentations library.
    """

    def __init__(
        self,
        csv_path: str,
        transform: Optional[A.Compose] = None,
        is_training: bool = False,
    ):
        """
        Args:
            csv_path: Path to the split CSV file (train.csv, val.csv, test.csv)
            transform: Albumentations transform pipeline
            is_training: Whether this is the training set (for logging)
        """
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.is_training = is_training

        # Validate that images exist
        valid_mask = self.df["image"].apply(lambda x: os.path.exists(x))
        if not valid_mask.all():
            missing = (~valid_mask).sum()
            print(f"[WARN] {missing} images not found, filtering them out.")
            self.df = self.df[valid_mask].reset_index(drop=True)

        self.images = self.df["image"].values
        self.labels = self.df["label_idx"].values
        self.num_classes = len(self.df["label_idx"].unique())

        split_name = "Train" if is_training else "Val/Test"
        print(f"[{split_name} Dataset] Loaded {len(self)} images, {self.num_classes} classes")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.images[idx]
        label = int(self.labels[idx])

        # Load image with OpenCV (BGR -> RGB)
        image = cv2.imread(img_path)
        if image is None:
            raise RuntimeError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply augmentations
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]
        else:
            # Default: convert to tensor
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0

        return image, label


def get_train_transforms(config: dict) -> A.Compose:
    """
    Build training augmentation pipeline from config.
    
    Uses aggressive augmentations suitable for dermoscopic images:
    - Geometric: random crop, flips, rotation, scaling
    - Color: HSV shifts, brightness/contrast, CLAHE
    - Regularization: coarse dropout, Gaussian noise
    """
    aug_cfg = config["augmentation"]["train"]
    img_size = config["data"]["image_size"]
    norm_cfg = config["augmentation"]["normalize"]

    return A.Compose([
        # Geometric transforms
        A.RandomResizedCrop(
            height=img_size,
            width=img_size,
            scale=tuple(aug_cfg["random_resized_crop"]["scale"]),
            ratio=tuple(aug_cfg["random_resized_crop"]["ratio"]),
            interpolation=cv2.INTER_CUBIC,
        ),
        A.HorizontalFlip(p=aug_cfg["horizontal_flip_p"]),
        A.VerticalFlip(p=aug_cfg["vertical_flip_p"]),
        A.ShiftScaleRotate(
            shift_limit=aug_cfg["shift_scale_rotate"]["shift_limit"],
            scale_limit=aug_cfg["shift_scale_rotate"]["scale_limit"],
            rotate_limit=aug_cfg["shift_scale_rotate"]["rotate_limit"],
            border_mode=cv2.BORDER_REFLECT_101,
            p=aug_cfg["shift_scale_rotate"]["p"],
        ),

        # Color transforms (important for dermoscopy)
        A.OneOf([
            A.HueSaturationValue(
                hue_shift_limit=aug_cfg["hue_saturation_value"]["hue_shift_limit"],
                sat_shift_limit=aug_cfg["hue_saturation_value"]["sat_shift_limit"],
                val_shift_limit=aug_cfg["hue_saturation_value"]["val_shift_limit"],
                p=1.0,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=aug_cfg["random_brightness_contrast"]["brightness_limit"],
                contrast_limit=aug_cfg["random_brightness_contrast"]["contrast_limit"],
                p=1.0,
            ),
        ], p=0.5),

        # CLAHE for enhancing contrast of dermoscopic structures
        A.CLAHE(
            clip_limit=aug_cfg["clahe"]["clip_limit"],
            p=aug_cfg["clahe"]["p"],
        ),

        # Regularization
        A.CoarseDropout(
            max_holes=aug_cfg["coarse_dropout"]["max_holes"],
            max_height=aug_cfg["coarse_dropout"]["max_height"],
            max_width=aug_cfg["coarse_dropout"]["max_width"],
            fill_value=aug_cfg["coarse_dropout"]["fill_value"],
            p=aug_cfg["coarse_dropout"]["p"],
        ),
        A.GaussNoise(
            var_limit=tuple(aug_cfg["gaussian_noise"]["var_limit"]),
            p=aug_cfg["gaussian_noise"]["p"],
        ),

        # Normalize and convert to tensor
        A.Normalize(
            mean=norm_cfg["mean"],
            std=norm_cfg["std"],
        ),
        ToTensorV2(),
    ])


def get_val_transforms(config: dict) -> A.Compose:
    """
    Build validation/test augmentation pipeline.
    Only resize, center crop, and normalize — no random augmentations.
    """
    img_size = config["data"]["image_size"]
    norm_cfg = config["augmentation"]["normalize"]

    return A.Compose([
        A.Resize(
            height=int(img_size * 1.143),  # Resize to slightly larger
            width=int(img_size * 1.143),
            interpolation=cv2.INTER_CUBIC,
        ),
        A.CenterCrop(
            height=img_size,
            width=img_size,
        ),
        A.Normalize(
            mean=norm_cfg["mean"],
            std=norm_cfg["std"],
        ),
        ToTensorV2(),
    ])


# ============================================================================
# Mixup & CutMix — applied at batch level during training
# ============================================================================

def mixup_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.2,
    num_classes: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Apply Mixup augmentation to a batch.
    
    Args:
        x: Input images [B, C, H, W]
        y: Labels [B] (integer class indices)
        alpha: Mixup interpolation strength
        num_classes: Number of classes for one-hot encoding
        
    Returns:
        Mixed images, mixed soft labels, lambda value
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]

    # Create soft labels
    y_onehot = torch.zeros(batch_size, num_classes, device=x.device)
    y_onehot.scatter_(1, y.unsqueeze(1), 1.0)

    y_onehot_perm = torch.zeros(batch_size, num_classes, device=x.device)
    y_onehot_perm.scatter_(1, y[index].unsqueeze(1), 1.0)

    mixed_y = lam * y_onehot + (1 - lam) * y_onehot_perm

    return mixed_x, mixed_y, lam


def cutmix_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
    num_classes: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Apply CutMix augmentation to a batch.
    
    Args:
        x: Input images [B, C, H, W]
        y: Labels [B] (integer class indices)
        alpha: CutMix Beta distribution parameter
        num_classes: Number of classes for one-hot encoding

    Returns:
        CutMixed images, mixed soft labels, lambda value
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    _, _, H, W = x.shape

    # Generate random bounding box
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)

    cy = np.random.randint(H)
    cx = np.random.randint(W)

    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)

    # Apply cutmix
    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]

    # Adjust lambda based on actual area
    lam = 1 - ((y2 - y1) * (x2 - x1)) / (H * W)

    # Create soft labels
    y_onehot = torch.zeros(batch_size, num_classes, device=x.device)
    y_onehot.scatter_(1, y.unsqueeze(1), 1.0)

    y_onehot_perm = torch.zeros(batch_size, num_classes, device=x.device)
    y_onehot_perm.scatter_(1, y[index].unsqueeze(1), 1.0)

    mixed_y = lam * y_onehot + (1 - lam) * y_onehot_perm

    return mixed_x, mixed_y, lam


def apply_mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    config: dict,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """
    Randomly apply Mixup or CutMix based on config probabilities.
    
    Returns:
        Augmented images, soft labels, whether augmentation was applied
    """
    train_cfg = config["training"]
    num_classes = config["model"]["num_classes"]

    if np.random.rand() > train_cfg["augment_prob"]:
        # No augmentation — return one-hot labels
        y_onehot = torch.zeros(x.size(0), num_classes, device=x.device)
        y_onehot.scatter_(1, y.unsqueeze(1), 1.0)
        return x, y_onehot, False

    if np.random.rand() < train_cfg["mixup_prob"]:
        mixed_x, mixed_y, _ = mixup_data(x, y, train_cfg["mixup_alpha"], num_classes)
    else:
        mixed_x, mixed_y, _ = cutmix_data(x, y, train_cfg["cutmix_alpha"], num_classes)

    return mixed_x, mixed_y, True


def create_dataloaders(config: dict) -> Dict[str, DataLoader]:
    """
    Create training, validation, and test DataLoaders.
    
    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    data_cfg = config["data"]
    train_cfg = config["training"]
    csv_dir = Path(data_cfg["csv_dir"])

    # Build transforms
    train_transforms = get_train_transforms(config)
    val_transforms = get_val_transforms(config)

    # Create datasets
    train_dataset = SkinLesionDataset(
        csv_path=str(csv_dir / "train.csv"),
        transform=train_transforms,
        is_training=True,
    )
    val_dataset = SkinLesionDataset(
        csv_path=str(csv_dir / "val.csv"),
        transform=val_transforms,
        is_training=False,
    )
    test_dataset = SkinLesionDataset(
        csv_path=str(csv_dir / "test.csv"),
        transform=val_transforms,
        is_training=False,
    )

    # Create DataLoaders (optimized for H100)
    common_kwargs = {
        "num_workers": data_cfg["num_workers"],
        "pin_memory": data_cfg["pin_memory"],
        "persistent_workers": data_cfg["persistent_workers"],
        "prefetch_factor": data_cfg["prefetch_factor"],
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        drop_last=True,
        **common_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["evaluation"]["batch_size"],
        shuffle=False,
        drop_last=False,
        **common_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["evaluation"]["batch_size"],
        shuffle=False,
        drop_last=False,
        **common_kwargs,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
