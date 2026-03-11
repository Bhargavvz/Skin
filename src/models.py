"""
Skin Cancer Detection — Ensemble Model Architecture
====================================================
State-of-the-art ensemble combining 3 powerful backbones with
adaptive attention-based feature fusion.

Backbones:
    1. ConvNeXt-Large   (197M params, strong spatial feature extraction)
    2. EfficientNetV2-L (118M params, efficient multi-scale features)
    3. Swin-V2-Base     (87M params, global self-attention features)

Architecture inspired by SkinEHDLF and MedFusionNet (SOTA 2024/2025).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Dict, List, Optional, Tuple


class AttentionFusion(nn.Module):
    """
    Adaptive attention-based feature fusion module.
    
    Learns to weight the importance of features from each backbone
    using a shared attention mechanism. This allows the model to
    dynamically focus on the most relevant features for each input.
    """

    def __init__(self, feature_dims: List[int], hidden_dim: int = 512):
        """
        Args:
            feature_dims: List of feature dimensions from each backbone
            hidden_dim: Hidden dimension for the attention network
        """
        super().__init__()
        self.num_backbones = len(feature_dims)
        self.hidden_dim = hidden_dim

        # Project each backbone's features to a common dimension
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            for dim in feature_dims
        ])

        # Attention network: computes importance weights for each backbone
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * self.num_backbones, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, self.num_backbones),
        )

        # Final fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: List of feature tensors from each backbone [B, feat_dim_i]
            
        Returns:
            Fused features [B, hidden_dim]
        """
        # Project all features to common dimension
        projected = [proj(feat) for proj, feat in zip(self.projections, features)]

        # Compute attention weights
        concat = torch.cat(projected, dim=-1)  # [B, hidden_dim * num_backbones]
        attention_logits = self.attention(concat)  # [B, num_backbones]
        attention_weights = F.softmax(attention_logits, dim=-1)  # [B, num_backbones]

        # Weighted sum of projected features
        stacked = torch.stack(projected, dim=1)  # [B, num_backbones, hidden_dim]
        weights = attention_weights.unsqueeze(-1)  # [B, num_backbones, 1]
        fused = (stacked * weights).sum(dim=1)  # [B, hidden_dim]

        # Final fusion
        fused = self.fusion(fused)

        return fused


class SkinCancerEnsemble(nn.Module):
    """
    State-of-the-art ensemble model for skin cancer detection.
    
    Combines ConvNeXt-Large, EfficientNetV2-L, and Swin-V2-Base
    with adaptive attention-based feature fusion.
    """

    def __init__(
        self,
        num_classes: int = 8,
        config: Optional[dict] = None,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Default backbone configs
        if config is not None:
            backbone_cfgs = config["model"]["backbones"]
            fusion_cfg = config["model"]["fusion"]
        else:
            backbone_cfgs = [
                {"name": "convnext_large", "pretrained_tag": "fb_in22k_ft_in1k_384", "feature_dim": 1536},
                {"name": "tf_efficientnetv2_l", "pretrained_tag": "in21k_ft_in1k", "feature_dim": 1280},
                {"name": "swinv2_base_window12to24_192to384", "pretrained_tag": "ms_in22k_ft_in1k", "feature_dim": 1024},
            ]
            fusion_cfg = {"hidden_dim": 512, "dropout": 0.3}

        # ================================================================
        # Create backbone models using timm
        # ================================================================
        self.backbone_names = []
        self.backbones = nn.ModuleList()
        feature_dims = []

        for bcfg in backbone_cfgs:
            name = bcfg["name"]
            self.backbone_names.append(name)

            # Create model with timm — classifier removed (num_classes=0)
            model = timm.create_model(
                name,
                pretrained=pretrained,
                num_classes=0,  # Remove classifier, get features only
                drop_rate=0.0,
                drop_path_rate=0.1,
            )

            # Get the actual feature dimension
            with torch.no_grad():
                dummy = torch.randn(1, 3, 384, 384)
                feat_dim = model(dummy).shape[-1]

            feature_dims.append(feat_dim)
            self.backbones.append(model)

            print(f"  [Backbone] {name}: feature_dim={feat_dim}, "
                  f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

        # ================================================================
        # Attention-based feature fusion
        # ================================================================
        hidden_dim = fusion_cfg["hidden_dim"]
        self.fusion = AttentionFusion(feature_dims, hidden_dim)

        # ================================================================
        # Classification head
        # ================================================================
        self.classifier = nn.Sequential(
            nn.Dropout(fusion_cfg["dropout"]),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(fusion_cfg["dropout"] * 0.5),
            nn.Linear(hidden_dim, num_classes),
        )

        # Store feature dims for Grad-CAM access
        self.feature_dims = feature_dims

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"\n  [Ensemble] Total params: {total_params / 1e6:.1f}M")
        print(f"  [Ensemble] Trainable params: {trainable_params / 1e6:.1f}M")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through all backbones, fuse features, and classify.
        
        Args:
            x: Input images [B, 3, H, W]
            
        Returns:
            Class logits [B, num_classes]
        """
        # Extract features from each backbone
        features = []
        for backbone in self.backbones:
            feat = backbone(x)  # [B, feat_dim_i]
            features.append(feat)

        # Fuse features with attention
        fused = self.fusion(features)  # [B, hidden_dim]

        # Classify
        logits = self.classifier(fused)  # [B, num_classes]

        return logits

    def get_backbone_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract features from each backbone without fusing.
        Useful for Grad-CAM and feature analysis.
        """
        features = []
        for backbone in self.backbones:
            feat = backbone(x)
            features.append(feat)
        return features

    def freeze_backbones(self, freeze: bool = True) -> None:
        """Freeze/unfreeze all backbone parameters (for fine-tuning stages)."""
        for backbone in self.backbones:
            for param in backbone.parameters():
                param.requires_grad = not freeze
        
        status = "frozen" if freeze else "unfrozen"
        print(f"[Model] All backbones {status}")

    def unfreeze_top_layers(self, num_layers: int = 2) -> None:
        """
        Unfreeze only the top N layers of each backbone.
        Useful for gradual unfreezing (discriminative fine-tuning).
        """
        for backbone_name, backbone in zip(self.backbone_names, self.backbones):
            params = list(backbone.parameters())
            total = len(params)
            
            # Freeze all first
            for param in params:
                param.requires_grad = False
            
            # Unfreeze last N% of parameters
            unfreeze_from = max(0, total - int(total * num_layers / 10))
            for param in params[unfreeze_from:]:
                param.requires_grad = True
            
            unfrozen = sum(1 for p in backbone.parameters() if p.requires_grad)
            print(f"  [{backbone_name}] Unfroze {unfrozen}/{total} parameter groups")


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance in skin lesion classification.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Focuses learning on hard, misclassified examples by down-weighting
    easy examples (common classes like NV).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            inputs: Predicted logits [B, C]
            targets: Soft labels [B, C] (from mixup/cutmix) or hard labels [B]
        """
        # Handle both soft labels (from mixup) and hard labels
        if targets.dim() == 1:
            # Hard labels — convert to one-hot
            num_classes = inputs.size(-1)
            targets_onehot = torch.zeros_like(inputs)
            targets_onehot.scatter_(1, targets.unsqueeze(1), 1.0)
        else:
            targets_onehot = targets

        # Apply label smoothing
        if self.label_smoothing > 0:
            num_classes = inputs.size(-1)
            targets_onehot = (
                targets_onehot * (1 - self.label_smoothing)
                + self.label_smoothing / num_classes
            )

        # Compute focal loss
        log_probs = F.log_softmax(inputs, dim=-1)
        probs = torch.exp(log_probs)

        # Focal weight: (1 - p_t)^gamma for each class
        focal_weight = (1 - probs) ** self.gamma

        # Class weights
        if self.weight is not None:
            weight = self.weight.to(inputs.device)
            focal_weight = focal_weight * weight.unsqueeze(0)

        # Loss: -alpha * (1-p)^gamma * log(p) * target
        loss = -focal_weight * log_probs * targets_onehot
        loss = loss.sum(dim=-1)  # Sum over classes

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def create_model(config: dict) -> SkinCancerEnsemble:
    """Factory function to create the ensemble model from config."""
    print("\n" + "=" * 70)
    print("  Creating Skin Cancer Detection Ensemble Model")
    print("=" * 70)

    model = SkinCancerEnsemble(
        num_classes=config["model"]["num_classes"],
        config=config,
        pretrained=config["model"]["pretrained"],
    )

    print("=" * 70 + "\n")
    return model


def create_loss_fn(config: dict, class_weights: Optional[List[float]] = None) -> nn.Module:
    """Create loss function from config with optional class weights."""
    loss_cfg = config["training"]["loss"]
    label_smoothing = config["training"]["label_smoothing"]

    weight_tensor = None
    if loss_cfg["use_class_weights"] and class_weights is not None:
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
        print(f"[Loss] Using class weights: {[f'{w:.3f}' for w in class_weights]}")

    if loss_cfg["type"] == "focal":
        loss_fn = FocalLoss(
            gamma=loss_cfg["gamma"],
            weight=weight_tensor,
            label_smoothing=label_smoothing,
        )
        print(f"[Loss] Focal Loss (gamma={loss_cfg['gamma']}, smoothing={label_smoothing})")
    else:
        loss_fn = nn.CrossEntropyLoss(
            weight=weight_tensor,
            label_smoothing=label_smoothing,
        )
        print(f"[Loss] CrossEntropy Loss (smoothing={label_smoothing})")

    return loss_fn
