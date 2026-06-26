"""
models.py - Model builders for Ultimate V3.
============================================
Architectures chosen for maximum diversity in the ensemble.
"""
import torch.nn as nn
from torchvision import models


def build_convnext_base(num_classes, dropout=0.3):
    """ConvNeXt-Base: 87.6M params. Proven winner in V1/V2."""
    m = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
    in_features = m.classifier[2].in_features
    m.classifier[2] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes)
    )
    return m


def build_efficientnet_v2_l(num_classes, dropout=0.4):
    """EfficientNet-V2-L: 118M params. Never tried before — largest V2 variant."""
    m = models.efficientnet_v2_l(weights=models.EfficientNet_V2_L_Weights.IMAGENET1K_V1)
    in_features = m.classifier[1].in_features
    m.classifier[1] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes)
    )
    return m


def build_convnext_large(num_classes, dropout=0.4):
    """ConvNeXt-Large: 196M params. For mega-ensemble diversity."""
    m = models.convnext_large(weights=models.ConvNeXt_Large_Weights.IMAGENET1K_V1)
    in_features = m.classifier[2].in_features
    m.classifier[2] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes)
    )
    return m


def build_efficientnet_v2_m(num_classes, dropout=0.3):
    """EfficientNet-V2-M: 54M params. For loading V1/V2 models."""
    m = models.efficientnet_v2_m(weights=models.EfficientNet_V2_M_Weights.IMAGENET1K_V1)
    in_features = m.classifier[1].in_features
    m.classifier[1] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes)
    )
    return m


# Registry for easy lookup
MODEL_BUILDERS = {
    'convnext_base': build_convnext_base,
    'convnext_large': build_convnext_large,
    'efficientnet_v2_l': build_efficientnet_v2_l,
    'efficientnet_v2_m': build_efficientnet_v2_m,
}


def get_model(name, num_classes=12):
    """Get model by name."""
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_BUILDERS.keys())}")
    return MODEL_BUILDERS[name](num_classes)


def count_params(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
