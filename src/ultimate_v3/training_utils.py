"""
training_utils.py - Shared training components for Ultimate V3.
================================================================
Focal Loss, Mixup/CutMix, Cosine Warmup Scheduler, Extended TTA.
"""
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.transforms import functional as TF


# ============================================================================
# Focal Loss with Label Smoothing
# ============================================================================
class FocalLoss(nn.Module):
    """Focal Loss that down-weights easy examples and focuses on hard ones."""

    def __init__(self, alpha=None, gamma=1.0, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs, targets, weight=self.alpha,
            label_smoothing=self.label_smoothing, reduction='none'
        )
        pt = torch.exp(-ce_loss)
        return (((1 - pt) ** self.gamma) * ce_loss).mean()


# ============================================================================
# Mixup + CutMix Data Augmentation
# ============================================================================
def mixup_data(x, y, alpha=0.3):
    """Mixup: interpolates between pairs of samples."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def cutmix_data(x, y, alpha=1.0):
    """CutMix: cuts and pastes rectangular regions between samples."""
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.shape
    rr = np.sqrt(1.0 - lam)
    rw, rh = int(W * rr), int(H * rr)
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1 = np.clip(cx - rw // 2, 0, W)
    y1 = np.clip(cy - rh // 2, 0, H)
    x2 = np.clip(cx + rw // 2, 0, W)
    y2 = np.clip(cy + rh // 2, 0, H)
    xc = x.clone()
    xc[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    return xc, y, y[idx], lam


def mix_criterion(criterion, pred, ya, yb, lam):
    """Mixed loss for Mixup/CutMix training."""
    return lam * criterion(pred, ya) + (1 - lam) * criterion(pred, yb)


# ============================================================================
# Cosine Warmup Scheduler
# ============================================================================
class CosineWarmupScheduler(optim.lr_scheduler._LRScheduler):
    """Linear warmup followed by cosine decay to min_lr."""

    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-7, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            factor = self.last_epoch / max(1, self.warmup_epochs)
            return [lr * factor for lr in self.base_lrs]
        progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
        factor = 0.5 * (1 + math.cos(math.pi * progress))
        return [self.min_lr + (lr - self.min_lr) * factor for lr in self.base_lrs]


# ============================================================================
# Extended TTA - 16 Variations
# ============================================================================
@torch.no_grad()
def predict_tta_16(model, x):
    """
    Test-Time Augmentation with 16 variations:
    - Original
    - 3 rotations (90, 180, 270)
    - 2 flips (horizontal, vertical)
    - 2 flip+rotation combos
    - 4 slight scale variations (crop from slightly larger)
    - 4 slight brightness/contrast variations
    Total: 16 predictions averaged
    """
    probs = F.softmax(model(x), dim=1)
    count = 1

    # 3 rotations
    for angle in [90, 180, 270]:
        probs = probs + F.softmax(model(TF.rotate(x, angle)), dim=1)
        count += 1

    # 2 flips
    probs = probs + F.softmax(model(TF.hflip(x)), dim=1)
    probs = probs + F.softmax(model(TF.vflip(x)), dim=1)
    count += 2

    # 2 flip+rotation combos
    probs = probs + F.softmax(model(TF.rotate(TF.hflip(x), 90)), dim=1)
    probs = probs + F.softmax(model(TF.rotate(TF.vflip(x), 90)), dim=1)
    count += 2

    # 4 scale variations: slight center crop at different scales
    _, _, H, W = x.shape
    for scale in [0.9, 0.95, 1.05, 1.1]:
        new_h, new_w = int(H * scale), int(W * scale)
        scaled = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
        # Center crop back to original size
        if scale > 1.0:
            start_h = (new_h - H) // 2
            start_w = (new_w - W) // 2
            cropped = scaled[:, :, start_h:start_h + H, start_w:start_w + W]
        else:
            # Pad if smaller
            cropped = F.interpolate(scaled, size=(H, W), mode='bilinear', align_corners=False)
        probs = probs + F.softmax(model(cropped), dim=1)
        count += 1

    # 4 brightness/contrast variations
    for factor in [0.9, 1.1]:
        bright = torch.clamp(x * factor, 0, 1) if x.max() <= 1.0 else x * factor
        probs = probs + F.softmax(model(bright), dim=1)
        count += 1
    for gamma_val in [0.9, 1.1]:
        if x.min() >= 0:
            gamma_adjusted = torch.pow(torch.clamp(x, 1e-6, None), gamma_val)
            probs = probs + F.softmax(model(gamma_adjusted), dim=1)
            count += 1

    return probs / count


@torch.no_grad()
def predict_tta_8(model, x):
    """Standard 8-variation TTA (for compatibility with V1/V2 models)."""
    probs = F.softmax(model(x), dim=1)
    for angle in [90, 180, 270]:
        probs = probs + F.softmax(model(TF.rotate(x, angle)), dim=1)
    probs = probs + F.softmax(model(TF.hflip(x)), dim=1)
    probs = probs + F.softmax(model(TF.vflip(x)), dim=1)
    probs = probs + F.softmax(model(TF.rotate(TF.hflip(x), 90)), dim=1)
    probs = probs + F.softmax(model(TF.rotate(TF.vflip(x), 90)), dim=1)
    return probs / 8.0


# ============================================================================
# Seed Utility
# ============================================================================
def set_seed(seed):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False  # Keep fast
    torch.backends.cudnn.benchmark = True       # Auto-tune convolutions
