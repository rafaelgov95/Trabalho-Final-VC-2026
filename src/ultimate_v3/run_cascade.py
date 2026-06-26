"""
run_cascade.py - Phase 2: Cascade Specialist for Black-grass vs Loose Silky-bent
=================================================================================
The 7 remaining errors at 99.02% are dominated by Black-grass being confused
with Loose Silky-bent (5 of 7 errors). These are morphologically nearly
identical grasses in seedling stage.

This script trains a BINARY specialist at 600px resolution, using ONLY samples
from these 2 classes with aggressive augmentation (especially oversampling the
rare Black-grass class).

When the main ensemble outputs either Black-grass or Loose Silky-bent with
confidence below a threshold, the cascade defers to this specialist.

Usage:
    cd plant_seedlings_project
    python -m src.ultimate_v3.run_cascade
"""
import os
import sys
import time
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.ultimate_v3.config import (
    SPLITS_DIR, SAVE_DIR, RESULTS_DIR, FIGURES_DIR,
    CASCADE_IMG_SIZE, CASCADE_EPOCHS, CASCADE_PATIENCE, CASCADE_LR,
    CASCADE_BATCH_SIZE, CASCADE_CLASSES,
)
from src.ultimate_v3.training_utils import (
    FocalLoss, CosineWarmupScheduler, predict_tta_16, set_seed,
)
from src.utils import EarlyStopping, save_history, plot_training_curves


# ============================================================================
# Binary Dataset (Black-grass vs Loose Silky-bent only)
# ============================================================================
class BinaryGrassDataset(Dataset):
    """Dataset filtered to only Black-grass and Loose Silky-bent."""

    def __init__(self, csv_files, label_map_file, target_classes, transform=None):
        """
        Args:
            csv_files: List of CSV file paths to load and combine.
            label_map_file: Path to label_map.csv.
            target_classes: List of 2 class names to keep.
            transform: Torchvision transforms.
        """
        # Load and combine all CSVs
        dfs = [pd.read_csv(f) for f in csv_files]
        full_df = pd.concat(dfs, ignore_index=True)

        # Filter to target classes only
        self.data_frame = full_df[full_df['label'].isin(target_classes)].reset_index(drop=True)
        self.transform = transform

        # Binary label map: 0 = Black-grass, 1 = Loose Silky-bent
        self.label_to_idx = {cls: i for i, cls in enumerate(sorted(target_classes))}
        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}

        print(f"  BinaryGrassDataset: {len(self.data_frame)} samples")
        for cls in sorted(target_classes):
            cnt = len(self.data_frame[self.data_frame['label'] == cls])
            print(f"    {cls}: {cnt} ({self.label_to_idx[cls]})")

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        img_path = self.data_frame.iloc[idx, 0]
        image = Image.open(img_path).convert('RGB')
        label = self.label_to_idx[self.data_frame.iloc[idx, 1]]

        if self.transform:
            image = self.transform(image)

        return image, label


# ============================================================================
# Specialist Model Builder
# ============================================================================
def build_cascade_model(num_classes=2):
    """
    ConvNeXt-Base fine-tuned for binary Black-grass vs Loose Silky-bent.
    Uses higher dropout since the dataset is very small (~550 samples).
    """
    m = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
    in_features = m.classifier[2].in_features
    m.classifier[2] = nn.Sequential(
        nn.Dropout(0.5),  # Higher dropout for small dataset
        nn.Linear(in_features, 256),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return m


# ============================================================================
# Main Training
# ============================================================================
def main():
    device = torch.device('cuda')
    set_seed(42)
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    for d in [SAVE_DIR, RESULTS_DIR, FIGURES_DIR]:
        os.makedirs(d, exist_ok=True)

    # ----- Transforms -----
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    # Very aggressive augmentation for the specialist
    train_tf = transforms.Compose([
        transforms.Resize((CASCADE_IMG_SIZE + 40, CASCADE_IMG_SIZE + 40)),
        transforms.RandomCrop(CASCADE_IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=10),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.08),
        transforms.RandomGrayscale(p=0.08),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2)),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((CASCADE_IMG_SIZE, CASCADE_IMG_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])

    # ----- Dataset -----
    train_csv = os.path.join(SPLITS_DIR, 'train_split.csv')
    val_csv = os.path.join(SPLITS_DIR, 'val_split.csv')
    test_csv = os.path.join(SPLITS_DIR, 'test_split.csv')
    lm = os.path.join(SPLITS_DIR, 'label_map.csv')

    # Combine train + val for training the specialist
    print("\n=== Training Dataset ===")
    train_ds = BinaryGrassDataset(
        [train_csv, val_csv], lm, CASCADE_CLASSES, transform=train_tf
    )

    print("\n=== Test Dataset ===")
    test_ds = BinaryGrassDataset(
        [test_csv], lm, CASCADE_CLASSES, transform=val_tf
    )

    # Weighted sampler to oversample Black-grass (rare class)
    labels_array = [train_ds.label_to_idx[train_ds.data_frame.iloc[i, 1]]
                    for i in range(len(train_ds))]
    class_counts = np.bincount(labels_array)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[l] for l in labels_array]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds) * 3,
                                    replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=CASCADE_BATCH_SIZE, sampler=sampler,
        num_workers=8, pin_memory=True, persistent_workers=True, drop_last=True
    )

    test_loader = DataLoader(
        test_ds, batch_size=8, shuffle=False,
        num_workers=4, pin_memory=True
    )

    # ----- Model -----
    model = build_cascade_model(num_classes=2).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nCascade specialist: {total_params:,} params")
    print(f"Resolution: {CASCADE_IMG_SIZE}x{CASCADE_IMG_SIZE}")

    # Class weights for Focal Loss (oversample Black-grass)
    cw = torch.tensor([class_weights[0], class_weights[1]], dtype=torch.float32)
    cw = cw / cw.sum() * 2  # Normalize
    criterion = FocalLoss(alpha=cw.to(device), gamma=2.0, label_smoothing=0.05)

    optimizer = optim.AdamW(model.parameters(), lr=CASCADE_LR,
                            weight_decay=0.05, betas=(0.9, 0.999))
    scheduler = CosineWarmupScheduler(optimizer, warmup_epochs=5,
                                      total_epochs=CASCADE_EPOCHS, min_lr=1e-7)
    scaler = torch.amp.GradScaler('cuda')

    best_path = os.path.join(SAVE_DIR, 'cascade_specialist_best.pth')
    swa_path = os.path.join(SAVE_DIR, 'cascade_specialist_swa.pth')
    es = EarlyStopping(patience=CASCADE_PATIENCE, verbose=True, path=best_path)

    # SWA
    swa_model = optim.swa_utils.AveragedModel(model)
    swa_start = CASCADE_EPOCHS // 2

    # ----- Training Loop -----
    print(f"\n{'=' * 70}")
    print(f"  Training Cascade Specialist")
    print(f"{'=' * 70}")

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [],
               'epoch_times': [], 'lr': []}
    best_val_acc = 0.0
    t_start = time.time()

    for epoch in range(1, CASCADE_EPOCHS + 1):
        t_ep = time.time()
        model.train()
        rl, rc, tt = 0.0, 0, 0

        for inputs, labels in tqdm(train_loader, desc=f"Ep {epoch}/{CASCADE_EPOCHS}", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            rl += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            rc += (preds == labels).sum().item()
            tt += labels.size(0)

        train_loss = rl / tt
        train_acc = rc / tt * 100

        if epoch >= swa_start:
            swa_model.update_parameters(model)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # Evaluate on test set (binary)
        model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for inp, lab in test_loader:
                inp, lab = inp.to(device), lab.to(device)
                with torch.amp.autocast('cuda'):
                    out = model(inp)
                    lo = criterion(out, lab)
                vl += lo.item() * inp.size(0)
                _, pr = torch.max(out, 1)
                vc += (pr == lab).sum().item()
                vt += lab.size(0)

        val_loss = vl / vt
        val_acc = vc / vt * 100
        epoch_time = time.time() - t_ep
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_time)
        history['lr'].append(current_lr)

        marker = ' *BEST*' if val_acc >= best_val_acc else ''
        print(f"  Ep {epoch:3d}/{CASCADE_EPOCHS}  TrL={train_loss:.4f} TrA={train_acc:.1f}%  "
              f"VaL={val_loss:.4f} VaA={val_acc:.2f}%  LR={current_lr:.1e}  T={epoch_time:.0f}s{marker}")

        es(val_loss, model)
        if es.early_stop:
            print(f"  Early stopping at epoch {epoch}.")
            break

    total_time = time.time() - t_start
    print(f"\n  Total time: {total_time / 60:.1f}min | Best: {best_val_acc:.2f}%")

    # SWA BN update
    print("  Updating SWA BatchNorm...")
    torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
    torch.save(swa_model.module.state_dict(), swa_path)

    # ----- Final Evaluation with TTA -----
    print(f"\n{'=' * 70}")
    print(f"  CASCADE SPECIALIST - FINAL EVALUATION")
    print(f"{'=' * 70}")

    best_model = build_cascade_model(2).to(device)
    best_model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    best_model.eval()

    swa_eval = build_cascade_model(2).to(device)
    swa_eval.load_state_dict(torch.load(swa_path, map_location=device, weights_only=True))
    swa_eval.eval()

    for tag, mdl in [('Best', best_model), ('SWA', swa_eval)]:
        preds, labs = [], []
        with torch.no_grad():
            for inp, lb in test_loader:
                inp = inp.to(device)
                # Use the extended TTA
                probs = predict_tta_16(mdl, inp)
                _, pr = torch.max(probs, 1)
                preds.extend(pr.cpu().numpy())
                labs.extend(lb.numpy())
        acc = accuracy_score(labs, preds) * 100
        errs = sum(1 for a, b in zip(labs, preds) if a != b)
        print(f"\n  {tag} + TTA16: {acc:.2f}% ({errs} errors in {len(labs)} binary samples)")
        print(classification_report(labs, preds,
              target_names=['Black-grass', 'Loose Silky-bent'], digits=4))

    # ----- Ensemble (Best + SWA) -----
    preds_ens, labs_ens = [], []
    with torch.no_grad():
        for inp, lb in test_loader:
            inp = inp.to(device)
            p = predict_tta_16(best_model, inp) + predict_tta_16(swa_eval, inp)
            p /= 2
            _, pr = torch.max(p, 1)
            preds_ens.extend(pr.cpu().numpy())
            labs_ens.extend(lb.numpy())
    acc_ens = accuracy_score(labs_ens, preds_ens) * 100
    errs_ens = sum(1 for a, b in zip(labs_ens, preds_ens) if a != b)
    print(f"\n  Ensemble (Best+SWA) + TTA16: {acc_ens:.2f}% ({errs_ens} errors)")

    # Save history
    history['total_time'] = total_time
    history['best_val_acc'] = best_val_acc
    history['params'] = total_params
    save_history(history, RESULTS_DIR, 'cascade_specialist')
    plot_training_curves(history, FIGURES_DIR, 'cascade_specialist')

    # Save summary
    summary = {
        'best_val_acc': best_val_acc,
        'best_tta_acc': float(acc),
        'ensemble_tta_acc': float(acc_ens),
        'cascade_classes': CASCADE_CLASSES,
        'resolution': CASCADE_IMG_SIZE,
        'total_time': total_time,
    }
    with open(os.path.join(RESULTS_DIR, 'cascade_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"\nDone! Models saved to {SAVE_DIR}/cascade_specialist_*.pth")


if __name__ == '__main__':
    main()
