"""
run_kfold.py - Phase 1: K-Fold Cross-Validation Training
==========================================================
KEY INSIGHT: Previous experiments used a fixed 70/15/15 split, training on only
3324 samples. By combining train+val (4037 samples) and using 5-fold CV, each
model trains on ~3230 samples but across all folds we use ALL 4037 samples.
This produces 5 diverse models per architecture — much more diversity for the
ensemble than multiple seeds on the same split.

The test set (713 samples) remains completely untouched.

Usage:
    cd plant_seedlings_project
    python -m src.ultimate_v3.run_kfold
"""
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.ultimate_v3.config import (
    SPLITS_DIR, SAVE_DIR, RESULTS_DIR, FIGURES_DIR,
    NUM_FOLDS, IMG_SIZE, BATCH_SIZE, NUM_WORKERS,
    EPOCHS, PATIENCE, WARMUP_EPOCHS, SWA_START, SWA_LR,
    WEIGHT_DECAY, GRAD_CLIP, LR_MAP,
    MIX_START_EPOCH, MIX_PROB, MIXUP_ALPHA, CUTMIX_ALPHA,
    FOCAL_GAMMA, LABEL_SMOOTHING, KFOLD_ARCHITECTURES,
)
from src.ultimate_v3.models import get_model, count_params
from src.ultimate_v3.training_utils import (
    FocalLoss, mixup_data, cutmix_data, mix_criterion,
    CosineWarmupScheduler, predict_tta_16, set_seed,
)
from src.dataset import PlantSeedlingDataset
from src.utils import EarlyStopping, save_history, plot_training_curves


# ============================================================================
# Data Setup
# ============================================================================
def get_combined_dataset(transform):
    """Combine train + val into one dataset for K-fold."""
    lm = os.path.join(SPLITS_DIR, 'label_map.csv')

    # Load both CSVs and concatenate
    train_csv = os.path.join(SPLITS_DIR, 'train_split.csv')
    val_csv = os.path.join(SPLITS_DIR, 'val_split.csv')
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    combined_df = pd.concat([train_df, val_df], ignore_index=True)

    # Save combined CSV temporarily
    combined_path = os.path.join(RESULTS_DIR, '_combined_trainval.csv')
    combined_df.to_csv(combined_path, index=False)

    dataset = PlantSeedlingDataset(combined_path, lm, transform=transform)
    labels = combined_df['label'].values
    label_indices = [dataset.label_to_idx[l] for l in labels]

    return dataset, combined_df, np.array(label_indices)


def get_test_dataset(transform):
    """Get the untouched test set."""
    lm = os.path.join(SPLITS_DIR, 'label_map.csv')
    test_csv = os.path.join(SPLITS_DIR, 'test_split.csv')
    return PlantSeedlingDataset(test_csv, lm, transform=transform)


def get_transforms():
    """Get train and val/test transforms."""
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.RandomAffine(0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])

    return train_tf, val_tf


# ============================================================================
# Training Engine
# ============================================================================
def train_one_fold(name, model, train_loader, val_loader, criterion, device, fold_idx):
    """Train a single model on one fold."""
    lr = LR_MAP.get(name.split('_fold')[0], 2e-4)
    print(f"\n{'=' * 70}")
    print(f"  Training: {name} (fold {fold_idx}) | LR: {lr}")
    print(f"{'=' * 70}")

    total_params, trainable_params = count_params(model)
    print(f"  Params: {total_params:,} total | {trainable_params:,} trainable")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    scheduler = CosineWarmupScheduler(optimizer, WARMUP_EPOCHS, EPOCHS, min_lr=1e-7)
    swa_model = optim.swa_utils.AveragedModel(model)
    swa_sched = optim.swa_utils.SWALR(optimizer, swa_lr=SWA_LR)

    best_path = os.path.join(SAVE_DIR, f'{name}_best.pth')
    swa_path = os.path.join(SAVE_DIR, f'{name}_swa.pth')
    es = EarlyStopping(patience=PATIENCE, verbose=True, path=best_path)
    scaler = torch.amp.GradScaler('cuda')

    history = {
        'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [],
        'epoch_times': [], 'lr': []
    }
    best_val_acc = 0.0
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        t_epoch = time.time()
        model.train()
        running_loss, running_correct, total = 0.0, 0, 0

        for inputs, labels in tqdm(train_loader, desc=f"Ep {epoch}/{EPOCHS}", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)

            # Mixup/CutMix with delayed activation
            use_mix = (epoch >= MIX_START_EPOCH) and (torch.rand(1).item() < MIX_PROB)
            if use_mix:
                if torch.rand(1).item() < 0.5:
                    inputs, ya, yb, lam = mixup_data(inputs, labels, MIXUP_ALPHA)
                else:
                    inputs, ya, yb, lam = cutmix_data(inputs, labels, CUTMIX_ALPHA)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                if use_mix:
                    loss = mix_criterion(criterion, outputs, ya, yb, lam)
                else:
                    loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            if not use_mix:
                running_correct += (predicted == labels).sum().item()
            else:
                running_correct += lam * (predicted == ya).sum().item() + \
                                   (1 - lam) * (predicted == yb).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = running_correct / total * 100

        # SWA or regular scheduler
        if epoch >= SWA_START:
            swa_model.update_parameters(model)
            swa_sched.step()
        else:
            scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inp, lab in val_loader:
                inp, lab = inp.to(device), lab.to(device)
                with torch.amp.autocast('cuda'):
                    out = model(inp)
                    lo = criterion(out, lab)
                val_loss += lo.item() * inp.size(0)
                _, pred = torch.max(out, 1)
                val_correct += (pred == lab).sum().item()
                val_total += lab.size(0)

        val_loss = val_loss / val_total
        val_acc = val_correct / val_total * 100
        epoch_time = time.time() - t_epoch
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_time)
        history['lr'].append(current_lr)

        best_marker = ' *BEST*' if val_acc >= best_val_acc else ''
        print(f"  Ep {epoch:3d}/{EPOCHS}  TrL={train_loss:.4f} TrA={train_acc:.1f}%  "
              f"VaL={val_loss:.4f} VaA={val_acc:.2f}%  LR={current_lr:.1e}  "
              f"T={epoch_time:.0f}s{best_marker}")

        es(val_loss, model)
        if es.early_stop:
            print(f"  Early stopping at epoch {epoch}.")
            break

    total_time = time.time() - t_start
    print(f"  Total time: {total_time / 60:.1f}min | Best val: {best_val_acc:.2f}%")

    # SWA batch norm update
    print("  Updating SWA BatchNorm statistics...")
    torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
    torch.save(swa_model.module.state_dict(), swa_path)

    # Save history
    history['total_time'] = total_time
    history['best_val_acc'] = best_val_acc
    history['params'] = total_params
    if torch.cuda.is_available():
        history['gpu_mem_MB'] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
    save_history(history, RESULTS_DIR, name)
    plot_training_curves(history, FIGURES_DIR, name)

    return model, swa_model, history


# ============================================================================
# Quick Test Evaluation
# ============================================================================
@torch.no_grad()
def evaluate_model_tta(model, test_loader, device):
    """Quick evaluation with 16-var TTA."""
    model.eval()
    all_preds, all_labels = [], []
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        probs = predict_tta_16(model, inputs)
        _, preds = torch.max(probs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
    return accuracy_score(all_labels, all_preds) * 100


# ============================================================================
# Main
# ============================================================================
def main():
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))

    for d in [SAVE_DIR, RESULTS_DIR, FIGURES_DIR]:
        os.makedirs(d, exist_ok=True)

    # Transforms
    train_tf, val_tf = get_transforms()

    # Combined dataset (train + val)
    combined_ds_train, combined_df, label_indices = get_combined_dataset(train_tf)
    combined_ds_val, _, _ = get_combined_dataset(val_tf)  # Val transform for fold validation

    # Test set (untouched)
    test_ds = get_test_dataset(val_tf)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    num_classes = len(combined_ds_train.label_to_idx)
    print(f"\nClasses: {num_classes}")
    print(f"Combined train+val: {len(combined_ds_train)} samples")
    print(f"Test: {len(test_ds)} samples")
    print(f"Resolution: {IMG_SIZE}x{IMG_SIZE}")
    print(f"K-Fold: {NUM_FOLDS} folds")
    print(f"Architectures: {KFOLD_ARCHITECTURES}")

    # Class weights (computed on full combined dataset)
    unique_classes = np.unique(label_indices)
    class_weights = compute_class_weight('balanced', classes=unique_classes, y=label_indices)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = FocalLoss(alpha=class_weights_tensor, gamma=FOCAL_GAMMA,
                          label_smoothing=LABEL_SMOOTHING)

    # K-Fold splits
    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(label_indices)), label_indices))

    summary = {}

    for arch_name in KFOLD_ARCHITECTURES:
        print(f"\n\n{'#' * 70}")
        print(f"#  ARCHITECTURE: {arch_name}")
        print(f"{'#' * 70}")

        for fold_idx, (train_indices, val_indices) in enumerate(folds):
            fold_name = f"{arch_name}_fold{fold_idx}"
            seed = 42 + fold_idx * 13
            set_seed(seed)

            print(f"\n  Fold {fold_idx}: train={len(train_indices)}, val={len(val_indices)}, seed={seed}")

            # Create fold-specific data loaders
            train_subset = Subset(combined_ds_train, train_indices)
            val_subset = Subset(combined_ds_val, val_indices)

            train_loader = DataLoader(
                train_subset, batch_size=BATCH_SIZE, shuffle=True,
                num_workers=NUM_WORKERS, pin_memory=True,
                persistent_workers=True, drop_last=True
            )
            val_loader = DataLoader(
                val_subset, batch_size=BATCH_SIZE, shuffle=False,
                num_workers=NUM_WORKERS, pin_memory=True,
                persistent_workers=True
            )

            # Build model
            model = get_model(arch_name, num_classes).to(device)

            # Train
            model, swa_model, hist = train_one_fold(
                fold_name, model, train_loader, val_loader, criterion, device, fold_idx
            )

            # Load best checkpoint and evaluate on test
            best_model = get_model(arch_name, num_classes).to(device)
            best_model.load_state_dict(
                torch.load(os.path.join(SAVE_DIR, f'{fold_name}_best.pth'),
                            map_location=device, weights_only=True)
            )

            test_acc = evaluate_model_tta(best_model, test_loader, device)
            print(f"  {fold_name} Test+TTA16: {test_acc:.2f}%")

            summary[fold_name] = {
                'best_val_acc': hist['best_val_acc'],
                'test_acc_tta16': test_acc,
                'epochs_trained': len(hist['train_loss']),
                'seed': seed,
            }

            # Cleanup
            del model, swa_model, best_model
            torch.cuda.empty_cache()

    # ========================================================================
    # Quick ensemble of all K-fold models
    # ========================================================================
    print(f"\n\n{'=' * 70}")
    print(f"  K-FOLD ENSEMBLE EVALUATION")
    print(f"{'=' * 70}")

    all_models = []
    for arch_name in KFOLD_ARCHITECTURES:
        for fold_idx in range(NUM_FOLDS):
            fold_name = f"{arch_name}_fold{fold_idx}"
            for suffix in ['best', 'swa']:
                path = os.path.join(SAVE_DIR, f'{fold_name}_{suffix}.pth')
                if os.path.exists(path):
                    m = get_model(arch_name, num_classes).to(device)
                    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                    m.eval()
                    all_models.append((f'{fold_name}_{suffix}', m))

    print(f"  Loaded {len(all_models)} models for ensemble")

    # Ensemble prediction
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Ensemble eval"):
            inputs = inputs.to(device)
            ensemble_probs = torch.zeros(inputs.size(0), num_classes, device=device)
            for _, m in all_models:
                ensemble_probs += predict_tta_16(m, inputs)
            ensemble_probs /= len(all_models)
            _, preds = torch.max(ensemble_probs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    ensemble_acc = accuracy_score(all_labels, all_preds) * 100
    errors = sum(1 for a, b in zip(all_labels, all_preds) if a != b)
    print(f"\n  V3 K-Fold Ensemble ({len(all_models)} models) + TTA16: {ensemble_acc:.2f}% ({errors} errors)")

    from sklearn.metrics import classification_report
    # Inverse label map
    idx_to_label = {v: k for k, v in test_ds.label_to_idx.items()}
    target_names = [idx_to_label[i] for i in range(num_classes)]
    print(classification_report(all_labels, all_preds, target_names=target_names, digits=4))

    summary['v3_ensemble'] = ensemble_acc
    summary['v3_ensemble_errors'] = errors

    # Cleanup
    for _, m in all_models:
        del m
    torch.cuda.empty_cache()

    # Save summary
    summary_path = os.path.join(RESULTS_DIR, 'v3_kfold_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"\nSummary saved to {summary_path}")


if __name__ == '__main__':
    main()
