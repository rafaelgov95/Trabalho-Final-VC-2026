"""
run_ultimate_training.py
========================
Treinamento avançado para superar o teto de 98.04% no Plant Seedlings dataset.

Estratégia:
  1. Swin Transformer V2-S (384px) - captura relações globais de textura
  2. ConvNeXt-Base - versão mais expressiva que a Small
  3. Mixup + CutMix regularization
  4. Focal Loss para classes difíceis (Black-grass, Loose Silky-bent)
  5. Stochastic Weight Averaging (SWA) para melhor generalização
  6. Cosine Annealing com warmup linear
  7. Ensemble final com TTA de 8 variações

Salva tudo em ultimate_models/ e ultimate_results/ para não misturar com os antigos.
"""
import os
import sys
import time
import json
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm
from PIL import Image

# Ensure project root is in path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.dataset import PlantSeedlingDataset
from src.utils import EarlyStopping, save_history, plot_training_curves

# ============================================================================
# Reproducibility
# ============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True


# ============================================================================
# Focal Loss - penaliza amostras "fáceis", foca nas difíceis
# ============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # class weights tensor
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        # Apply label smoothing via cross entropy
        ce_loss = F.cross_entropy(
            inputs, targets,
            weight=self.alpha,
            label_smoothing=self.label_smoothing,
            reduction='none'
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


# ============================================================================
# Mixup + CutMix
# ============================================================================
def mixup_data(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    _, _, H, W = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    x_clone = x.clone()
    x_clone[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]

    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    y_a, y_b = y, y[index]
    return x_clone, y_a, y_b, lam


def mixup_criterion(criterion_fn, pred, y_a, y_b, lam):
    return lam * criterion_fn(pred, y_a) + (1 - lam) * criterion_fn(pred, y_b)


# ============================================================================
# Cosine schedule with linear warmup
# ============================================================================
class CosineWarmupScheduler(optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-7, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            factor = self.last_epoch / max(1, self.warmup_epochs)
            return [base_lr * factor for base_lr in self.base_lrs]
        else:
            # Cosine decay
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            factor = 0.5 * (1 + math.cos(math.pi * progress))
            return [self.min_lr + (base_lr - self.min_lr) * factor for base_lr in self.base_lrs]


# ============================================================================
# Build advanced models
# ============================================================================
def build_swin_v2_s(num_classes):
    """Swin Transformer V2 Small - attention-based, excelente para texturas finas."""
    weights = models.Swin_V2_S_Weights.IMAGENET1K_V1
    model = models.swin_v2_s(weights=weights)
    num_ftrs = model.head.in_features
    model.head = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_ftrs, num_classes)
    )
    return model


def build_convnext_base(num_classes):
    """ConvNeXt Base - versão mais expressiva com mais parâmetros."""
    weights = models.ConvNeXt_Base_Weights.IMAGENET1K_V1
    model = models.convnext_base(weights=weights)
    num_ftrs = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_ftrs, num_classes)
    )
    return model


def build_efficientnet_v2_m(num_classes):
    """EfficientNet V2 Medium - passo acima da V2-S."""
    weights = models.EfficientNet_V2_M_Weights.IMAGENET1K_V1
    model = models.efficientnet_v2_m(weights=weights)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_ftrs, num_classes)
    )
    return model


MODEL_CONFIGS = {
    'swin_v2_s': {
        'builder': build_swin_v2_s,
        'lr': 1e-4,           # Swin needs lower LR to avoid collapse
        'mix_start_epoch': 15, # No Mixup/CutMix until epoch 15
    },
    'convnext_base': {
        'builder': build_convnext_base,
        'lr': 2e-4,
        'mix_start_epoch': 5,
    },
    'efficientnet_v2_m': {
        'builder': build_efficientnet_v2_m,
        'lr': 2e-4,
        'mix_start_epoch': 5,
    },
}


# ============================================================================
# Advanced Data Augmentation
# ============================================================================
def get_advanced_transforms(img_size=384):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(degrees=180),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize,
    ])

    return train_transform, val_transform


# ============================================================================
# TTA (Test-Time Augmentation) - 8 variações
# ============================================================================
@torch.no_grad()
def predict_with_tta(model, inputs):
    from torchvision.transforms import functional as TF
    probs = F.softmax(model(inputs), dim=1)

    for angle in [90, 180, 270]:
        rotated = TF.rotate(inputs, angle)
        probs = probs + F.softmax(model(rotated), dim=1)

    probs = probs + F.softmax(model(TF.hflip(inputs)), dim=1)
    probs = probs + F.softmax(model(TF.vflip(inputs)), dim=1)

    hf90 = TF.rotate(TF.hflip(inputs), 90)
    probs = probs + F.softmax(model(hf90), dim=1)

    vf90 = TF.rotate(TF.vflip(inputs), 90)
    probs = probs + F.softmax(model(vf90), dim=1)

    return probs / 8.0


# ============================================================================
# Training loop for a single model
# ============================================================================
def train_one_model(model_name, model, train_loader, val_loader, criterion,
                    device, config, model_config, save_dir, results_dir, figures_dir):
    print(f"\n{'='*70}")
    print(f"  Training: {model_name}")
    print(f"{'='*70}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,} total | {trainable_params:,} trainable")

    # Optimizer - use per-model LR
    model_lr = model_config.get('lr', config['lr'])
    print(f"  Learning Rate: {model_lr}")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=model_lr,
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999)
    )

    # Scheduler with warmup
    scheduler = CosineWarmupScheduler(
        optimizer,
        warmup_epochs=config['warmup_epochs'],
        total_epochs=config['epochs'],
        min_lr=1e-7
    )

    # SWA (Stochastic Weight Averaging)
    swa_model = optim.swa_utils.AveragedModel(model)
    swa_start = config['swa_start']
    swa_scheduler = optim.swa_utils.SWALR(optimizer, swa_lr=config['swa_lr'])

    # Early Stopping
    os.makedirs(save_dir, exist_ok=True)
    best_path = os.path.join(save_dir, f'{model_name}_best.pth')
    swa_path = os.path.join(save_dir, f'{model_name}_swa.pth')
    early_stopping = EarlyStopping(patience=config['patience'], verbose=True, path=best_path)

    # Gradient scaler for mixed precision
    scaler = torch.amp.GradScaler('cuda')

    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'epoch_times': [], 'lr': []
    }

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, config['epochs'] + 1):
        epoch_start = time.time()

        # ---- Train ----
        model.train()
        running_loss = 0.0
        corrects = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config['epochs']} [Train]", leave=False)
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)

            # Only apply Mixup/CutMix after mix_start_epoch (prevents early collapse)
            mix_start = model_config.get('mix_start_epoch', 5)
            use_mix = (epoch >= mix_start) and (random.random() < 0.3)
            if use_mix:
                if random.random() < 0.5:
                    inputs, y_a, y_b, lam = mixup_data(inputs, labels, alpha=0.3)
                else:
                    inputs, y_a, y_b, lam = cutmix_data(inputs, labels, alpha=1.0)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                if use_mix:
                    loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
                else:
                    loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            if not use_mix:
                corrects += (preds == labels).sum().item()
                total += labels.size(0)
            else:
                corrects += (lam * (preds == y_a).sum().item() +
                             (1 - lam) * (preds == y_b).sum().item())
                total += labels.size(0)

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss = running_loss / total
        train_acc = (corrects / total) * 100

        # SWA update
        if epoch >= swa_start:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']

        # ---- Validate ----
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                with torch.amp.autocast('cuda'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_corrects += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss / val_total
        val_acc = (val_corrects / val_total) * 100

        epoch_time = time.time() - epoch_start

        # Track best accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_time)
        history['lr'].append(current_lr)

        print(f"  Ep {epoch:3d}/{config['epochs']}  "
              f"TrLoss={train_loss:.4f}  TrAcc={train_acc:.2f}%  "
              f"VaLoss={val_loss:.4f}  VaAcc={val_acc:.2f}%  "
              f"LR={current_lr:.2e}  Time={epoch_time:.0f}s  "
              f"{'*BEST*' if val_acc >= best_val_acc else ''}")

        # Early stopping on val_loss
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print(f"  Early stopping at epoch {epoch}.")
            break

    total_time = time.time() - start_time
    print(f"  Training time: {total_time // 60:.0f}m {total_time % 60:.0f}s")
    print(f"  Best val acc: {best_val_acc:.2f}%")

    # Update SWA batch normalization
    print("  Updating SWA batch norms...")
    torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
    torch.save(swa_model.module.state_dict(), swa_path)

    # Save history
    history['total_train_time'] = total_time
    history['total_params'] = total_params
    history['trainable_params'] = trainable_params
    history['best_val_acc'] = best_val_acc
    if torch.cuda.is_available():
        history['max_gpu_memory_MB'] = torch.cuda.max_memory_allocated(device) / (1024**2)

    save_history(history, results_dir, model_name)
    plot_training_curves(history, figures_dir, model_name)

    return model, swa_model, history


# ============================================================================
# Evaluate a single model on test set (with and without TTA)
# ============================================================================
@torch.no_grad()
def evaluate_model(model, test_loader, device, use_tta=False, label=''):
    model.eval()
    all_preds = []
    all_labels = []

    for inputs, labels_batch in tqdm(test_loader, desc=f"Eval {label}", leave=False):
        inputs = inputs.to(device)
        if use_tta:
            probs = predict_with_tta(model, inputs)
        else:
            with torch.amp.autocast('cuda'):
                probs = F.softmax(model(inputs), dim=1)
        _, preds = torch.max(probs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels_batch.numpy())

    from sklearn.metrics import accuracy_score, classification_report
    acc = accuracy_score(all_labels, all_preds)
    print(f"\n  {label}: Accuracy = {acc*100:.2f}%")
    return acc, all_preds, all_labels


# ============================================================================
# Ensemble Evaluation
# ============================================================================
@torch.no_grad()
def evaluate_ensemble(model_list, test_loader, device, use_tta=True, label='Ensemble'):
    for m in model_list:
        m.eval()

    all_preds = []
    all_labels = []
    num_classes = 12

    for inputs, labels_batch in tqdm(test_loader, desc=f"Eval {label}", leave=False):
        inputs = inputs.to(device)
        batch_probs = torch.zeros((inputs.size(0), num_classes), device=device)

        for model in model_list:
            if use_tta:
                probs = predict_with_tta(model, inputs)
            else:
                with torch.amp.autocast('cuda'):
                    probs = F.softmax(model(inputs), dim=1)
            batch_probs += probs

        batch_probs /= len(model_list)
        _, preds = torch.max(batch_probs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels_batch.numpy())

    from sklearn.metrics import accuracy_score, classification_report
    acc = accuracy_score(all_labels, all_preds)
    print(f"\n  {label}: Accuracy = {acc*100:.2f}%")
    print(classification_report(all_labels, all_preds, digits=4))
    return acc


# ============================================================================
# Main
# ============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    os.chdir(project_root)
    splits_dir = 'data/splits'
    save_dir = 'ultimate_models'
    results_dir = 'ultimate_results'
    figures_dir = 'ultimate_figures'

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # Config
    config = {
        'img_size': 384,
        'batch_size': 24,
        'lr': 2e-4,
        'weight_decay': 0.05,
        'epochs': 80,
        'patience': 25,
        'warmup_epochs': 10,
        'swa_start': 45,
        'swa_lr': 1e-5,
    }

    print(f"\nConfig: {json.dumps(config, indent=2)}")

    # Dataloaders
    train_transform, val_transform = get_advanced_transforms(config['img_size'])
    label_map_file = os.path.join(splits_dir, 'label_map.csv')

    train_dataset = PlantSeedlingDataset(
        csv_file=os.path.join(splits_dir, 'train_split.csv'),
        label_map_file=label_map_file,
        transform=train_transform,
        use_segmentation=False
    )
    val_dataset = PlantSeedlingDataset(
        csv_file=os.path.join(splits_dir, 'val_split.csv'),
        label_map_file=label_map_file,
        transform=val_transform,
        use_segmentation=False
    )
    test_dataset = PlantSeedlingDataset(
        csv_file=os.path.join(splits_dir, 'test_split.csv'),
        label_map_file=label_map_file,
        transform=val_transform,
        use_segmentation=False
    )

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                              shuffle=True, num_workers=4, pin_memory=True,
                              persistent_workers=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'],
                            shuffle=False, num_workers=4, pin_memory=True,
                            persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=16,
                             shuffle=False, num_workers=4, pin_memory=True,
                             persistent_workers=True)

    label_map = train_dataset.label_to_idx
    num_classes = len(label_map)
    print(f"Classes: {num_classes}")
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    # Compute class weights for Focal Loss
    import pandas as pd
    from sklearn.utils.class_weight import compute_class_weight
    train_df = pd.read_csv(os.path.join(splits_dir, 'train_split.csv'))
    labels_arr = [label_map[l] for l in train_df['label'].values]
    unique_idx = np.unique(labels_arr)
    weights = compute_class_weight('balanced', classes=unique_idx, y=labels_arr)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    criterion = FocalLoss(alpha=class_weights, gamma=1.0, label_smoothing=0.1)

    # ======== Train all models ========
    all_best_models = []
    all_swa_models = []
    summary = {}

    for model_name, model_config in MODEL_CONFIGS.items():
        builder = model_config['builder']
        print(f"\n\n{'#'*70}")
        print(f"#  MODEL: {model_name}")
        print(f"{'#'*70}")

        model = builder(num_classes).to(device)

        model, swa_model, hist = train_one_model(
            model_name=model_name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            config=config,
            model_config=model_config,
            save_dir=save_dir,
            results_dir=results_dir,
            figures_dir=figures_dir,
        )

        # Load the best checkpoint (not last)
        best_path = os.path.join(save_dir, f'{model_name}_best.pth')
        best_model = builder(num_classes).to(device)
        best_model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        best_model.eval()
        all_best_models.append(best_model)

        swa_model.eval()
        all_swa_models.append(swa_model.module)

        # Evaluate individual best model
        acc_no_tta, _, _ = evaluate_model(best_model, test_loader, device,
                                          use_tta=False, label=f'{model_name} (best, no TTA)')
        acc_tta, _, _ = evaluate_model(best_model, test_loader, device,
                                       use_tta=True, label=f'{model_name} (best, TTA)')

        # Evaluate SWA model
        swa_acc, _, _ = evaluate_model(swa_model.module, test_loader, device,
                                       use_tta=True, label=f'{model_name} (SWA, TTA)')

        summary[model_name] = {
            'best_val_acc': hist['best_val_acc'],
            'test_acc_no_tta': acc_no_tta * 100,
            'test_acc_tta': acc_tta * 100,
            'test_acc_swa_tta': swa_acc * 100,
        }

        # Free GPU memory
        del model
        torch.cuda.empty_cache()

    # ======== Ensemble Evaluation ========
    print(f"\n\n{'='*70}")
    print("  ENSEMBLE EVALUATION")
    print(f"{'='*70}")

    # Ensemble of best models
    acc_ens_best = evaluate_ensemble(
        all_best_models, test_loader, device,
        use_tta=True, label='Ensemble Best + TTA'
    )
    summary['ensemble_best_tta'] = acc_ens_best * 100

    # Ensemble of SWA models
    acc_ens_swa = evaluate_ensemble(
        all_swa_models, test_loader, device,
        use_tta=True, label='Ensemble SWA + TTA'
    )
    summary['ensemble_swa_tta'] = acc_ens_swa * 100

    # Ensemble of ALL (best + SWA)
    all_models = all_best_models + all_swa_models
    acc_ens_all = evaluate_ensemble(
        all_models, test_loader, device,
        use_tta=True, label='Ensemble ALL (Best+SWA) + TTA'
    )
    summary['ensemble_all_tta'] = acc_ens_all * 100

    # ======== Print summary ========
    print(f"\n\n{'='*70}")
    print("  FINAL SUMMARY")
    print(f"{'='*70}")
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {vv:.2f}%")
        else:
            print(f"  {k}: {v:.2f}%")

    # Save summary
    with open(os.path.join(results_dir, 'ultimate_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"\nAll results saved to {results_dir}/")
    print("Done!")


if __name__ == '__main__':
    main()
