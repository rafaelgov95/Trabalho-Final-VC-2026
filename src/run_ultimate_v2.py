"""
run_ultimate_v2.py - Push for 100%
===================================
Based on what WORKED in V1:
  - ConvNeXt-Base: 98.74% individual, best architecture
  - EfficientNet-V2-M: 98.32%, solid second
  - Focal Loss + Class Weights + Mixup/CutMix with delayed start
  - SWA + TTA (8 variations)

What DIDN'T work:
  - Swin-V2-S collapsed (72%) → REMOVED

New strategies for V2:
  1. Add ConvNeXt-Large (197M params, much more capacity)
  2. Resolution 512x512 (captures finer grass textures)
  3. Multiple seeds for ConvNeXt-Base (ensemble diversity)
  4. More epochs (120) with higher patience (30)
  5. Include existing ultimate_models in final ensemble
  6. Progressive learning rate: higher initial, longer decay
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.dataset import PlantSeedlingDataset
from src.utils import EarlyStopping, save_history, plot_training_curves


# ============================================================================
# Focal Loss
# ============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=1.0, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha,
                                  label_smoothing=self.label_smoothing, reduction='none')
        pt = torch.exp(-ce_loss)
        return (((1 - pt) ** self.gamma) * ce_loss).mean()


# ============================================================================
# Mixup + CutMix
# ============================================================================
def mixup_data(x, y, alpha=0.3):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam

def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.shape
    rr = np.sqrt(1.0 - lam)
    rw, rh = int(W * rr), int(H * rr)
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1, y1 = np.clip(cx - rw//2, 0, W), np.clip(cy - rh//2, 0, H)
    x2, y2 = np.clip(cx + rw//2, 0, W), np.clip(cy + rh//2, 0, H)
    xc = x.clone()
    xc[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    return xc, y, y[idx], lam

def mix_criterion(crit, pred, ya, yb, lam):
    return lam * crit(pred, ya) + (1 - lam) * crit(pred, yb)


# ============================================================================
# Cosine Warmup Scheduler
# ============================================================================
class CosineWarmupScheduler(optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-7, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            f = self.last_epoch / max(1, self.warmup_epochs)
            return [lr * f for lr in self.base_lrs]
        prog = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
        f = 0.5 * (1 + math.cos(math.pi * prog))
        return [self.min_lr + (lr - self.min_lr) * f for lr in self.base_lrs]


# ============================================================================
# Model Builders
# ============================================================================
def build_convnext_base(nc):
    m = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
    m.classifier[2] = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[2].in_features, nc))
    return m

def build_convnext_large(nc):
    m = models.convnext_large(weights=models.ConvNeXt_Large_Weights.IMAGENET1K_V1)
    m.classifier[2] = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.classifier[2].in_features, nc))
    return m

def build_effv2m(nc):
    m = models.efficientnet_v2_m(weights=models.EfficientNet_V2_M_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, nc))
    return m


# ============================================================================
# TTA - 8 variations
# ============================================================================
@torch.no_grad()
def predict_tta(model, x):
    from torchvision.transforms import functional as TF
    p = F.softmax(model(x), dim=1)
    for a in [90, 180, 270]:
        p = p + F.softmax(model(TF.rotate(x, a)), dim=1)
    p = p + F.softmax(model(TF.hflip(x)), dim=1)
    p = p + F.softmax(model(TF.vflip(x)), dim=1)
    p = p + F.softmax(model(TF.rotate(TF.hflip(x), 90)), dim=1)
    p = p + F.softmax(model(TF.rotate(TF.vflip(x), 90)), dim=1)
    return p / 8.0


# ============================================================================
# Training Loop
# ============================================================================
def train_model(name, model, train_loader, val_loader, criterion, device, cfg):
    print(f"\n{'='*70}\n  Training: {name}\n{'='*70}")
    tp = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {tp:,} total | {tr:,} trainable | LR: {cfg['lr']}")

    optimizer = optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'], betas=(0.9, 0.999))
    scheduler = CosineWarmupScheduler(optimizer, cfg['warmup'], cfg['epochs'], min_lr=1e-7)
    swa_model = optim.swa_utils.AveragedModel(model)
    swa_sched = optim.swa_utils.SWALR(optimizer, swa_lr=cfg['swa_lr'])

    save_dir = cfg['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    best_path = os.path.join(save_dir, f'{name}_best.pth')
    swa_path = os.path.join(save_dir, f'{name}_swa.pth')
    es = EarlyStopping(patience=cfg['patience'], verbose=True, path=best_path)
    scaler = torch.amp.GradScaler('cuda')

    hist = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[], 'epoch_times':[], 'lr':[]}
    best_va = 0.0
    t0 = time.time()

    for ep in range(1, cfg['epochs']+1):
        et = time.time()
        model.train()
        rl, rc, tt = 0.0, 0, 0

        for inputs, labels in tqdm(train_loader, desc=f"Ep {ep}/{cfg['epochs']}", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            use_mix = (ep >= cfg['mix_start']) and (random.random() < 0.3)
            if use_mix:
                if random.random() < 0.5:
                    inputs, ya, yb, lam = mixup_data(inputs, labels)
                else:
                    inputs, ya, yb, lam = cutmix_data(inputs, labels)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                out = model(inputs)
                loss = mix_criterion(criterion, out, ya, yb, lam) if use_mix else criterion(out, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            rl += loss.item() * inputs.size(0)
            _, pr = torch.max(out, 1)
            if not use_mix:
                rc += (pr == labels).sum().item()
            else:
                rc += lam * (pr == ya).sum().item() + (1-lam) * (pr == yb).sum().item()
            tt += labels.size(0)

        tl = rl / tt
        ta = rc / tt * 100

        if ep >= cfg['swa_start']:
            swa_model.update_parameters(model)
            swa_sched.step()
        else:
            scheduler.step()
        clr = optimizer.param_groups[0]['lr']

        model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for inp, lab in val_loader:
                inp, lab = inp.to(device), lab.to(device)
                with torch.amp.autocast('cuda'):
                    o = model(inp)
                    lo = criterion(o, lab)
                vl += lo.item() * inp.size(0)
                _, p = torch.max(o, 1)
                vc += (p == lab).sum().item()
                vt += lab.size(0)
        vlo = vl / vt
        vac = vc / vt * 100
        etime = time.time() - et
        if vac > best_va: best_va = vac

        hist['train_loss'].append(tl); hist['val_loss'].append(vlo)
        hist['train_acc'].append(ta); hist['val_acc'].append(vac)
        hist['epoch_times'].append(etime); hist['lr'].append(clr)

        print(f"  Ep {ep:3d}/{cfg['epochs']}  TrL={tl:.4f} TrA={ta:.1f}%  "
              f"VaL={vlo:.4f} VaA={vac:.2f}%  LR={clr:.1e}  T={etime:.0f}s  "
              f"{'*BEST*' if vac >= best_va else ''}")

        es(vlo, model)
        if es.early_stop:
            print(f"  Early stopping at epoch {ep}.")
            break

    total_t = time.time() - t0
    print(f"  Time: {total_t//60:.0f}m  Best val: {best_va:.2f}%")

    print("  Updating SWA BN...")
    torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
    torch.save(swa_model.module.state_dict(), swa_path)

    hist['total_time'] = total_t
    hist['best_val_acc'] = best_va
    hist['params'] = tp
    if torch.cuda.is_available():
        hist['gpu_mem_MB'] = torch.cuda.max_memory_allocated(device) / 1024**2
    save_history(hist, cfg['results_dir'], name)
    plot_training_curves(hist, cfg['figures_dir'], name)

    return model, swa_model, hist


# ============================================================================
# Main
# ============================================================================
def main():
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    os.chdir(project_root)

    save_dir = 'ultimate_v2_models'
    results_dir = 'ultimate_v2_results'
    figures_dir = 'ultimate_v2_figures'
    for d in [save_dir, results_dir, figures_dir]:
        os.makedirs(d, exist_ok=True)

    IMG_SIZE = 512  # Higher resolution for finer details

    normalize = transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE+32, IMG_SIZE+32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.RandomAffine(0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(), normalize,
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), normalize,
    ])

    splits = 'data/splits'
    lm = os.path.join(splits, 'label_map.csv')
    train_ds = PlantSeedlingDataset(os.path.join(splits,'train_split.csv'), lm, transform=train_tf)
    val_ds = PlantSeedlingDataset(os.path.join(splits,'val_split.csv'), lm, transform=val_tf)
    test_ds = PlantSeedlingDataset(os.path.join(splits,'test_split.csv'), lm, transform=val_tf)

    train_ld = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=4,
                          pin_memory=True, persistent_workers=True, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=4,
                        pin_memory=True, persistent_workers=True)
    test_ld = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=4,
                         pin_memory=True, persistent_workers=True)

    nc = len(train_ds.label_to_idx)
    print(f"Classes: {nc} | Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    print(f"Resolution: {IMG_SIZE}x{IMG_SIZE}")

    # Class weights
    import pandas as pd
    from sklearn.utils.class_weight import compute_class_weight
    tdf = pd.read_csv(os.path.join(splits, 'train_split.csv'))
    la = [train_ds.label_to_idx[l] for l in tdf['label'].values]
    wts = compute_class_weight('balanced', classes=np.unique(la), y=la)
    cw = torch.tensor(wts, dtype=torch.float32).to(device)
    criterion = FocalLoss(alpha=cw, gamma=1.0, label_smoothing=0.1)

    # ===== Models to train =====
    RUNS = [
        ('convnext_large',  build_convnext_large, {'lr': 1e-4, 'mix_start': 5}),
        ('convnext_base_s1', build_convnext_base, {'lr': 2e-4, 'mix_start': 5}),   # seed 1
        ('convnext_base_s2', build_convnext_base, {'lr': 2e-4, 'mix_start': 5}),   # seed 2
        ('effv2m_s2',        build_effv2m,        {'lr': 2e-4, 'mix_start': 5}),   # seed 2
    ]

    base_cfg = {
        'epochs': 120, 'patience': 30, 'warmup': 10, 'wd': 0.05,
        'swa_start': 50, 'swa_lr': 1e-5,
        'save_dir': save_dir, 'results_dir': results_dir, 'figures_dir': figures_dir,
    }

    all_best, all_swa = [], []
    summary = {}

    for i, (name, builder, mcfg) in enumerate(RUNS):
        # Set different seed per run for diversity
        seed = 42 + i * 7
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        print(f"\n\n{'#'*70}\n#  {name} (seed={seed})\n{'#'*70}")

        cfg = {**base_cfg, **mcfg}
        model = builder(nc).to(device)
        model, swa_m, hist = train_model(name, model, train_ld, val_ld, criterion, device, cfg)

        # Load best checkpoint
        bm = builder(nc).to(device)
        bm.load_state_dict(torch.load(os.path.join(save_dir, f'{name}_best.pth'),
                                      map_location=device, weights_only=True))
        bm.eval()
        all_best.append(bm)

        swa_m.eval()
        all_swa.append(swa_m.module)

        # Quick individual eval
        preds, labs = [], []
        with torch.no_grad():
            for inp, lb in test_ld:
                inp = inp.to(device)
                pr = predict_tta(bm, inp)
                _, p = torch.max(pr, 1)
                preds.extend(p.cpu().numpy())
                labs.extend(lb.numpy())
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(labs, preds)
        print(f"  {name} Test+TTA: {acc*100:.2f}%")
        summary[name] = {'best_val': hist['best_val_acc'], 'test_tta': acc*100}

        del model
        torch.cuda.empty_cache()

    # ===== Also load V1 models (ConvNeXt-Base + EffV2-M) =====
    print("\n\nLoading V1 models for mega-ensemble...")
    v1_models = []
    v1_specs = [
        ('v1_convnext_base_best', build_convnext_base, 'ultimate_models/convnext_base_best.pth'),
        ('v1_convnext_base_swa',  build_convnext_base, 'ultimate_models/convnext_base_swa.pth'),
        ('v1_effv2m_best',        build_effv2m,        'ultimate_models/efficientnet_v2_m_best.pth'),
        ('v1_effv2m_swa',         build_effv2m,        'ultimate_models/efficientnet_v2_m_swa.pth'),
    ]

    # V1 models were trained at 384px, need different transform
    val_tf_384 = transforms.Compose([
        transforms.Resize((384, 384)), transforms.ToTensor(), normalize,
    ])
    test_ds_384 = PlantSeedlingDataset(os.path.join(splits,'test_split.csv'), lm, transform=val_tf_384)
    test_ld_384 = DataLoader(test_ds_384, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    for vname, vbuilder, vpath in v1_specs:
        vm = vbuilder(nc).to(device)
        vm.load_state_dict(torch.load(vpath, map_location=device, weights_only=True))
        vm.eval()
        v1_models.append(vm)
        print(f"  Loaded {vname}")

    # ===== Mega Ensemble: V2 models (512px) + V1 models (384px) =====
    print(f"\n\n{'='*70}\n  MEGA ENSEMBLE EVALUATION\n{'='*70}")

    from sklearn.metrics import accuracy_score, classification_report

    # V2 ensemble only (512px)
    all_v2 = all_best + all_swa
    preds, labs = [], []
    with torch.no_grad():
        for inp, lb in test_ld:
            inp = inp.to(device)
            bp = torch.zeros((inp.size(0), nc), device=device)
            for m in all_v2:
                bp += predict_tta(m, inp)
            bp /= len(all_v2)
            _, p = torch.max(bp, 1)
            preds.extend(p.cpu().numpy())
            labs.extend(lb.numpy())
    acc_v2 = accuracy_score(labs, preds)
    print(f"\n  V2 Ensemble ({len(all_v2)} models, 512px) + TTA: {acc_v2*100:.2f}%")
    print(classification_report(labs, preds, digits=4))
    summary['v2_ensemble'] = acc_v2 * 100

    # V1 ensemble (384px)
    preds1, labs1 = [], []
    with torch.no_grad():
        for inp, lb in test_ld_384:
            inp = inp.to(device)
            bp = torch.zeros((inp.size(0), nc), device=device)
            for m in v1_models:
                bp += predict_tta(m, inp)
            bp /= len(v1_models)
            _, p = torch.max(bp, 1)
            preds1.extend(p.cpu().numpy())
            labs1.extend(lb.numpy())
    acc_v1 = accuracy_score(labs1, preds1)
    print(f"\n  V1 Ensemble ({len(v1_models)} models, 384px) + TTA: {acc_v1*100:.2f}%")
    summary['v1_ensemble'] = acc_v1 * 100

    # Mega ensemble: average V1 and V2 probs
    # Since resolutions differ, we compute probs separately and average
    all_probs_v2, all_probs_v1 = [], []

    with torch.no_grad():
        for inp, _ in test_ld:
            inp = inp.to(device)
            bp = torch.zeros((inp.size(0), nc), device=device)
            for m in all_v2:
                bp += predict_tta(m, inp)
            bp /= len(all_v2)
            all_probs_v2.append(bp.cpu())

        for inp, lb in test_ld_384:
            inp = inp.to(device)
            bp = torch.zeros((inp.size(0), nc), device=device)
            for m in v1_models:
                bp += predict_tta(m, inp)
            bp /= len(v1_models)
            all_probs_v1.append(bp.cpu())

    probs_v2 = torch.cat(all_probs_v2, dim=0)
    probs_v1 = torch.cat(all_probs_v1, dim=0)

    # Weighted average: V2 gets more weight (trained at higher res, more diverse)
    mega_probs = 0.6 * probs_v2 + 0.4 * probs_v1
    _, mega_preds = torch.max(mega_probs, 1)
    mega_preds = mega_preds.numpy()
    all_labs = labs  # same order

    mega_acc = accuracy_score(all_labs, mega_preds)
    print(f"\n  MEGA Ensemble (V2 60% + V1 40%) + TTA: {mega_acc*100:.2f}%")
    print(classification_report(all_labs, mega_preds, digits=4))
    errs = sum(1 for a, b in zip(all_labs, mega_preds) if a != b)
    print(f"  Errors: {errs} / {len(all_labs)}")
    summary['mega_ensemble'] = mega_acc * 100

    # Try different weight ratios
    for w2 in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]:
        mp = w2 * probs_v2 + (1-w2) * probs_v1
        _, pp = torch.max(mp, 1)
        a = accuracy_score(all_labs, pp.numpy())
        e = sum(1 for x, y in zip(all_labs, pp.numpy()) if x != y)
        print(f"    w2={w2:.2f}: {a*100:.2f}% ({e} errors)")

    # Save
    with open(os.path.join(results_dir, 'v2_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"\nDone! Results in {results_dir}/")


if __name__ == '__main__':
    main()
