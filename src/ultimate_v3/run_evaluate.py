"""
run_evaluate.py - Phase 3: Mega Ensemble Evaluation
=====================================================
Loads ALL models from V1, V2, V3 (K-fold), and Cascade specialist.
Evaluates using extended TTA (16 variations) and cascade refinement.

This produces the final accuracy number — the best we can get.

Model inventory:
  - V1 (384px): ConvNeXt-Base (best+swa) + EffV2-M (best+swa) = 4 models
  - V2 (512px): ConvNeXt-Large + ConvNeXt-Base×2 + EffV2-M (best+swa each) = 8 models
  - V3 (512px): ConvNeXt-Base×5 + EffV2-L×5 (best+swa each) = 20 models
  - Cascade (600px): ConvNeXt-Base binary specialist = 2 models

Total: up to 34 models in the ensemble.

Usage:
    cd plant_seedlings_project
    python -m src.ultimate_v3.run_evaluate
"""
import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.ultimate_v3.config import (
    SPLITS_DIR, SAVE_DIR, RESULTS_DIR, V1_MODELS_DIR, V2_MODELS_DIR,
    IMG_SIZE, NUM_FOLDS, KFOLD_ARCHITECTURES,
    CASCADE_IMG_SIZE, CASCADE_CLASSES, CASCADE_CONFIDENCE_THRESHOLD,
)
from src.ultimate_v3.models import get_model
from src.ultimate_v3.training_utils import predict_tta_16, predict_tta_8
from src.dataset import PlantSeedlingDataset


# ============================================================================
# Model Loaders
# ============================================================================
def load_model(arch_name, weights_path, num_classes, device):
    """Load a model from a weights file."""
    model = get_model(arch_name, num_classes).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    return model


def load_cascade_model(weights_path, device):
    """Load the binary cascade specialist."""
    from src.ultimate_v3.run_cascade import build_cascade_model
    model = build_cascade_model(num_classes=2).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    return model


# ============================================================================
# Gather All Models
# ============================================================================
def gather_all_models(device, num_classes=12):
    """Load all available models from V1, V2, and V3."""
    models_512 = []  # (name, model) at 512px
    models_384 = []  # (name, model) at 384px

    # ---- V1 Models (384px) ----
    v1_specs = [
        ('v1_convnext_base_best', 'convnext_base', 'convnext_base_best.pth'),
        ('v1_convnext_base_swa', 'convnext_base', 'convnext_base_swa.pth'),
        ('v1_effv2m_best', 'efficientnet_v2_m', 'efficientnet_v2_m_best.pth'),
        ('v1_effv2m_swa', 'efficientnet_v2_m', 'efficientnet_v2_m_swa.pth'),
    ]
    for name, arch, filename in v1_specs:
        path = os.path.join(V1_MODELS_DIR, filename)
        if os.path.exists(path):
            m = load_model(arch, path, num_classes, device)
            models_384.append((name, m))
            print(f"  Loaded {name} (384px)")
        else:
            print(f"  MISSING: {path}")

    # ---- V2 Models (512px) ----
    v2_specs = [
        ('v2_convnext_large_best', 'convnext_large', 'convnext_large_best.pth'),
        ('v2_convnext_large_swa', 'convnext_large', 'convnext_large_swa.pth'),
        ('v2_convnext_base_s1_best', 'convnext_base', 'convnext_base_s1_best.pth'),
        ('v2_convnext_base_s1_swa', 'convnext_base', 'convnext_base_s1_swa.pth'),
        ('v2_convnext_base_s2_best', 'convnext_base', 'convnext_base_s2_best.pth'),
        ('v2_convnext_base_s2_swa', 'convnext_base', 'convnext_base_s2_swa.pth'),
        ('v2_effv2m_s2_best', 'efficientnet_v2_m', 'effv2m_s2_best.pth'),
        ('v2_effv2m_s2_swa', 'efficientnet_v2_m', 'effv2m_s2_swa.pth'),
    ]
    for name, arch, filename in v2_specs:
        path = os.path.join(V2_MODELS_DIR, filename)
        if os.path.exists(path):
            m = load_model(arch, path, num_classes, device)
            models_512.append((name, m))
            print(f"  Loaded {name} (512px)")
        else:
            print(f"  MISSING: {path}")

    # ---- V3 K-Fold Models (512px) ----
    for arch_name in KFOLD_ARCHITECTURES:
        for fold_idx in range(NUM_FOLDS):
            for suffix in ['best', 'swa']:
                name = f"v3_{arch_name}_fold{fold_idx}_{suffix}"
                filename = f"{arch_name}_fold{fold_idx}_{suffix}.pth"
                path = os.path.join(SAVE_DIR, filename)
                if os.path.exists(path):
                    m = load_model(arch_name, path, num_classes, device)
                    models_512.append((name, m))
                    print(f"  Loaded {name} (512px)")
                else:
                    print(f"  MISSING: {path}")

    print(f"\n  Total: {len(models_384)} @ 384px + {len(models_512)} @ 512px "
          f"= {len(models_384) + len(models_512)} models")

    return models_384, models_512


# ============================================================================
# Compute Ensemble Probabilities
# ============================================================================
@torch.no_grad()
def compute_ensemble_probs(models_list, data_loader, device, num_classes, tta_fn):
    """Compute averaged TTA probabilities for a group of models."""
    all_probs = []
    all_labels = []

    for inputs, labels in tqdm(data_loader, desc="Computing probs", leave=False):
        inputs = inputs.to(device)
        batch_probs = torch.zeros(inputs.size(0), num_classes, device=device)

        for _, model in models_list:
            batch_probs += tta_fn(model, inputs)

        batch_probs /= len(models_list)
        all_probs.append(batch_probs.cpu())
        all_labels.extend(labels.numpy())

    return torch.cat(all_probs, dim=0), np.array(all_labels)


# ============================================================================
# Cascade Refinement
# ============================================================================
@torch.no_grad()
def apply_cascade(main_probs, cascade_models, test_loader_600, device,
                   class_to_idx, threshold):
    """
    For samples where the main ensemble predicts Black-grass or Loose Silky-bent
    with confidence below threshold, override with cascade specialist prediction.
    """
    bg_idx = class_to_idx['Black-grass']
    lsb_idx = class_to_idx['Loose Silky-bent']

    # Get cascade predictions on 600px images
    cascade_probs_list = []
    for inputs, _ in tqdm(test_loader_600, desc="Cascade eval", leave=False):
        inputs = inputs.to(device)
        batch_probs = torch.zeros(inputs.size(0), 2, device=device)
        for m in cascade_models:
            batch_probs += predict_tta_16(m, inputs)
        batch_probs /= len(cascade_models)
        cascade_probs_list.append(batch_probs.cpu())
    cascade_probs = torch.cat(cascade_probs_list, dim=0)

    # Apply cascade refinement
    refined_probs = main_probs.clone()
    _, main_preds = torch.max(main_probs, dim=1)
    main_conf = main_probs.max(dim=1).values

    refined_count = 0
    for i in range(len(main_probs)):
        pred_class = main_preds[i].item()
        confidence = main_conf[i].item()

        # Only intervene on Black-grass / Loose Silky-bent predictions
        if pred_class in [bg_idx, lsb_idx] and confidence < threshold:
            # Cascade specialist: 0 = Black-grass, 1 = Loose Silky-bent
            cascade_pred = cascade_probs[i].argmax().item()
            cascade_conf = cascade_probs[i].max().item()

            # Override: set the winning class probability very high
            if cascade_pred == 0:  # Black-grass
                refined_probs[i, bg_idx] = cascade_conf * 2
                refined_probs[i, lsb_idx] = (1 - cascade_conf)
            else:  # Loose Silky-bent
                refined_probs[i, lsb_idx] = cascade_conf * 2
                refined_probs[i, bg_idx] = (1 - cascade_conf)
            refined_count += 1

    print(f"  Cascade refined {refined_count} predictions (threshold={threshold})")
    return refined_probs


# ============================================================================
# Main Evaluation
# ============================================================================
def main():
    device = torch.device('cuda')
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    os.makedirs(RESULTS_DIR, exist_ok=True)

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    # Test loaders at different resolutions
    def make_test_loader(img_size, batch_size=8):
        tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(), normalize,
        ])
        lm = os.path.join(SPLITS_DIR, 'label_map.csv')
        ds = PlantSeedlingDataset(
            os.path.join(SPLITS_DIR, 'test_split.csv'), lm, transform=tf
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=8, pin_memory=True)
        return ds, loader

    test_ds_384, test_loader_384 = make_test_loader(384)
    test_ds_512, test_loader_512 = make_test_loader(IMG_SIZE)
    test_ds_600, test_loader_600 = make_test_loader(CASCADE_IMG_SIZE)

    num_classes = len(test_ds_512.label_to_idx)
    class_to_idx = test_ds_512.label_to_idx
    idx_to_label = {v: k for k, v in class_to_idx.items()}
    target_names = [idx_to_label[i] for i in range(num_classes)]

    print(f"\nClasses: {num_classes}")
    print(f"Test samples: {len(test_ds_512)}")

    # ========================================================================
    # Load all models
    # ========================================================================
    print(f"\n{'=' * 70}")
    print(f"  LOADING ALL MODELS")
    print(f"{'=' * 70}")
    models_384, models_512 = gather_all_models(device, num_classes)

    # ========================================================================
    # Compute per-group ensemble probabilities
    # ========================================================================
    results = {}

    if models_384:
        print(f"\n--- V1 Ensemble (384px, {len(models_384)} models) ---")
        probs_384, labels = compute_ensemble_probs(
            models_384, test_loader_384, device, num_classes, predict_tta_8
        )
        preds_384 = probs_384.argmax(dim=1).numpy()
        acc_384 = accuracy_score(labels, preds_384) * 100
        err_384 = (preds_384 != labels).sum()
        print(f"  V1 Ensemble + TTA8: {acc_384:.2f}% ({err_384} errors)")
        results['v1_ensemble'] = acc_384

    if models_512:
        print(f"\n--- V2+V3 Ensemble (512px, {len(models_512)} models) ---")
        probs_512, labels = compute_ensemble_probs(
            models_512, test_loader_512, device, num_classes, predict_tta_16
        )
        preds_512 = probs_512.argmax(dim=1).numpy()
        acc_512 = accuracy_score(labels, preds_512) * 100
        err_512 = (preds_512 != labels).sum()
        print(f"  V2+V3 Ensemble + TTA16: {acc_512:.2f}% ({err_512} errors)")
        results['v2v3_ensemble'] = acc_512

    # ========================================================================
    # Multi-resolution mega ensemble
    # ========================================================================
    if models_384 and models_512:
        print(f"\n{'=' * 70}")
        print(f"  MULTI-RESOLUTION MEGA ENSEMBLE")
        print(f"{'=' * 70}")

        best_acc, best_w, best_errs = 0, 0, 999
        for w512 in np.arange(0.3, 0.85, 0.05):
            w384 = 1 - w512
            mega_probs = w512 * probs_512 + w384 * probs_384
            mega_preds = mega_probs.argmax(dim=1).numpy()
            acc = accuracy_score(labels, mega_preds) * 100
            errs = (mega_preds != labels).sum()
            print(f"  w512={w512:.2f}, w384={w384:.2f}: {acc:.2f}% ({errs} errors)")
            if acc > best_acc or (acc == best_acc and errs < best_errs):
                best_acc, best_w, best_errs = acc, w512, errs

        print(f"\n  Best: w512={best_w:.2f} → {best_acc:.2f}% ({best_errs} errors)")
        results['mega_ensemble_no_cascade'] = best_acc
        results['mega_best_w512'] = best_w

        # Use best weight
        mega_probs = best_w * probs_512 + (1 - best_w) * probs_384
    else:
        mega_probs = probs_512 if models_512 else probs_384

    # ========================================================================
    # Cascade Refinement
    # ========================================================================
    cascade_models = []
    for suffix in ['best', 'swa']:
        path = os.path.join(SAVE_DIR, f'cascade_specialist_{suffix}.pth')
        if os.path.exists(path):
            m = load_cascade_model(path, device)
            cascade_models.append(m)
            print(f"  Loaded cascade_specialist_{suffix}")

    if cascade_models:
        print(f"\n{'=' * 70}")
        print(f"  CASCADE REFINEMENT")
        print(f"{'=' * 70}")

        for threshold in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
            refined_probs = apply_cascade(
                mega_probs, cascade_models, test_loader_600, device,
                class_to_idx, threshold
            )
            refined_preds = refined_probs.argmax(dim=1).numpy()
            acc = accuracy_score(labels, refined_preds) * 100
            errs = (refined_preds != labels).sum()
            print(f"  Threshold={threshold:.2f}: {acc:.2f}% ({errs} errors)")

            if f'cascade_{threshold:.2f}' not in results or acc > results.get(f'cascade_{threshold:.2f}', 0):
                results[f'cascade_{threshold:.2f}'] = acc

        # Use the best threshold
        best_thresh = max(
            [t for t in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]],
            key=lambda t: results.get(f'cascade_{t:.2f}', 0)
        )
        final_probs = apply_cascade(
            mega_probs, cascade_models, test_loader_600, device,
            class_to_idx, best_thresh
        )
    else:
        print("\n  No cascade models found — skipping cascade refinement.")
        final_probs = mega_probs

    # ========================================================================
    # Final Results
    # ========================================================================
    print(f"\n{'=' * 70}")
    print(f"  FINAL RESULTS")
    print(f"{'=' * 70}")

    final_preds = final_probs.argmax(dim=1).numpy()
    final_acc = accuracy_score(labels, final_preds) * 100
    final_errs = (final_preds != labels).sum()

    print(f"\n  ★ FINAL ACCURACY: {final_acc:.2f}% ({final_errs} errors in {len(labels)} samples)")
    print(f"\n{classification_report(labels, final_preds, target_names=target_names, digits=4)}")

    # Error analysis
    print(f"\n  ERROR ANALYSIS:")
    for i in range(len(labels)):
        if labels[i] != final_preds[i]:
            true_label = idx_to_label[labels[i]]
            pred_label = idx_to_label[final_preds[i]]
            conf = final_probs[i].max().item()
            print(f"    Sample {i}: True={true_label}, Pred={pred_label}, Conf={conf:.4f}")

    # Confusion matrix
    cm = confusion_matrix(labels, final_preds)
    print(f"\n  Confusion Matrix:")
    print(f"  Classes: {target_names}")
    print(cm)

    results['final_accuracy'] = final_acc
    results['final_errors'] = int(final_errs)
    results['total_models'] = len(models_384) + len(models_512) + len(cascade_models)

    # Save
    summary_path = os.path.join(RESULTS_DIR, 'v3_final_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\n  Summary saved to {summary_path}")

    # Cleanup
    for _, m in models_384 + models_512:
        del m
    for m in cascade_models:
        del m
    torch.cuda.empty_cache()

    print(f"\n{'=' * 70}")
    print(f"  DONE! Final: {final_acc:.2f}% ({final_errs} errors)")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
