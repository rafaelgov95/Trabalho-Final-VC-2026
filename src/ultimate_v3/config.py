"""
config.py - Central configuration for Ultimate V3 experiments.
=============================================================
Strategy: K-Fold CV + Cascade Specialist + Extended TTA + Mega Ensemble
Goal: Break past 99.02% → target 99.99% (0-1 errors in 713 test samples)
"""
import os

# ============================================================================
# Paths
# ============================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SPLITS_DIR = os.path.join(PROJECT_ROOT, 'data', 'splits')
SAVE_DIR = os.path.join(PROJECT_ROOT, 'ultimate_v3_models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'ultimate_v3_results')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'ultimate_v3_figures')

# V1/V2 model paths for mega ensemble
V1_MODELS_DIR = os.path.join(PROJECT_ROOT, 'ultimate_models')
V2_MODELS_DIR = os.path.join(PROJECT_ROOT, 'ultimate_v2_models')

# ============================================================================
# K-Fold Training Hyperparameters
# ============================================================================
NUM_FOLDS = 5
IMG_SIZE = 512              # High resolution for fine-grained details
BATCH_SIZE = 24             # H200 can handle this easily
NUM_WORKERS = 8
EPOCHS = 100
PATIENCE = 25
WARMUP_EPOCHS = 8
SWA_START = 55
SWA_LR = 1e-5
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0

# Per-architecture learning rates
LR_MAP = {
    'convnext_base': 2e-4,
    'efficientnet_v2_l': 1.5e-4,
    'convnext_large': 1e-4,
}

# Mixup/CutMix
MIX_START_EPOCH = 5         # Delayed activation
MIX_PROB = 0.3
MIXUP_ALPHA = 0.3
CUTMIX_ALPHA = 1.0

# Focal Loss
FOCAL_GAMMA = 1.0
LABEL_SMOOTHING = 0.1

# ============================================================================
# Cascade Specialist Hyperparameters
# ============================================================================
CASCADE_IMG_SIZE = 600      # Extra high res for the 2-class problem
CASCADE_EPOCHS = 80
CASCADE_PATIENCE = 20
CASCADE_LR = 1e-4
CASCADE_BATCH_SIZE = 32
CASCADE_CLASSES = ['Black-grass', 'Loose Silky-bent']

# ============================================================================
# Architectures to train in K-Fold
# ============================================================================
KFOLD_ARCHITECTURES = [
    'convnext_base',
    'efficientnet_v2_l',
]

# ============================================================================
# TTA Configuration
# ============================================================================
TTA_VARIATIONS = 16         # Extended: original + 3 rot + 2 flip + 2 combo + 4 scale + 4 color

# ============================================================================
# Ensemble Configuration
# ============================================================================
CASCADE_CONFIDENCE_THRESHOLD = 0.85  # Defer to specialist when below this
