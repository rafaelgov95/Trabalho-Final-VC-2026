#!/bin/bash
set -e

echo "=== Inciando Treinamento Segmentado (Rumo aos 99.99%) ==="

# Treinamento da ResNet50
python src/train.py \
    --experiment_name resnet50_segmented \
    --model_name resnet50 \
    --fine_tune_type full \
    --use_augmentation \
    --use_segmentation \
    --epochs 30 \
    --patience 10 \
    --saved_models_dir segmented_models \
    --results_dir segmented_results \
    --figures_dir segmented_figures

# Treinamento da ConvNeXt-Small
python src/train.py \
    --experiment_name convnext_small_segmented \
    --model_name convnext_small \
    --fine_tune_type full \
    --use_augmentation \
    --use_segmentation \
    --epochs 30 \
    --patience 10 \
    --saved_models_dir segmented_models \
    --results_dir segmented_results \
    --figures_dir segmented_figures

echo "=== Treinamento Segmentado Finalizado ==="
