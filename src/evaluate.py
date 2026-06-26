import os
import argparse
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, cohen_kappa_score, confusion_matrix
)
from tqdm import tqdm

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dataset import get_dataloaders
from models.architectures import build_model

def top_k_accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size).item())
    return res

def evaluate_model(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating on device: {device}")
    
    # Dataloaders (We only need test_loader, but get_dataloaders returns all)
    _, _, test_loader, label_map = get_dataloaders(
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_augmentation=False # No augmentation during evaluation
    )
    
    # Reverse label map for confusion matrix plotting
    idx_to_label = {v: k for k, v in label_map.items()}
    num_classes = len(label_map)
    class_names = [idx_to_label[i] for i in range(num_classes)]
    
    # Build and load model
    model = build_model(
        model_name=args.model_name,
        num_classes=num_classes,
        fine_tune_type='classifier_only' # Architecture structure doesn't change based on fine_tune_type here
    )
    
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    top3_acc_total = 0.0
    top5_acc_total = 0.0
    num_batches = 0
    
    print("Running inference on test set...")
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Calculate Top-K per batch
            top1, top3, top5 = top_k_accuracy(outputs, labels, topk=(1, 3, 5))
            top3_acc_total += top3
            top5_acc_total += top5
            num_batches += 1
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Calculate metrics
    metrics = {}
    metrics['accuracy'] = accuracy_score(all_labels, all_preds)
    metrics['balanced_accuracy'] = balanced_accuracy_score(all_labels, all_preds)
    metrics['precision_macro'] = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    metrics['f1_macro'] = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    metrics['f1_weighted'] = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    metrics['cohen_kappa'] = cohen_kappa_score(all_labels, all_preds)
    metrics['top3_accuracy'] = top3_acc_total / num_batches
    metrics['top5_accuracy'] = top5_acc_total / num_batches
    
    print("-" * 30)
    print(f"Metrics for {args.experiment_name}:")
    for k, v in metrics.items():
        if 'accuracy' in k:
            print(f"{k.capitalize()}: {v:.2f}%" if v > 1.0 else f"{k.capitalize()}: {v*100:.2f}%")
        else:
            print(f"{k.capitalize()}: {v:.4f}")
    print("-" * 30)
    
    # Save metrics
    os.makedirs(args.results_dir, exist_ok=True)
    metrics_path = os.path.join(args.results_dir, f'{args.experiment_name}_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {args.experiment_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    os.makedirs(args.figures_dir, exist_ok=True)
    cm_path = os.path.join(args.figures_dir, f'{args.experiment_name}_confusion_matrix.png')
    plt.savefig(cm_path)
    plt.close()
    
    print(f"Metrics and Confusion Matrix saved for {args.experiment_name}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate CNN for Plant Seedling Classification")
    parser.add_argument('--experiment_name', type=str, required=True, help='Name of the experiment')
    parser.add_argument('--model_name', type=str, required=True, choices=['resnet50', 'efficientnet_b0', 'mobilenet_v2', 'densenet121'])
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained .pth model file')
    
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--splits_dir', type=str, default='data/splits')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--figures_dir', type=str, default='figures')
    parser.add_argument('--num_workers', type=int, default=4)
    
    args = parser.parse_args()
    evaluate_model(args)
