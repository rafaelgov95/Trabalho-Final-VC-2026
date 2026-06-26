import os
import time
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dataset import get_dataloaders
from models.architectures import build_model
from src.utils import EarlyStopping, plot_training_curves, save_history

def train_model(args):
    # Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Dataloaders
    train_loader, val_loader, test_loader, label_map = get_dataloaders(
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_augmentation=args.use_augmentation,
        use_segmentation=args.use_segmentation
    )
    num_classes = len(label_map)
    
    # Model
    model = build_model(
        model_name=args.model_name,
        num_classes=num_classes,
        fine_tune_type=args.fine_tune_type
    ).to(device)
    
    # Measure total parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,} | Trainable: {trainable_params:,}")
    
    # Class Weights for Imbalanced Dataset
    import pandas as pd
    import numpy as np
    from sklearn.utils.class_weight import compute_class_weight
    
    train_df = pd.read_csv(os.path.join(args.splits_dir, 'train_split.csv'))
    labels = train_df['label'].values
    label_indices = [label_map[l] for l in labels]
    unique_indices = np.unique(label_indices)
    weights = compute_class_weight(class_weight='balanced', classes=unique_indices, y=label_indices)
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)
    
    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    
    if args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    elif args.optimizer == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-2)
    else:
        optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9)
        
    # Learning Rate Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    # Early Stopping
    os.makedirs(args.saved_models_dir, exist_ok=True)
    best_model_path = os.path.join(args.saved_models_dir, f'{args.experiment_name}_best.pth')
    last_model_path = os.path.join(args.saved_models_dir, f'{args.experiment_name}_last.pth')
    
    early_stopping = EarlyStopping(
        patience=args.patience, 
        verbose=True, 
        path=best_model_path
    )
    
    # History
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'epoch_times': []}
    
    start_train_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        
        # Training Phase
        model.train()
        running_loss = 0.0
        corrects = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == labels.data).item()
            total += labels.size(0)
            
            pbar.set_postfix({'loss': loss.item()})
            
        train_loss = running_loss / total
        train_acc = (corrects / total) * 100
        
        # Validation Phase
        model.eval()
        val_running_loss = 0.0
        val_corrects = 0
        val_total = 0
        
        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]")
            for inputs, labels in pbar_val:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels.data).item()
                val_total += labels.size(0)
                
        val_loss = val_running_loss / val_total
        val_acc = (val_corrects / val_total) * 100
        
        epoch_time = time.time() - epoch_start_time
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_time)
        
        print(f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | Time: {epoch_time:.0f}s")
        
        # Step the scheduler
        scheduler.step()
        
        # Early Stopping check
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break
            
    total_train_time = time.time() - start_train_time
    print(f"Training completed in {total_train_time//60:.0f}m {total_train_time%60:.0f}s")
    
    # Save the last model
    torch.save(model.state_dict(), last_model_path)
    
    # Save metrics and plots
    history['total_train_time'] = total_train_time
    history['total_params'] = total_params
    history['trainable_params'] = trainable_params
    
    # Optionally record max memory allocated
    if torch.cuda.is_available():
        history['max_gpu_memory_MB'] = torch.cuda.max_memory_allocated(device) / (1024**2)
        
    save_history(history, args.results_dir, args.experiment_name)
    plot_training_curves(history, args.figures_dir, args.experiment_name)
    
    print(f"Experiment {args.experiment_name} finished and saved.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train CNN for Plant Seedling Classification")
    parser.add_argument('--experiment_name', type=str, required=True, help='Name of the experiment')
    parser.add_argument('--model_name', type=str, default='resnet50', choices=['resnet50', 'efficientnet_b0', 'mobilenet_v2', 'densenet121', 'efficientnet_v2_s', 'convnext_small'])
    parser.add_argument('--fine_tune_type', type=str, default='classifier_only', choices=['classifier_only', 'full'])
    parser.add_argument('--use_augmentation', action='store_true', help='Use data augmentation')
    parser.add_argument('--use_segmentation', action='store_true', help='Use HSV background masking')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--optimizer', type=str, default='adamw')
    parser.add_argument('--patience', type=int, default=25, help='Early stopping patience')
    
    parser.add_argument('--splits_dir', type=str, default='data/splits')
    parser.add_argument('--saved_models_dir', type=str, default='saved_models')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--figures_dir', type=str, default='figures')
    parser.add_argument('--num_workers', type=int, default=4)
    
    args = parser.parse_args()
    train_model(args)
