import os
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights, convnext_small, ConvNeXt_Small_Weights
from dataset import get_dataloaders
from train import train_model

def main():
    print("Starting Segmented Training for 99.99% accuracy...")
    
    # 1. Setup DataLoaders WITH use_segmentation=True
    splits_dir = 'data/splits'
    batch_size = 32
    num_workers = 4
    
    train_loader, val_loader, test_loader, label_map = get_dataloaders(
        splits_dir=splits_dir, 
        batch_size=batch_size, 
        num_workers=num_workers,
        use_augmentation=True,
        use_segmentation=True # <--- The key difference!
    )
    
    num_classes = len(label_map)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Directories
    os.makedirs('segmented_models', exist_ok=True)
    os.makedirs('segmented_results', exist_ok=True)
    
    # --- 1. ResNet50 ---
    print("\n--- Training ResNet50 (Segmented) ---")
    model_resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    num_ftrs = model_resnet.fc.in_features
    model_resnet.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, num_classes)
    )
    model_resnet = model_resnet.to(device)
    
    optimizer = torch.optim.AdamW(model_resnet.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    model_resnet, hist_resnet = train_model(
        model_resnet, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs=30, device=device, model_name='segmented_resnet50'
    )
    
    # Save the model
    torch.save(model_resnet.state_dict(), 'segmented_models/resnet50_segmented.pth')
    
    # --- 2. ConvNeXt-Small ---
    print("\n--- Training ConvNeXt-Small (Segmented) ---")
    model_convnext = convnext_small(weights=ConvNeXt_Small_Weights.IMAGENET1K_V1)
    num_ftrs = model_convnext.classifier[2].in_features
    model_convnext.classifier[2] = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, num_classes)
    )
    model_convnext = model_convnext.to(device)
    
    optimizer = torch.optim.AdamW(model_convnext.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    model_convnext, hist_convnext = train_model(
        model_convnext, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs=30, device=device, model_name='segmented_convnext_small'
    )
    
    # Save the model
    torch.save(model_convnext.state_dict(), 'segmented_models/convnext_small_segmented.pth')
    
    print("\nTraining completed. Segmented models saved to 'segmented_models/'.")

if __name__ == '__main__':
    main()
