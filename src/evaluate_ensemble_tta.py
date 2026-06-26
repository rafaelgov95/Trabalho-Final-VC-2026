import os
import argparse
import glob
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.transforms import functional as TF
from sklearn.metrics import accuracy_score

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.dataset import get_dataloaders
from models.architectures import build_model

def get_tta_predictions(model, inputs):
    """
    Returns averaged predictions across Original, H-Flip, and V-Flip.
    """
    # Original
    out_orig = F.softmax(model(inputs), dim=1)
    
    # Horizontal Flip
    inputs_hf = TF.hflip(inputs)
    out_hf = F.softmax(model(inputs_hf), dim=1)
    
    # Vertical Flip
    inputs_vf = TF.vflip(inputs)
    out_vf = F.softmax(model(inputs_vf), dim=1)
    
    # Rotations
    inputs_r90 = TF.rotate(inputs, 90)
    out_r90 = F.softmax(model(inputs_r90), dim=1)
    
    inputs_r180 = TF.rotate(inputs, 180)
    out_r180 = F.softmax(model(inputs_r180), dim=1)
    
    inputs_r270 = TF.rotate(inputs, 270)
    out_r270 = F.softmax(model(inputs_r270), dim=1)
    
    # Average probabilities across 6 variations
    return (out_orig + out_hf + out_vf + out_r90 + out_r180 + out_r270) / 6.0

def evaluate_ensemble(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Dataloaders (test_loader uses no augmentation)
    _, _, test_loader, label_map = get_dataloaders(
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_augmentation=False,
        use_segmentation=args.use_segmentation
    )
    num_classes = len(label_map)
    
    # Load all models
    models = []
    print("Loading models for Ensemble...")
    for model_path in args.model_paths:
        # Infer model name from path
        name = os.path.basename(model_path)
        
        # Heuristic to find model architecture
        if 'convnext' in name:
            arch = 'convnext_small'
        elif 'efficientnet_v2' in name:
            arch = 'efficientnet_v2_s'
        elif 'efficientnet' in name:
            arch = 'efficientnet_b0'
        elif 'densenet' in name:
            arch = 'densenet121'
        elif 'mobilenet' in name:
            arch = 'mobilenet_v2'
        else:
            arch = 'resnet50'
                
        print(f"Loading {arch} from {model_path}")
        model = build_model(arch, num_classes=num_classes, fine_tune_type='full').to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        models.append(model)
        
    if len(models) == 0:
        print("No models provided for ensemble!")
        return
        
    # Evaluate
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Ensemble + TTA Evaluation"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            batch_probs = torch.zeros((inputs.size(0), num_classes)).to(device)
            
            for model in models:
                if args.use_tta:
                    probs = get_tta_predictions(model, inputs)
                else:
                    probs = F.softmax(model(inputs), dim=1)
                batch_probs += probs
                
            batch_probs /= len(models)
            
            _, preds = torch.max(batch_probs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    acc = accuracy_score(all_labels, all_preds)
    print(f"\\nFinal Ensemble Accuracy: {acc * 100:.2f}%")
    print(f"(Models used: {len(models)} | TTA enabled: {args.use_tta})")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_paths', nargs='+', required=True, help="List of model paths (.pth)")
    parser.add_argument('--splits_dir', type=str, default='data/splits')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--use_tta', action='store_true', help="Enable Test-Time Augmentation")
    parser.add_argument('--use_segmentation', action='store_true', help="Use HSV background masking")
    args = parser.parse_args()
    
    evaluate_ensemble(args)
