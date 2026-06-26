import torch
import torch.nn as nn
from torchvision import models

def build_model(model_name, num_classes=12, fine_tune_type='classifier_only'):
    """
    Builds the specified CNN architecture using pre-trained ImageNet weights.
    
    Args:
        model_name (str): 'resnet50', 'efficientnet_b0', 'mobilenet_v2', 'densenet121', 'efficientnet_v2_s', or 'convnext_small'.
        num_classes (int): Number of target classes for the new dataset.
        fine_tune_type (str): 'classifier_only' (freezes base) or 'full' (trains all layers).
        
    Returns:
        model (nn.Module): The PyTorch model ready for training.
    """
    
    if model_name == 'resnet50':
        weights = models.ResNet50_Weights.IMAGENET1K_V1
        model = models.resnet50(weights=weights)
        
        if fine_tune_type == 'classifier_only':
            for param in model.parameters():
                param.requires_grad = False
                
        # Replace the fully connected layer
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
        
    elif model_name == 'efficientnet_b0':
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)
        
        if fine_tune_type == 'classifier_only':
            for param in model.parameters():
                param.requires_grad = False
                
        # Replace the classifier block
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, num_classes)
        
    elif model_name == 'mobilenet_v2':
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
        model = models.mobilenet_v2(weights=weights)
        
        if fine_tune_type == 'classifier_only':
            for param in model.parameters():
                param.requires_grad = False
                
        # Replace the classifier block
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, num_classes)
        
    elif model_name == 'densenet121':
        weights = models.DenseNet121_Weights.IMAGENET1K_V1
        model = models.densenet121(weights=weights)
        
        if fine_tune_type == 'classifier_only':
            for param in model.parameters():
                param.requires_grad = False
                
        # Replace the classifier block
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, num_classes)
        
    elif model_name == 'efficientnet_v2_s':
        weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        model = models.efficientnet_v2_s(weights=weights)
        
        if fine_tune_type == 'classifier_only':
            for param in model.parameters():
                param.requires_grad = False
                
        # Replace the classifier block
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, num_classes)
        
    elif model_name == 'convnext_small':
        weights = models.ConvNeXt_Small_Weights.IMAGENET1K_V1
        model = models.convnext_small(weights=weights)
        
        if fine_tune_type == 'classifier_only':
            for param in model.parameters():
                param.requires_grad = False
                
        # Replace the classifier block
        num_ftrs = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(num_ftrs, num_classes)
        
    else:
        raise ValueError(f"Model '{model_name}' not supported.")
        
    return model

if __name__ == "__main__":
    # Test model instantiation
    for name in ['resnet50', 'efficientnet_b0', 'mobilenet_v2', 'densenet121', 'efficientnet_v2_s', 'convnext_small']:
        m = build_model(name, num_classes=12, fine_tune_type='classifier_only')
        print(f"{name} initialized successfully.")
