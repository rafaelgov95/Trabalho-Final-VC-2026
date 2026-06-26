import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from torchvision import transforms

# Fix for OpenCV segmentation faults in PyTorch DataLoader workers
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

def create_mask_for_plant(image):
    """Applies HSV masking to extract only the green plant from the background and crops to bounding box."""
    # Convert PIL Image to numpy array (RGB)
    img = np.array(image)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    # Slight blur to reduce noise
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    
    # Convert RGB to HSV
    img_hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)
    
    # Define expanded green mask in HSV
    lower_green = np.array([25, 25, 25])
    upper_green = np.array([95, 255, 255])
    
    # Create mask
    mask = cv2.inRange(img_hsv, lower_green, upper_green)
    
    # Morphological operations to clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # Apply mask
    result = cv2.bitwise_and(img, img, mask=mask)
    
    # Find bounding box of non-zero pixels
    y_coords, x_coords = np.nonzero(mask)
    if len(y_coords) > 0 and len(x_coords) > 0:
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        
        # Add small padding ensuring we stay within image bounds
        pad = 30
        h, w, _ = result.shape
        y_min = max(0, y_min - pad)
        y_max = min(h, y_max + pad + 1)
        x_min = max(0, x_min - pad)
        x_max = min(w, x_max + pad + 1)
        
        result = result[y_min:y_max, x_min:x_max]
    
    # Return as PIL Image
    return Image.fromarray(result)

class PlantSeedlingDataset(Dataset):
    def __init__(self, csv_file, label_map_file, root_dir='', transform=None, use_segmentation=False):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            label_map_file (string): Path to the csv file containing label to index mapping.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on a sample.
            use_segmentation (bool): Whether to apply HSV background masking.
        """
        self.data_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.use_segmentation = use_segmentation
        
        # Load label mapping
        label_df = pd.read_csv(label_map_file)
        self.label_to_idx = dict(zip(label_df['label'], label_df['index']))

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = os.path.join(self.root_dir, self.data_frame.iloc[idx, 0])
        # Convert to RGB as required
        image = Image.open(img_name).convert('RGB')
        
        label_str = self.data_frame.iloc[idx, 1]
        label = self.label_to_idx[label_str]

        # Apply HSV mask to remove background
        if self.use_segmentation:
            image = create_mask_for_plant(image)

        if self.transform:
            image = self.transform(image)

        return image, label

def get_transforms(use_augmentation=True):
    """
    Returns the torchvision transforms for training and evaluation.
    
    Args:
        use_augmentation (bool): Whether to apply data augmentation.
    """
    # Base transforms required by the project
    base_size = 384
    
    # ImageNet normalization
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
                                     
    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.Resize((base_size, base_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=180), # Rotation
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)), # Translation
            transforms.ColorJitter(brightness=0.2, contrast=0.2), # Brightness & Contrast
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.2)) # Reduced Random Erasing
        ])
    else:
        # Just standard preprocessing without augmentation
        train_transform = transforms.Compose([
            transforms.Resize((base_size, base_size)), # Resize directly to 256x256
            transforms.ToTensor(),
            normalize
        ])
        
    # Validation/Test transform never uses augmentation
    val_test_transform = transforms.Compose([
        transforms.Resize((base_size, base_size)), # Direct resize
        transforms.ToTensor(),
        normalize
    ])
    
    return train_transform, val_test_transform

def get_dataloaders(splits_dir, batch_size=32, num_workers=4, use_augmentation=True, use_segmentation=False):
    """
    Creates DataLoaders for Train, Validation, and Test splits.
    """
    train_transform, val_transform = get_transforms(use_augmentation=use_augmentation)
    
    label_map_file = os.path.join(splits_dir, 'label_map.csv')
    
    train_dataset = PlantSeedlingDataset(
        csv_file=os.path.join(splits_dir, 'train_split.csv'),
        label_map_file=label_map_file,
        transform=train_transform,
        use_segmentation=use_segmentation
    )
    
    val_dataset = PlantSeedlingDataset(
        csv_file=os.path.join(splits_dir, 'val_split.csv'),
        label_map_file=label_map_file,
        transform=val_transform,
        use_segmentation=use_segmentation
    )
    
    test_dataset = PlantSeedlingDataset(
        csv_file=os.path.join(splits_dir, 'test_split.csv'),
        label_map_file=label_map_file,
        transform=val_transform,
        use_segmentation=use_segmentation
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader, test_loader, train_dataset.label_to_idx
