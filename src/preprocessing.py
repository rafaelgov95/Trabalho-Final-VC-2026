import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split

def create_splits(data_dir, output_dir, test_size=0.15, val_size=0.15, random_state=42):
    """
    Reads the raw image directory, extracts paths and labels, and creates
    stratified train, validation, and test splits.
    
    Args:
        data_dir (str): Path to the directory containing class folders (e.g., 'data/raw/train').
        output_dir (str): Path to save the split CSV files.
        test_size (float): Proportion of the dataset to include in the test split.
        val_size (float): Proportion of the dataset to include in the validation split.
        random_state (int): Random seed for reproducibility.
    """
    
    # Check if data directory exists
    if not os.path.exists(data_dir):
        print(f"Error: Data directory '{data_dir}' not found.")
        print("Please ensure the Kaggle dataset is downloaded and extracted.")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image paths and their corresponding labels
    image_paths = []
    labels = []
    
    # Assuming standard torchvision ImageFolder structure where subdirs are class names
    classes = sorted(os.listdir(data_dir))
    
    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
            
        # Get all images in the class directory (supporting png, jpg, jpeg)
        for ext in ('*.png', '*.jpg', '*.jpeg'):
            for img_path in glob.glob(os.path.join(cls_dir, ext)):
                image_paths.append(img_path)
                labels.append(cls)
                
    if len(image_paths) == 0:
        print(f"Warning: No images found in '{data_dir}'.")
        return
        
    df = pd.DataFrame({
        'filepath': image_paths,
        'label': labels
    })
    
    print(f"Total images found: {len(df)}")
    print(f"Number of classes: {df['label'].nunique()}")
    
    # The requirement is Train 70%, Val 15%, Test 15%.
    # First split: Train+Val (85%) and Test (15%)
    train_val_df, test_df = train_test_split(
        df, 
        test_size=test_size, 
        stratify=df['label'], 
        random_state=random_state
    )
    
    # Calculate relative validation size from the train_val subset
    # If original was 100%, and test is 15%, train_val is 85%.
    # We want Val to be 15% of the original 100%. 
    # So relative_val_size = 15 / 85 = 0.17647...
    relative_val_size = val_size / (1.0 - test_size)
    
    train_df, val_df = train_test_split(
        train_val_df, 
        test_size=relative_val_size, 
        stratify=train_val_df['label'], 
        random_state=random_state
    )
    
    print(f"Split sizes -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Save splits to CSV
    train_df.to_csv(os.path.join(output_dir, 'train_split.csv'), index=False)
    val_df.to_csv(os.path.join(output_dir, 'val_split.csv'), index=False)
    test_df.to_csv(os.path.join(output_dir, 'test_split.csv'), index=False)
    
    # Save a mapping of labels to indices
    unique_labels = sorted(df['label'].unique())
    label_map = {label: idx for idx, label in enumerate(unique_labels)}
    label_df = pd.DataFrame(list(label_map.items()), columns=['label', 'index'])
    label_df.to_csv(os.path.join(output_dir, 'label_map.csv'), index=False)
    
    print(f"Splits and label map saved to '{output_dir}'.")

if __name__ == "__main__":
    # Assuming this script is run from the project root
    RAW_DATA_DIR = 'data/raw/train' # Kaggle extracts training images into 'train' folder
    OUTPUT_DIR = 'data/splits'
    create_splits(RAW_DATA_DIR, OUTPUT_DIR)
