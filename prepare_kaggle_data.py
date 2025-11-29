#!/usr/bin/env python3
"""
Prepare Kaggle Semantic Drone Dataset for training
Organizes images and converts label images to integer masks
"""
import os
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

# Color to class mapping for Semantic Drone Dataset
# Reduced to 6 main classes for simplicity
COLOR_TO_CLASS = {
    (128, 64, 128): 0,   # paved-area (roads)
    (70, 70, 70): 1,     # roof (buildings)
    (0, 102, 0): 2,      # grass/vegetation
    (51, 51, 0): 3,      # tree
    (9, 143, 150): 4,    # car
    (0, 0, 0): 5,        # unlabeled/background
}

# Additional colors mapped to similar classes
EXTRA_COLOR_MAPPING = {
    (130, 76, 0): 0,      # dirt -> paved-area
    (107, 142, 35): 2,    # vegetation -> grass
    (102, 102, 156): 1,   # wall -> roof
    (190, 153, 153): 1,   # fence -> roof
    (153, 153, 153): 1,   # fence-pole -> roof
    (255, 22, 96): 5,     # person -> background
    (119, 11, 32): 4,     # bicycle -> car
    (190, 250, 190): 3,   # bald-tree -> tree
    (112, 103, 87): 0,    # gravel -> paved-area
    (28, 42, 168): 5,     # water -> background
}

def rgb_to_class(rgb_mask):
    """Convert RGB mask to class indices using exact color matching."""
    h, w = rgb_mask.shape[:2]
    class_mask = np.full((h, w), 5, dtype=np.uint8)  # Default to background
    
    # Combine main and extra color mappings
    all_colors = {**COLOR_TO_CLASS, **EXTRA_COLOR_MAPPING}
    
    for color, class_id in all_colors.items():
        # Find pixels matching this exact color
        mask = np.all(rgb_mask == color, axis=-1)
        class_mask[mask] = class_id
    
    return class_mask

def prepare_dataset(input_dir, output_dir, limit=None):
    """
    Prepare dataset by organizing and converting masks.
    
    Args:
        input_dir: Path to raw Kaggle dataset
        output_dir: Path to save organized dataset
        limit: Optional limit on number of images to process
    """
    # Find dataset structure
    possible_paths = [
        os.path.join(input_dir, "dataset", "semantic_drone_dataset"),
        os.path.join(input_dir, "semantic_drone_dataset"),
        os.path.join(input_dir, "dataset"),
        input_dir
    ]
    
    dataset_path = None
    for path in possible_paths:
        if os.path.exists(path):
            dataset_path = path
            break
    
    if not dataset_path:
        print(f"Error: Could not find dataset in {input_dir}")
        print("Please check the directory structure")
        return False
    
    # Look for images and labels
    image_dirs = [
        os.path.join(dataset_path, "original_images"),
        os.path.join(dataset_path, "images"),
        os.path.join(dataset_path, "RGB_color"),
    ]
    
    label_dirs = [
        os.path.join(dataset_path, "label_images_semantic"),
        os.path.join(dataset_path, "labels"),
        os.path.join(dataset_path, "GT_color"),
    ]
    
    image_dir = None
    label_dir = None
    
    for d in image_dirs:
        if os.path.exists(d):
            image_dir = d
            break
    
    for d in label_dirs:
        if os.path.exists(d):
            label_dir = d
            break
    
    if not image_dir or not label_dir:
        print(f"Error: Could not find images or labels")
        print(f"Checked: {image_dirs} and {label_dirs}")
        return False
    
    print(f"Found images in: {image_dir}")
    print(f"Found labels in: {label_dir}")
    
    # Create output directories
    output_images_dir = os.path.join(output_dir, "images")
    output_masks_dir = os.path.join(output_dir, "masks")
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_masks_dir, exist_ok=True)
    
    # Get image files
    image_files = glob(os.path.join(image_dir, "*.jpg")) + \
                  glob(os.path.join(image_dir, "*.png"))
    
    if limit:
        image_files = image_files[:limit]
    
    print(f"\nProcessing {len(image_files)} images...")
    
    for i, img_path in enumerate(tqdm(image_files)):
        basename = os.path.basename(img_path)
        name = os.path.splitext(basename)[0]
        
        # Find corresponding label
        label_path = None
        for ext in ['.png', '.jpg']:
            possible_label = os.path.join(label_dir, name + ext)
            if os.path.exists(possible_label):
                label_path = possible_label
                break
        
        if not label_path:
            print(f"Warning: No label found for {basename}, skipping")
            continue
        
        # Copy image
        output_img_path = os.path.join(output_images_dir, f"image_{i:04d}.jpg")
        img = cv2.imread(img_path)
        cv2.imwrite(output_img_path, img)
        
        # Load semantic mask (already contains class indices 0-23)
        label_img = cv2.imread(label_path,  cv2.IMREAD_GRAYSCALE)
        
        # Map to 6 main classes
        # Original classes -> simplified classes:
        # 0: unlabeled -> 5 (background)
        # 1: paved-area -> 0 (road)
        # 2: dirt -> 0 (road)
        # 3: grass -> 2 (vegetation)
        # 4: gravel -> 0 (road)
        # 5: water -> 5 (background)
        # 6: rocks -> 5 (background)
        # 7: pool -> 5 (background)
        # 8: vegetation -> 2 (vegetation)
        # 9: roof -> 1 (building)
        # 10: wall -> 1 (building)
        # 11: window -> 1 (building)
        # 12: door -> 1 (building)
        # 13: fence -> 1 (building)
        # 14: fence-pole -> 1 (building)
        # 15: person -> 5 (background)
        # 16: dog -> 5 (background)
        # 17: car -> 4 (car)
        # 18: bicycle -> 4 (car)
        # 19: tree -> 3 (tree)
        # 20: bald-tree -> 3 (tree)
        # 21: ar-marker -> 5 (background)
        # 22: obstacle -> 5 (background)
        # 23: conflicting -> 5 (background)
        
        class_mapping = {
            0: 5, 1: 0, 2: 0, 3: 2, 4: 0, 5: 5, 6: 5, 7: 5,
            8: 2, 9: 1, 10: 1, 11: 1, 12: 1, 13: 1, 14: 1, 15: 5,
            16: 5, 17: 4, 18: 4, 19: 3, 20: 3, 21: 5, 22: 5, 23: 5
        }
        
        # Remap classes
        class_mask = np.copy(label_img)
        for old_class, new_class in class_mapping.items():
            class_mask[label_img == old_class] = new_class
        
        output_mask_path = os.path.join(output_masks_dir, f"mask_{i:04d}.png")
        cv2.imwrite(output_mask_path, class_mask)
    
    print(f"\n✓ Dataset prepared!")
    print(f"  Images: {output_images_dir}")
    print(f"  Masks: {output_masks_dir}")
    print(f"  Total: {len(image_files)} samples")
    
    return True

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare Kaggle drone dataset")
    parser.add_argument("--input", default="data/kaggle_raw",
                        help="Input directory with raw Kaggle data")
    parser.add_argument("--output", default="data/real",
                        help="Output directory for organized data")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of images to process")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Preparing Kaggle Semantic Drone Dataset")
    print("=" * 60)
    
    if prepare_dataset(args.input, args.output, args.limit):
        print("\n✓ Ready to train!")
        print("\nRun: python train_fast.py --data data/real")
