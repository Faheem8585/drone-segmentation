"""
Fast training script optimized for CPU with smaller images
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
from drone_segmentation.model import UNet
from drone_segmentation.data import get_dataloaders

# Patch the data.py to use smaller images
import drone_segmentation.data as data_module
import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_fast_dataloaders(data_dir, batch_size=4, val_size=0.1, test_size=0.1):
    """Fast dataloader with 128x128 images."""
    from glob import glob
    from sklearn.model_selection import train_test_split
    from drone_segmentation.data import DroneSubset
    from torch.utils.data import DataLoader
    
    images_dir = os.path.join(data_dir, "images")
    masks_dir = os.path.join(data_dir, "masks")
    
    all_images = sorted(glob(os.path.join(images_dir, "*.jpg")))
    
    train_val_imgs, test_imgs = train_test_split(all_images, test_size=test_size, random_state=42)
    train_imgs, val_imgs = train_test_split(train_val_imgs, test_size=val_size/(1-test_size), random_state=42)
    
    print(f"Data Split: Train={len(train_imgs)}, Val={len(val_imgs)}, Test={len(test_imgs)}")
    
    # Enhanced augmentations for better generalization
    train_transform = A.Compose([
        A.Resize(128, 128),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    val_test_transform = A.Compose([
        A.Resize(128, 128),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    train_ds = DroneSubset(train_imgs, masks_dir, transform=train_transform)
    val_ds = DroneSubset(val_imgs, masks_dir, transform=val_test_transform)
    test_ds = DroneSubset(test_imgs, masks_dir, transform=val_test_transform)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fast Training for Drone Segmentation")
    parser.add_argument("--data", default="data/raw", help="Data directory")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    args = parser.parse_args()
    
    print(f"Fast Training Mode - 128x128 images, {args.epochs} epochs")
    print(f"Using data from: {args.data}")
    
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.epochs
    LEARNING_RATE = 1e-4
    NUM_CLASSES = 6
    DEVICE = torch.device("cpu")
    
    print(f"Using device: {DEVICE}")
    
    # Data
    root_dir = args.data
    train_loader, val_loader, test_loader = get_fast_dataloaders(root_dir, batch_size=BATCH_SIZE)
    
    # Model
    model = UNet(n_channels=3, n_classes=NUM_CLASSES).to(DEVICE)
    
    # Class weights to handle imbalance
    # Based on inverse frequency: rare classes get higher weights
    # Current distribution: Roads 67%, Vegetation 22%, Background 8%, Buildings 2%, Cars 0.2%
    class_weights = torch.tensor([
        1.0,   # Class 0: Roads (67%) - baseline
        3.0,   # Class 1: Buildings (2%) - boost
        1.5,   # Class 2: Vegetation (22%) - slight boost
        15.0,  # Class 3: Trees (rare) - high boost
        50.0,  # Class 4: Cars (0.2%) - very high boost
        2.0    # Class 5: Background (8%) - moderate boost
    ], dtype=torch.float32).to(DEVICE)
    
    # Loss and Optimizer with weighted loss
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    
    # Training loop with early stopping
    os.makedirs("outputs", exist_ok=True)
    best_loss = float('inf')
    patience = 7
    patience_counter = 0
    
    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
        print('-' * 40)
        
        # Training
        model.train()
        train_loss = 0.0
        for i, (inputs, masks) in enumerate(train_loader):
            inputs = inputs.to(DEVICE)
            masks = masks.to(DEVICE).long()
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if i % 10 == 0:
                print(f"  Batch {i}/{len(train_loader)} - Loss: {loss.item():.4f}")
        
        train_loss /= len(train_loader)
        print(f"Train Loss: {train_loss:.4f}")
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, masks in val_loader:
                inputs = inputs.to(DEVICE)
                masks = masks.to(DEVICE).long()
                
                outputs = model(inputs)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        print(f"Val Loss: {val_loss:.4f}")
        
        scheduler.step()
        
        # Save best model and check early stopping
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "outputs/best_model_fast.pth")
            print("  → Saved best model")
        else:
            patience_counter += 1
            print(f"  → No improvement ({patience_counter}/{patience})")
            
        # Early stopping
        if patience_counter >= patience:
            print(f"\n⚠ Early stopping triggered after {epoch+1} epochs")
            break
    
    print("\n" + "="*40)
    print("Training Complete!")
    print(f"Best Validation Loss: {best_loss:.4f}")
    print(f"Total Epochs: {epoch+1}")
    print("Model saved to: outputs/best_model_fast.pth")
