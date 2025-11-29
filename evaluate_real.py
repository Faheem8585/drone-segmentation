"""
Evaluate model on real drone data
"""
import torch
import numpy as np
import os
import cv2
from sklearn.metrics import confusion_matrix, f1_score
from drone_segmentation.model import UNet
from drone_segmentation.utils import visualize_overlay
from train_fast import get_fast_dataloaders

def calculate_metrics(y_true, y_pred, num_classes):
    """Calculates IoU, mIoU, Pixel Accuracy, and F1 Score."""
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    
    pixel_accuracy = np.trace(cm) / np.sum(cm)
    
    iou_per_class = []
    for i in range(num_classes):
        intersection = cm[i, i]
        union = np.sum(cm[i, :]) + np.sum(cm[:, i]) - intersection
        if union == 0:
            iou_per_class.append(float('nan'))
        else:
            iou_per_class.append(intersection / union)
            
    miou = np.nanmean(iou_per_class)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    return pixel_accuracy, miou, iou_per_class, f1, cm

def evaluate_model(model, test_loader, device, num_classes=6, output_dir="outputs"):
    model.eval()
    
    all_preds = []
    all_targets = []
    
    overlays_dir = os.path.join(output_dir, "overlays_real")
    os.makedirs(overlays_dir, exist_ok=True)
    
    print("Running inference on REAL drone test set...")
    
    with torch.no_grad():
        for i, (images, masks) in enumerate(test_loader):
            images = images.to(device)
            masks_np = masks.numpy()
            
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            
            all_preds.append(preds)
            all_targets.append(masks_np)
            
            # Save qualitative results
            if i < 5:  # Save more samples from real data
                for j in range(min(len(images), 4)):
                    img_np = images[j].cpu().permute(1, 2, 0).numpy()
                    # Denormalize
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    img_np = std * img_np + mean
                    img_np = np.clip(img_np, 0, 1)
                    
                    save_path = os.path.join(overlays_dir, f"real_drone_batch{i}_img{j}.png")
                    visualize_overlay(img_np, masks_np[j], preds[j], save_path=save_path)
                    print(f"  Saved: {save_path}")
                    
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    
    print("\n" + "="*60)
    print("REAL DRONE DATA EVALUATION RESULTS")
    print("="*60)
    
    pixel_acc, miou, iou_class, f1, cm = calculate_metrics(all_targets, all_preds, num_classes)
    
    print(f"\nPixel Accuracy: {pixel_acc:.4f}")
    print(f"Mean IoU (mIoU): {miou:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"\nIoU per class:")
    for idx, iou in enumerate(iou_class):
        print(f"  Class {idx}: {iou:.4f}")
    
    # Save report
    report_path = os.path.join(output_dir, "real_drone_report.md")
    with open(report_path, "w") as f:
        f.write("# Real Drone Imagery Segmentation - Evaluation Report\n\n")
        f.write("## Dataset\n")
        f.write("- **Source**: Kaggle Semantic Drone Dataset\n")
        f.write("- **Total Images**: 300 real aerial drone images\n")
        f.write("- **Test Set**: 30 images\n")
        f.write("- **Architecture**: U-Net\n")
        f.write("- **Input Size**: 128×128\n")
        f.write("- **Training Epochs**: 5\n\n")
        f.write("## Performance Metrics\n\n")
        f.write(f"- **Pixel Accuracy**: {pixel_acc:.4f}\n")
        f.write(f"- **Mean IoU (mIoU)**: {miou:.4f}\n")
        f.write(f"- **F1 Score (Macro)**: {f1:.4f}\n\n")
        f.write("## IoU per Class\n\n")
        for idx, iou in enumerate(iou_class):
            f.write(f"- **Class {idx}**: {iou:.4f}\n")
        f.write("\n## Confusion Matrix\n\n")
        f.write("```\n")
        f.write(str(cm))
        f.write("\n```\n\n")
        f.write("## Sample Predictions on Real Drone Imagery\n\n")
        
        # Add image links
        for i in range(5):
            for j in range(4):
                img_name = f"real_drone_batch{i}_img{j}.png"
                img_path = os.path.join(overlays_dir, img_name)
                if os.path.exists(img_path):
                    abs_path = os.path.abspath(img_path)
                    f.write(f"![Real Drone {i*4+j}]({abs_path})\n\n")
        
    print(f"\n✓ Report saved to: {report_path}")
    print(f"✓ Overlays saved to: {overlays_dir}")
    return pixel_acc, miou, f1

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate on Real Drone Data")
    parser.add_argument("--data", default="data/real", help="Data directory")
    args = parser.parse_args()
    
    print("="*60)
    print("Evaluating on REAL Drone Imagery from Kaggle")
    print("="*60)
    
    BATCH_SIZE = 4
    NUM_CLASSES = 6
    DEVICE = torch.device("cpu")
    
    _, _, test_loader = get_fast_dataloaders(args.data, batch_size=BATCH_SIZE)
    
    model = UNet(n_channels=3, n_classes=NUM_CLASSES).to(DEVICE)
    model_path = "outputs/best_model_fast.pth"
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"✓ Loaded model from {model_path}\n")
    else:
        print(f"✗ Error: Model not found at {model_path}")
        exit(1)
        
    evaluate_model(model, test_loader, DEVICE, num_classes=NUM_CLASSES)
    
    print("\n" + "="*60)
    print("✓ Evaluation Complete!")
    print("="*60)
    print("\nCheck:")
    print("  - outputs/real_drone_report.md")
    print("  - outputs/overlays_real/")
