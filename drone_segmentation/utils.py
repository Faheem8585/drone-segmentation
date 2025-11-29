import os
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt



def visualize_overlay(image, mask, pred_mask=None, save_path=None):
    """
    Visualizes image, ground truth mask, and optional prediction.
    """
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 3 if pred_mask is not None else 2, 1)
    plt.imshow(image)
    plt.title("Image")
    plt.axis("off")
    
    plt.subplot(1, 3 if pred_mask is not None else 2, 2)
    plt.imshow(mask, cmap='jet', vmin=0, vmax=5) # Assuming ~5 classes
    plt.title("Ground Truth")
    plt.axis("off")
    
    if pred_mask is not None:
        plt.subplot(1, 3, 3)
        plt.imshow(pred_mask, cmap='jet', vmin=0, vmax=5)
        plt.title("Prediction")
        plt.axis("off")
        
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
