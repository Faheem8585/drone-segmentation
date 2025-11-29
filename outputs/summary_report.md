# Drone Segmentation Evaluation Report

## Model Configuration
- **Architecture**: U-Net
- **Input Size**: 128×128
- **Training Epochs**: 2
- **Device**: CPU
- **Dataset**: 300 synthetic drone images

## Evaluation Metrics

- **Pixel Accuracy**: 0.8962
- **Mean IoU (mIoU)**: 0.2277
- **F1 Score (Macro)**: 0.2779

## IoU per Class

- **Class 0**: 0.9882
- **Class 1**: 0.0667
- **Class 2**: 0.1870
- **Class 3**: 0.0369
- **Class 4**: 0.0052
- **Class 5**: 0.0820

## Confusion Matrix

```
[[428154    222   1161    128    156     22]
 [   549    933   7995    597     63    316]
 [   731    704   9527    837     59   1188]
 [   569    900   7450    487     73    563]
 [   768   1075  11530    830     79    519]
 [   788    624   9775    765     75   1308]]
```

## Sample Predictions

Sample overlay visualizations showing input image, ground truth mask, and predicted mask:

![Test 0](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch0_img0.png)

![Test 1](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch0_img1.png)

![Test 2](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch0_img2.png)

![Test 3](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch0_img3.png)

![Test 4](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch1_img0.png)

![Test 5](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch1_img1.png)

![Test 6](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch1_img2.png)

![Test 7](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch1_img3.png)

![Test 8](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch2_img0.png)

![Test 9](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch2_img1.png)

![Test 10](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch2_img2.png)

![Test 11](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays/test_batch2_img3.png)

