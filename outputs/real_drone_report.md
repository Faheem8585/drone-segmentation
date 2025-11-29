# Real Drone Imagery Segmentation - Evaluation Report

## Dataset
- **Source**: Kaggle Semantic Drone Dataset
- **Total Images**: 300 real aerial drone images
- **Test Set**: 30 images
- **Architecture**: U-Net
- **Input Size**: 128×128
- **Training Epochs**: 5

## Performance Metrics

- **Pixel Accuracy**: 0.7648
- **Mean IoU (mIoU)**: 0.4788
- **F1 Score (Macro)**: 0.6222

## IoU per Class

- **Class 0**: 0.7692
- **Class 1**: 0.5603
- **Class 2**: 0.6708
- **Class 3**: 0.2245
- **Class 4**: 0.2824
- **Class 5**: 0.3657

## Confusion Matrix

```
[[275413  13481  13407  17819   9149   6579]
 [  7345  57570   1901   4525   1754   4265]
 [  3545   1825 116394  25163   2151   2506]
 [   183     97   1855  15879    111     69]
 [   223     95     38      7   7479    196]
 [ 10897   9883   4738   5027   5285  28506]]
```

## Sample Predictions on Real Drone Imagery

![Real Drone 0](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch0_img0.png)

![Real Drone 1](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch0_img1.png)

![Real Drone 2](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch0_img2.png)

![Real Drone 3](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch0_img3.png)

![Real Drone 4](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch1_img0.png)

![Real Drone 5](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch1_img1.png)

![Real Drone 6](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch1_img2.png)

![Real Drone 7](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch1_img3.png)

![Real Drone 8](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch2_img0.png)

![Real Drone 9](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch2_img1.png)

![Real Drone 10](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch2_img2.png)

![Real Drone 11](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch2_img3.png)

![Real Drone 12](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch3_img0.png)

![Real Drone 13](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch3_img1.png)

![Real Drone 14](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch3_img2.png)

![Real Drone 15](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch3_img3.png)

![Real Drone 16](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch4_img0.png)

![Real Drone 17](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch4_img1.png)

![Real Drone 18](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch4_img2.png)

![Real Drone 19](/Users/faheem/.gemini/antigravity/scratch/tf_object_detection/outputs/overlays_real/real_drone_batch4_img3.png)

