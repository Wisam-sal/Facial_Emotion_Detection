# Vision Transformer for Emotion Detection
## Transfer Learning Approach with Live Webcam Interface
---
This project implements **transfer learning** using a pre-trained **Vision Transformer (ViT)** model for real-time emotion detection. 
The model classifies facial expressions into multiple emotion categories and includes a live webcam interface for real-time inference.
---
## Dataset

### Dataset Information
- **Source**: (https://www.kaggle.com/datasets/fahadullaha/facial-emotion-recognition-dataset)
### Dataset Distribution
![Dataset Distribution](assets/class_dist.png)
---
### Swin Tiny Vision Transformer Architecture

![Swin Tiny Vision Transformer](assets/swin_architecture.png)

### Transfer Learning Strategy

1. **Phase 1 (Epochs 1-10)**: Freeze ViT backbone
   - Train only classification head
   - High learning rate: 1e-3
   
2. **Phase 2 (Epochs 11-30)**: Unfreeze top layers
   - Fine-tune last 4 transformer blocks
   - Reduced learning rate: 1e-4
---
## Results & Analysis
### Phase 1 training
![Training Curves 1](assets/step_1_training.png)

### Phase 2 training
![Training Curves 2](assets/step_2_training.png)

---
### Confusion Matrix

![Confusion Matrix](assets/confusion_matrix.png)
<!-- 
Save your confusion matrix:
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.savefig('assets/confusion_matrix.png', dpi=300, bbox_inches='tight')
-->
---
### Model Performance Metrics
![Overall Metrics Comparison](assets/overall_metrics.png)
![Per Class Accuracy](assets/per_class_acc.png)

```
Most Confused Class Pairs:
===========================
True: 'angry'    → Predicted: 'fear'    |  Confused 93  times
True: 'disgust'  → Predicted: 'neutral' |  Confused 23  times
True: 'fear'     → Predicted: 'sad'     |  Confused 102 times
True: 'happy'    → Predicted: 'neutral' |  Confused 110 times
True: 'neutral'  → Predicted: 'sad'     |  Confused 165 times
True: 'sad'      → Predicted: 'neutral' |  Confused 169 times
True: 'surprise' → Predicted: 'fear'    |  Confused 76  times
```

---

## Live Webcam Inference

### Notebook 2: `InferenceWebCam.ipynb`

This interactive notebook provides a real-time emotion detection interface using your webcam.
---