# ResNet9 on CIFAR-10 (PyTorch)

This project implements and trains a lightweight **ResNet9** model on the CIFAR-10 dataset using PyTorch.  
The focus is on **understanding residual connections, downsampling behavior, and training dynamics**, rather than chasing maximum accuracy.

The model is trained on **CPU (WSL environment)** with a clean and reproducible training pipeline.

---

## 1. Motivation

After building a SmallCNN baseline, this experiment explores a **residual network** to understand:

- Why residual connections require shape alignment
- How downsampling interacts with shortcut connections
- Why ResNet-style models require larger learning rates
- How training dynamics differ from shallow CNNs

Due to CPU/WSL constraints, **ResNet9** is chosen instead of ResNet18.

---

## 2. Model Architecture

- **CIFAR-style ResNet9**
- 3×3 convolution stem (stride=1, no max-pooling)
- Residual blocks with shortcut connections
- Downsampling via stride=2 at stage boundaries
- Global average pooling + linear classifier

Key design choice:
- Downsampling is applied only when spatial size or channel count changes, ensuring valid residual addition.

---

## 3. Training Setup

### Dataset
- CIFAR-10
- Standard normalization
- Basic data augmentation:
  - RandomCrop(32, padding=4)
  - RandomHorizontalFlip

### Optimization
```text
Optimizer: SGD
Learning rate: 0.05
Momentum: 0.9
Weight decay: 5e-4
Batch size: 128
Epochs: 10

A relatively large learning rate is required due to:

Residual connections

Extensive use of Batch Normalization

Small learning rates (e.g. 1e-4) lead to very slow or stalled learning.

4. Results

Best test accuracy: ~76%

Best model is saved automatically based on validation accuracy

Observed training behavior:

Early epochs show strong generalization improvement

Later epochs exhibit typical overfitting:

Training accuracy continues to rise

Validation accuracy plateaus or decreases

Best checkpoint is selected rather than the final epoch

5. Key Observations

Residual addition requires strict shape alignment

Downsampling is a structural necessity, not an error-handling mechanism

ResNet models are significantly more sensitive to learning rate than shallow CNNs

Batch Normalization enables stable training with large learning rates

Overfitting is expected and manageable via checkpoint selection
