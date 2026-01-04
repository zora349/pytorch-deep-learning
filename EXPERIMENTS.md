# Experiments Log

## 2026-01-04 — CIFAR-10 SmallCNN Baseline (from scratch)

### Goal
Build a clean, reproducible CIFAR-10 training pipeline in PyTorch and improve performance via
optimizer tuning, BatchNorm, normalization, and data augmentation.

### Model: SmallCNN
Conv3-stage CNN with BatchNorm and MaxPool:
- Conv(3→32, 3×3, pad=1) + BN + ReLU + MaxPool(2)
- Conv(32→64, 3×3, pad=1) + BN + ReLU + MaxPool(2)
- Conv(64→128, 3×3, pad=1) + BN + ReLU + MaxPool(2)
Head:
- AdaptiveAvgPool2d(1) → flatten → Linear(128→10)

### Data
- Dataset: CIFAR-10 (32×32 RGB)
- Train transforms:
  - RandomCrop(32, padding=4)
  - RandomHorizontalFlip()
  - ToTensor()
  - Normalize(mean=(0.4914, 0.4822, 0.4465),
             std=(0.2470, 0.2435, 0.2616))
- Test transforms:
  - ToTensor()
  - Normalize(mean=(0.4914, 0.4822, 0.4465),
             std=(0.2470, 0.2435, 0.2616))

### Training Setup
- Loss: CrossEntropyLoss
- Optimizer: SGD(momentum=0.9, weight_decay=5e-4)
- Epochs: 10
- Best test acc: 0.7326 (73.26%)

### Notes / Debugging Highlights
1. Correct optimizer settings (SGD + momentum + weight decay) significantly improved convergence
2. Adding BatchNorm after each Conv improved stability and performance
3. Proper CIFAR-10 normalization and standard augmentation improved generalization

### Next
- Train ResNet18 (CIFAR10-adapted conv1/maxpool) with a scheduler and longer training (e.g., 100 epochs)

