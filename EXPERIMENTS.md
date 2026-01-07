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


## Experiment: ResNet9 on CIFAR-10 (CPU / WSL)

**Date:** 2026-01-05  
**Project:** `resnet9-cifar10`  
**Environment:** WSL, CPU-only, PyTorch

### Goal
- Move beyond SmallCNN baseline
- Understand residual connections and downsampling in practice
- Build training intuition for ResNet-style architectures
- Refactor code into a maintainable project structure

---

### Model
- CIFAR-style **ResNet9**
- 3×3 convolution stem (stride=1, no max-pooling)
- Residual blocks with shortcut connections
- Downsampling via stride=2 at stage boundaries
- Global average pooling + linear classifier

---

### Training Setup
- Dataset: CIFAR-10
- Data augmentation:
  - RandomCrop(32, padding=4)
  - RandomHorizontalFlip
- Optimizer: SGD
- Learning rate: **0.1**
- Momentum: 0.9
- Weight decay: 5e-4
- Batch size: 128
- Epochs: 50
- Scheduler: CosineAnnealingLR (T_max = epochs)

---

### Results
- Best test accuracy: **~76%**
- Best checkpoint saved automatically based on validation accuracy
- Typical overfitting observed:
  - Training accuracy continues to increase
  - Validation accuracy peaks early and then degrades

---

### Key Observations
- Residual addition requires strict shape alignment between main branch and shortcut
- Downsampling is a structural design choice, not an error-handling mechanism
- ResNet-style models with BatchNorm require significantly larger learning rates than SmallCNN
- Very small learning rates (e.g. 1e-4) lead to stalled training
- Saving the best checkpoint is more reliable than using the final epoch

---

### Engineering Notes
- Refactored project into `main.py`, `train.py`, and `model.py`
- Avoided circular imports by passing model/optimizer/scheduler as function arguments
- Resolved dataset mismatch issue caused by leftover Fashion-MNIST code
- Verified data shape consistency before training (`[B, 3, 32, 32]`)

---

### Next Steps
- Compare ResNet9 vs ResNet14 under identical settings
- Experiment with stronger data augmentation
- Improve generalization via regularization or training schedule tuning



## Experiment: ResNet9 on CIFAR-10 (WSL / Linux)

**Date**: 2026-01-07
**Goal**: Solidify the ResNet project and complete a clean, reproducible training loop (train/val/test separation + early stopping) under Linux/WSL.

---

### Environment

* OS: WSL (Linux)
* Python: >= 3.9
* Framework: PyTorch
* Execution: `python main.py`

---

### Dataset

* Dataset: CIFAR-10
* Train/Val split: 80% / 20%
* Split method: `torch.utils.data.random_split`
* Seed: `SEED = 42`
* Test set: official CIFAR-10 test split (no leakage)

---

### Model

* Architecture: ResNet9 (CIFAR-style)
* Base width: 16
* Stem: 3x3 Conv, stride=1, no maxpool
* Head: Global Average Pooling + Linear

---

### Training Setup

* Batch size: 128
* Learning rate: 1e-2
* Optimizer: SGD / Adam (as configured)
* Loss: CrossEntropyLoss
* Epochs (max): 10
* Early stopping:

  * Monitor: `val_loss`
  * Patience: 3

---

### Training Behavior

* Best validation epoch: 5 (0-based index)
* Overfitting signal observed after epoch ~6–7
* Early stopping triggered at epoch 9

---

### Final Results

* Final Test Loss: **0.7551**
* Final Test Accuracy: **0.7356**

> Note: Test set evaluated **once**, after loading best model checkpoint.

---

### Notes

* train / val / test fully separated
* Validation currently uses training transforms (known limitation, accepted)
* Result considered stable and acceptable for baseline
* This experiment serves as the **baseline engineering template** for future CNN projects

