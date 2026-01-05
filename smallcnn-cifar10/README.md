# CIFAR10 CNN Training Summary

## 1. Task
Image classification on CIFAR-10 using a custom CNN trained from scratch.

## 2. Model Architecture
- Conv2d(3 → 32, kernel=3, padding=1)
- BatchNorm2d(32)
- ReLU
- MaxPool2d(2)

- Conv2d(32 → 64, kernel=3, padding=1)
- BatchNorm2d(64)
- ReLU
- MaxPool2d(2)

- Conv2d(64 → 128, kernel=3, padding=1)
- BatchNorm2d(128)
- ReLU
- MaxPool2d(2)

- AdaptiveAvgPool2d(1)
- Linear(128 → 10)

## 3. Data Processing
### Train Transforms
- RandomCrop(32, padding=4)
- RandomHorizontalFlip
- ToTensor
- Normalize(mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616))

### Test Transforms
- ToTensor
- Normalize(mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616))

## 4. Training Setup
- Loss: CrossEntropyLoss
- Optimizer: SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)
- Scheduler: (optional / planned) CosineAnnealingLR
- Batch size: 64
- Epochs: 10
- Seed: fixed for reproducibility

## 5. Results
Best test accuracy: **73.26%**

Training behavior:
- Training accuracy lower than test accuracy due to data augmentation
- Validation accuracy steadily increased without overfitting
- Loss curves smooth and stable

## 6. Key Improvements During Debugging
1. Fixed optimizer configuration (SGD + momentum + weight decay)
2. Added Batch Normalization after each convolution
3. Corrected normalization statistics
4. Introduced standard CNN data augmentation

## 7. Conclusion
This experiment demonstrates a complete and healthy CNN training pipeline on CIFAR-10.
The model converges stably and reaches reasonable performance for a shallow CNN.
Further improvements can be achieved by deeper architectures (e.g., ResNet) or longer training.

- See `EXPERIMENTS.md` for training logs and results.
