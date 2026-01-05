# main.py
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from train import train_epoch, test_epoch

from model import resnet9

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )
    ])

    train_set = datasets.CIFAR10(
        "./data", train=True, download=True, transform=train_tf
    )
    test_set = datasets.CIFAR10(
        "./data", train=False, download=True, transform=test_tf
    )

    train_load = DataLoader(
            train_set,
            batch_size=128,
            shuffle=True,
            num_workers=2,
            persistent_workers=True,
            prefetch_factor=2
        )
    test_load = DataLoader(
            test_set,
            batch_size=128,
            shuffle=False,
            num_workers=2,
            persistent_workers=True,
            prefetch_factor=2
        )
    # Model
    model = resnet9(num_classes=10, base_width=16).to(device)
    model.conv1 = nn.Conv2d(in_channels=3,out_channels=64,kernel_size=3,stride=1, padding=1,bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features,10)
    EPOCHS = 50
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,T_max=EPOCHS
    )

    # Train
    epochs = 10
    best_acc = 0.0

    for ep in range(epochs):
        tr_loss, tr_acc = train_epoch(
            train_load, model, loss_fn, optimizer, scheduler, device
        )
        te_loss, te_acc = test_epoch(
            test_load, model, loss_fn, device
        )

        print(
            f"Epoch {ep+1}/{epochs} | "
            f"train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"test_loss={te_loss:.4f} acc={te_acc:.4f}"
        )

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(model.state_dict(), f"best_model_{ep}.pt")
            print(f"  ✓ Saved best model (acc={best_acc:.4f})")


if __name__ == "__main__":
    main()
