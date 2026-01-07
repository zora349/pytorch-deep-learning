# main.py
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from train import train_epoch, val_epoch, evaluate
import config
from model import resnet9
import random
import numpy as np

def main():
    device = config.DEVICE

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
        #"./data", train=True, download=True, transform=train_tf
        "/mnt/d/CIFAR-10/", train=True, download=True, transform=train_tf
    )
    SEED = config.SEED

    n = len(train_set)
    n_val = int(n * config.VAL_RATIO)
    n_train = n - n_val
    train_set,val_set = torch.utils.data.random_split(
        train_set,
        [n_train,n_val],
        generator = torch.Generator().manual_seed(SEED)
    )


    test_set = datasets.CIFAR10(
        #"./data", train=False, download=True, transform=test_tf
        "/mnt/d/CIFAR-10/", train=False, download=True, transform=test_tf
    )

    train_load = DataLoader(
            train_set,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            persistent_workers=True,
            prefetch_factor=2
        )

    val_load = DataLoader(
            val_set,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            persistent_workers=True,
            prefetch_factor=2
        )

    test_load = DataLoader(
            test_set,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            persistent_workers=True,
            prefetch_factor=2
        )
    # Model
    model = resnet9(num_classes=config.NUM_CLASSES, base_width=config.BASE_WIDTH).to(device)
    model.conv1 = nn.Conv2d(in_channels=3,out_channels=64,kernel_size=3,stride=1, padding=1,bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features,10)
    EPOCHS = config.EPOCHS
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=config.LR, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,T_max=EPOCHS
    )

    # Train
    epochs = config.EP
    best_val_loss = float("inf")
    best_epoch = -1
    patience = config.PATIENCE
    no_improve_epochs = 0

    for ep in range(epochs):
        tr_loss, tr_acc = train_epoch(
                train_load, model, loss_fn, optimizer, scheduler, device
        )
        val_loss, val_acc = val_epoch(
                val_load, model, loss_fn, device
        )

        print(
            f"Epoch {ep+1}/{epochs} | "
            f"train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            torch.save(model.state_dict(), "best_model.pt")
            print(f"  ✅ New best! Saved at epoch {best_epoch}")
        else:
            no_improve_epochs += 1
            print(f"  ⏳ No improvement ({no_improve_epochs}/{patience})")

        if no_improve_epochs >= patience:
            print(
                f"🛑 Early stopping triggered. "
                f"Best epoch was {best_epoch + 1}."
            )
            break

    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    model.eval()
    test_loss, test_acc = evaluate(model, test_load,device)
    print(f"FINAL TEST: loss={test_loss:.4f} acc={test_acc:.4f}")



if __name__ == "__main__":
    main()
