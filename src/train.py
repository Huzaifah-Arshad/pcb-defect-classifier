"""Fine-tune MobileNetV3-Small on cropped PCB defects.

Usage:
    python src/train.py                      # defaults: 15 epochs, head-only for first 3
    python src/train.py --epochs 20 --batch 64
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import torchvision.transforms.functional as TF

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class RandomRot90:
    """Rotate by 0/90/180/270 degrees (class, not lambda, so it pickles on Windows)."""

    def __call__(self, img):
        return TF.rotate(img, random.choice([0, 90, 180, 270]))


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRot90(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool):
    for p in model.features.parameters():
        p.requires_grad = trainable


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def make_optimizer(model, lr, epochs):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    return opt, sched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="models")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--freeze-epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-full", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    data = Path(args.data)
    train_ds = datasets.ImageFolder(data / "train", get_transforms(True))
    val_ds = datasets.ImageFolder(data / "val", get_transforms(False))
    classes = train_ds.classes
    print(f"Classes: {classes} | train {len(train_ds)} | val {len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = build_model(len(classes), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Phase 1: train classifier head only
    set_backbone_trainable(model, False)
    optimizer, scheduler = make_optimizer(model, args.lr_head, args.freeze_epochs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_acc, history = 0.0, []

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            # Phase 2: unfreeze everything, lower LR
            set_backbone_trainable(model, True)
            optimizer, scheduler = make_optimizer(model, args.lr_full, args.epochs - args.freeze_epochs)
            print("Backbone unfrozen")

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, criterion, device)
        scheduler.step()

        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        flag = ""
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "arch": "mobilenet_v3_small", "img_size": 224}, out / "best.pt")
            flag = "  * saved"
        print(f"Epoch {epoch:2d}/{args.epochs} | train {tr_loss:.3f}/{tr_acc:.3f} | "
              f"val {va_loss:.3f}/{va_acc:.3f} | {time.time() - t0:.0f}s{flag}")

    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"\nBest val acc: {best_acc:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
