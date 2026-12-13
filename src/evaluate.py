"""Evaluate the trained model on the test split.

Outputs (in assets/):
    metrics.json            accuracy, macro F1, per-class report, misclassified files
    confusion_matrix.png
    gradcam_samples.png     one test crop per class with Grad-CAM overlay
    samples/                one test crop per class (used by the Streamlit demo)

Usage:
    python src/evaluate.py
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets

from gradcam import gradcam_overlay
from train import build_model, get_transforms


def load_model(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"]


def plot_confusion(cm: np.ndarray, classes, path: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="models/best.pt")
    ap.add_argument("--assets", default="assets")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(Path(args.ckpt), device)
    tf = get_transforms(train=False)

    ds = datasets.ImageFolder(Path(args.data) / args.split, tf)
    assert ds.classes == classes, f"Class mismatch: {ds.classes} vs {classes}"
    dl = DataLoader(ds, batch_size=64, shuffle=False)

    preds, labels = [], []
    with torch.no_grad():
        for x, y in dl:
            preds.append(model(x.to(device)).argmax(1).cpu())
            labels.append(y)
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    report = classification_report(labels, preds, target_names=classes, digits=4, output_dict=True)
    cm = confusion_matrix(labels, preds)
    wrong = [
        {"file": Path(ds.samples[i][0]).name, "true": classes[labels[i]], "pred": classes[preds[i]]}
        for i in np.where(preds != labels)[0]
    ]

    assets = Path(args.assets)
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "metrics.json").write_text(json.dumps(
        {"split": args.split, "n": int(len(labels)), "accuracy": acc, "macro_f1": f1,
         "per_class": {c: report[c] for c in classes}, "misclassified": wrong}, indent=2))
    plot_confusion(cm, classes, assets / "confusion_matrix.png")

    # One correctly classified sample per class: copy for the demo + Grad-CAM grid
    samples_dir = assets / "samples"
    samples_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, len(classes), figsize=(2.4 * len(classes), 5))
    axes = np.atleast_2d(axes).reshape(2, len(classes))
    for ci, cls in enumerate(classes):
        idx = next((i for i, (_, y) in enumerate(ds.samples) if y == ci and preds[i] == ci), None)
        if idx is None:
            idx = next(i for i, (_, y) in enumerate(ds.samples) if y == ci)
        src = Path(ds.samples[idx][0])
        shutil.copy(src, samples_dir / f"{cls}.jpg")

        img = Image.open(src).convert("RGB")
        rgb = np.asarray(img, dtype=np.float32) / 255.0
        overlay = gradcam_overlay(model, tf(img).unsqueeze(0).to(device), rgb, int(preds[idx]))
        axes[0, ci].imshow(img)
        axes[0, ci].set_title(cls, fontsize=9)
        axes[1, ci].imshow(overlay)
        axes[1, ci].set_title(f"pred: {classes[preds[idx]]}", fontsize=8)
        for ax in axes[:, ci]:
            ax.axis("off")
    fig.suptitle("Grad-CAM: where the model looks")
    fig.tight_layout()
    fig.savefig(assets / "gradcam_samples.png", dpi=150)
    plt.close(fig)

    print(f"{args.split} set: n={len(labels)} | accuracy={acc:.4f} | macro F1={f1:.4f}")
    print(classification_report(labels, preds, target_names=classes, digits=4))
    print(f"Misclassified: {len(wrong)}")
    for w in wrong:
        print(f"  {w['file']}: true={w['true']} pred={w['pred']}")
    print(f"\nSaved results to {assets}/")


if __name__ == "__main__":
    main()
