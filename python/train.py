import os
import sys
import json
import multiprocessing

multiprocessing.set_start_method("fork", force=True)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA_DIR = "dataset"
MODEL_OUT = "models/model.onnx"
PLOT_OUT = "models/training_curves.png"
BEST_PT = "models/best.pt"
IMG_SIZE = 224
BATCH = 32
EPOCHS = 20
LR = 1e-3
NUM_WORKERS = 0
CLASSES = ["mask", "no_mask"]


class SmallCNN(nn.Module):
    def __init__(self, n_classes=2):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2))
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2))
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2))
        self.gap  = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.5)
        self.fc   = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x).flatten(1)
        x = self.drop(x)
        return self.fc(x)


def check_dataset():
    for split in ("train", "val"):
        for cls in CLASSES:
            p = os.path.join(DATA_DIR, split, cls)
            if not os.path.isdir(p):
                sys.exit(f"!!! cant find data in dataset direcotry!!")
            n = len([f for f in os.listdir(p)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            print(f"  {split}/{cls}: {n} images")
            if n == 0:
                sys.exit(f"!!! no images in {p}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    check_dataset()

    train_tf = transforms.Compose([
        transforms.RandomRotation(15),                                 
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1),
                                scale=(0.9, 1.1)),                     
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),          
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),                   
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), train_tf)
    val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"),   val_tf)

    if train_ds.classes != CLASSES:
        sys.exit(f"!!! {train_ds.classes} != {CLASSES}.\n")

    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                          num_workers=NUM_WORKERS)
    val_ld   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False,
                          num_workers=NUM_WORKERS)

    print(f"train: {len(train_ds)}, val: {len(val_ds)}")

    model = SmallCNN(len(CLASSES)).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=LR)
    crit  = nn.CrossEntropyLoss()

    def evaluate():
        model.eval()
        correct = total = 0
        
		with torch.no_grad():
            for xb, yb in val_ld:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(1)
                correct += (pred == yb).sum().item()
                total   += yb.numel()
        
		return correct / max(total, 1)

    hist = {"train_loss": [], "train_acc": [], "val_acc": []}
    best_acc = 0.0

    for ep in range(1, EPOCHS + 1):
        model.train()
        run_loss = correct = total = 0
        for xb, yb in train_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out  = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            run_loss += loss.item() * yb.size(0)
            correct  += (out.argmax(1) == yb).sum().item()
            total    += yb.size(0)

        tr_loss = run_loss / total
        tr_acc  = correct / total
        va_acc  = evaluate()

        hist["train_loss"].append(tr_loss)
        hist["train_acc"].append(tr_acc)
        hist["val_acc"].append(va_acc)

        print(f"ep {ep:02d} | loss={tr_loss:.4f} | "
              f"tr_acc={tr_acc:.3f} | val_acc={va_acc:.3f}")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), BEST_PT)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    
	ax[0].plot(hist["train_loss"], marker="o")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].grid(True)
    ax[1].plot(hist["train_acc"], marker="o", label="train")
    ax[1].plot(hist["val_acc"],   marker="o", label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch")
    ax[1].legend(); ax[1].grid(True)
    
	plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=120)
    print(f"train img: {PLOT_OUT}")

    print(f"best val_acc={best_acc:.3f}")

    model.load_state_dict(torch.load(BEST_PT, map_location=device))
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(device)

    torch.onnx.export(
        model, dummy, MODEL_OUT,
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        dynamic_axes={"input": {0: "batch"}},
        do_constant_folding=True,
    )

    with open("models/meta.json", "w") as f:
        json.dump({
            "img_size": IMG_SIZE,
            "classes": CLASSES,
            "mean": [0.485, 0.456, 0.406],
            "std":  [0.229, 0.224, 0.225],
            "val_accuracy": round(best_acc, 4),
        }, f, indent=2)

    print(f"OK. model: {MODEL_OUT}")
    print(f"OK. data: models/meta.json")

if __name__ == "__main__":
    main()
