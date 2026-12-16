"""
VisionDraw FINAL 50-class mixed training.
Combines:
  1) Existing 250k synthetic grayscale dataset (50 classes)
  2) FlatShapeNet train/val/test images for the 8 matching labels

Run from project root:
    python train_visiondraw_final_50.py

The original 50-class checkpoint and 8-class checkpoint are NOT overwritten.
"""

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


ROOT = Path(__file__).resolve().parent
SYNTH_DIR = ROOT / "datasets" / "geometric_shapes"
FLAT_DIR = ROOT / "datasets" / "FlatShapeNet" / "dataset"
MODEL_DIR = ROOT / "models"

IMAGE_SIZE = 64
BATCH_SIZE = 256
EPOCHS = 20
LEARNING_RATE = 0.0005
PATIENCE = 5
WORKERS = 0  # reliable on Windows

BEST_PATH = MODEL_DIR / "visiondraw_geometric_50_mixed_best.pt"
REPORT_PATH = MODEL_DIR / "visiondraw_geometric_50_mixed_test_report.txt"
CM_PATH = MODEL_DIR / "visiondraw_geometric_50_mixed_confusion_matrix.csv"

FLAT_CLASSES = [
    "circle", "kite", "parallelogram", "rectangle",
    "rhombus", "square", "trapezoid", "triangle"
]


class GeometricCNN(nn.Module):
    # Architecture intentionally matches train_geometric_model.py
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class SyntheticDataset(Dataset):
    def __init__(self, images_path, labels_path, indices, augment=False):
        self.images = np.load(images_path, mmap_mode="r")
        self.labels = np.load(labels_path, mmap_mode="r")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = augment
        self.aug = transforms.RandomAffine(
            degrees=10, translate=(0.06, 0.06), scale=(0.90, 1.10)
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        arr = np.array(self.images[idx], dtype=np.uint8, copy=True)
        img = Image.fromarray(arr, mode="L")
        if self.augment:
            img = self.aug(img)
        tensor = transforms.ToTensor()(img)
        tensor = (tensor - 0.5) / 0.5
        return tensor, int(self.labels[idx])


class FlatShapeDataset(Dataset):
    def __init__(self, split, class_to_idx, augment=False):
        self.samples = []
        split_dir = FLAT_DIR / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing FlatShapeNet split: {split_dir}")

        for folder in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            class_name = folder.name.lower()
            if class_name not in class_to_idx:
                raise ValueError(f"FlatShapeNet class not found in 50-class map: {class_name}")
            label = class_to_idx[class_name]
            for path in folder.iterdir():
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((path, label))

        self.augment = augment
        self.aug = transforms.RandomAffine(
            degrees=10, translate=(0.06, 0.06), scale=(0.90, 1.10)
        )
        self.resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        # FlatShapeNet is colored drawing on a white background.
        # Convert to grayscale and invert to match VisionDraw's white-on-black convention.
        with Image.open(path) as source:
            img = source.convert("RGB").convert("L")
            img = ImageOps.invert(img)
            img = self.resize(img)
            if self.augment:
                img = self.aug(img)

            # Remove faint background noise while preserving antialiased strokes.
            arr = np.array(img, dtype=np.uint8, copy=True)
            arr[arr < 18] = 0
            img = Image.fromarray(arr, mode="L")

        tensor = transforms.ToTensor()(img)
        tensor = (tensor - 0.5) / 0.5
        return tensor, label


def make_loader(dataset, shuffle):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


def run_epoch(model, loader, criterion, optimizer, scaler, device, training, amp):
    model.train(training)
    total_loss = total_correct = total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type="cuda" if device.type == "cuda" else "cpu",
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=amp,
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        n = labels.size(0)
        total_loss += loss.item() * n
        total_correct += (logits.argmax(1) == labels).sum().item()
        total += n

    return total_loss / total, total_correct / total


@torch.inference_mode()
def predict_all(model, loader, device, amp):
    model.eval()
    ys, preds = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda" if device.type == "cuda" else "cpu",
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=amp,
        ):
            logits = model(images)
        preds.extend(logits.argmax(1).cpu().tolist())
        ys.extend(labels.tolist())
    return np.asarray(ys), np.asarray(preds)


def main():
    start = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for p in (
        SYNTH_DIR / "images.npy",
        SYNTH_DIR / "labels.npy",
        SYNTH_DIR / "metadata.json",
        SYNTH_DIR / "classes.json",
        FLAT_DIR / "train",
        FLAT_DIR / "val",
        FLAT_DIR / "test",
    ):
        if not p.exists():
            raise FileNotFoundError(f"Required path missing: {p}")

    class_dict = json.loads((SYNTH_DIR / "classes.json").read_text(encoding="utf-8"))
    classes = [class_dict[str(i)] for i in range(len(class_dict))]
    class_to_idx = {name: i for i, name in enumerate(classes)}
    if len(classes) != 50:
        raise ValueError(f"Expected 50 classes, found {len(classes)}")

    for name in FLAT_CLASSES:
        if name not in class_to_idx:
            raise ValueError(f"FlatShapeNet label '{name}' is absent from 50-class classes.json")

    metadata = json.loads((SYNTH_DIR / "metadata.json").read_text(encoding="utf-8"))
    images = np.load(SYNTH_DIR / "images.npy", mmap_mode="r")
    labels = np.load(SYNTH_DIR / "labels.npy", mmap_mode="r")
    if images.ndim != 3 or images.shape[1:] != (64, 64):
        raise ValueError(f"Expected synthetic images (N,64,64), got {images.shape}")
    if len(images) != len(labels) or len(images) != int(metadata["total_images"]):
        raise ValueError("Synthetic image/label/metadata counts do not match.")

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    perm = np.random.default_rng(seed).permutation(len(images))
    del images, labels
    a, b = int(len(perm) * 0.8), int(len(perm) * 0.9)
    synth_train = SyntheticDataset(SYNTH_DIR / "images.npy", SYNTH_DIR / "labels.npy", perm[:a], True)
    synth_val = SyntheticDataset(SYNTH_DIR / "images.npy", SYNTH_DIR / "labels.npy", perm[a:b], False)
    synth_test = SyntheticDataset(SYNTH_DIR / "images.npy", SYNTH_DIR / "labels.npy", perm[b:], False)

    flat_train = FlatShapeDataset("train", class_to_idx, True)
    flat_val = FlatShapeDataset("val", class_to_idx, False)
    flat_test = FlatShapeDataset("test", class_to_idx, False)

    # The synthetic data remains the main 50-class foundation.
    # FlatShapeNet adds a modest real-image-style domain supplement to matching labels.
    train_set = torch.utils.data.ConcatDataset([synth_train, flat_train])
    val_set = torch.utils.data.ConcatDataset([synth_val, flat_val])
    test_set = torch.utils.data.ConcatDataset([synth_test, flat_test])

    print("=" * 68)
    print("VISIONDRAW FINAL 50-CLASS MIXED TRAINING")
    print("=" * 68)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    print(f"Device: {device}")
    if amp:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
    print(f"Classes: {len(classes)}")
    print(f"Synthetic: {len(synth_train):,} train / {len(synth_val):,} val / {len(synth_test):,} test")
    print(f"FlatShapeNet: {len(flat_train):,} train / {len(flat_val):,} val / {len(flat_test):,} test")
    print(f"Combined: {len(train_set):,} train / {len(val_set):,} val / {len(test_set):,} test")
    print("Note: FlatShapeNet only supplements its 8 matching classes.")

    train_loader = make_loader(train_set, True)
    val_loader = make_loader(val_set, False)
    test_loader = make_loader(test_set, False)

    model = GeometricCNN(50).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if amp else None

    best_val = -1.0
    best_state = None
    stale = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, True, amp
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, False, amp
        )
        scheduler.step(val_acc)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss {train_loss:.4f} acc {train_acc*100:.2f}% | "
            f"val loss {val_loss:.4f} acc {val_acc*100:.2f}%"
        )

        if val_acc > best_val:
            best_val = val_acc
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
            torch.save({
                "model_state_dict": best_state,
                "classes": classes,
                "image_size": IMAGE_SIZE,
                "normalization": {"mean": 0.5, "std": 0.5},
                "num_classes": 50,
                "model_name": "GeometricCNN",
                "validation_accuracy": best_val,
                "metadata": metadata,
                "training_sources": ["geometric_shapes synthetic", "FlatShapeNet 8-class supplement"],
            }, BEST_PATH)
            print(f"  -> Saved best checkpoint: {BEST_PATH.name}")
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"Early stopping after {PATIENCE} epochs without validation improvement.")
                break

    checkpoint = torch.load(BEST_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    y_true, y_pred = predict_all(model, test_loader, device, amp)
    test_acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=list(range(50)), target_names=classes,
        digits=4, zero_division=0
    )
    REPORT_PATH.write_text(
        f"Combined test accuracy: {test_acc*100:.2f}%\n"
        "Test contains synthetic held-out samples plus FlatShapeNet test samples.\n\n"
        + report,
        encoding="utf-8",
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(50)))
    np.savetxt(CM_PATH, cm, delimiter=",", fmt="%d")

    print("\n" + "=" * 68)
    print("FINAL 50-CLASS TRAINING COMPLETE")
    print("=" * 68)
    print(f"Best validation accuracy: {best_val*100:.2f}%")
    print(f"Combined test accuracy: {test_acc*100:.2f}%")
    print(f"Elapsed: {(time.time()-start)/60:.1f} minutes")
    print(f"Checkpoint: {BEST_PATH}")
    print(f"Report: {REPORT_PATH}")
    print(f"Confusion matrix: {CM_PATH}")
    print("Reminder: the 42 unmatched classes still rely on synthetic training data.")


if __name__ == "__main__":
    main()
