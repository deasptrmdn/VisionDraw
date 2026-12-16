"""
Train VisionDraw's 50-class geometric-shape CNN.
Run from the project root:
    python train_geometric_model.py
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets" / "geometric_shapes"
MODEL_DIR = ROOT / "models"
IMAGE_SIZE = 64


class GeometricDataset(Dataset):
    def __init__(self, images_path, labels_path, indices):
        self.images = np.load(images_path, mmap_mode="r")
        self.labels = np.load(labels_path, mmap_mode="r")
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        idx = int(self.indices[item])
        # Copy the memory-mapped sample before converting to a writable tensor.
        image = np.array(self.images[idx], dtype=np.float32, copy=True) / 255.0
        image = (image - 0.5) / 0.5
        image = torch.from_numpy(image).unsqueeze(0)
        label = int(self.labels[idx])
        return image, label


class GeometricCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 -> 32

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 -> 16

            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 -> 8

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


def run_epoch(model, loader, criterion, optimizer, scaler, device, training, amp_enabled):
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type="cuda" if device.type == "cuda" else "cpu",
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=amp_enabled,
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        batch = labels.size(0)
        total_loss += loss.item() * batch
        total_correct += (logits.argmax(1) == labels).sum().item()
        total += batch

    return total_loss / max(total, 1), total_correct / max(total, 1)


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda" if device.type == "cuda" else "cpu",
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=amp_enabled,
        ):
            logits = model(images)
        all_preds.extend(logits.argmax(1).cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
    return np.asarray(all_labels), np.asarray(all_preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    images_path = DATA_DIR / "images.npy"
    labels_path = DATA_DIR / "labels.npy"
    metadata_path = DATA_DIR / "metadata.json"
    classes_path = DATA_DIR / "classes.json"
    for path in (images_path, labels_path, metadata_path, classes_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    classes_dict = json.loads(classes_path.read_text(encoding="utf-8"))
    classes = [classes_dict[str(i)] for i in range(len(classes_dict))]
    images = np.load(images_path, mmap_mode="r")
    labels = np.load(labels_path, mmap_mode="r")

    if images.ndim != 3 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected images shape (N,64,64), got {images.shape}")
    if len(images) != len(labels) or len(classes) != 50:
        raise ValueError("Dataset image/label counts or class count are inconsistent.")
    if len(images) != int(metadata["total_images"]):
        raise ValueError("metadata total_images does not match images.npy")
    del images, labels

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and not args.no_amp
    print(f"[INFO] Device: {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
    print(f"[INFO] Dataset: {metadata['total_images']:,} images / {len(classes)} classes")
    print(f"[INFO] AMP: {'enabled' if amp_enabled else 'disabled'}")

    count = int(metadata["total_images"])
    indices = np.random.default_rng(args.seed).permutation(count)
    train_end = int(count * 0.80)
    val_end = int(count * 0.90)
    train_idx, val_idx, test_idx = indices[:train_end], indices[train_end:val_end], indices[val_end:]
    print(f"[INFO] Split: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}")

    train_ds = GeometricDataset(images_path, labels_path, train_idx)
    val_ds = GeometricDataset(images_path, labels_path, val_idx)
    test_ds = GeometricDataset(images_path, labels_path, test_idx)

    workers = max(0, args.workers)
    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    model = GeometricCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if device.type == "cuda" else None

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_path = MODEL_DIR / "visiondraw_geometric_50_best.pt"
    best_val = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, True, amp_enabled
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, False, amp_enabled
        )
        scheduler.step(val_acc)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc*100:.2f}% | "
            f"val loss {val_loss:.4f} acc {val_acc*100:.2f}% | "
            f"lr {optimizer.param_groups[0]['lr']:.6g}"
        )

        if val_acc > best_val:
            best_val = val_acc
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "image_size": IMAGE_SIZE,
                "normalization": {"mean": 0.5, "std": 0.5},
                "num_classes": len(classes),
                "model_name": "GeometricCNN",
                "validation_accuracy": best_val,
                "metadata": metadata,
            }, best_path)
            print(f"[SAVE] Best checkpoint: {best_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("[INFO] Early stopping.")
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    y_true, y_pred = evaluate(model, test_loader, device, amp_enabled)
    test_acc = accuracy_score(y_true, y_pred)
    print(f"\n[TEST] Accuracy: {test_acc*100:.2f}%")
    report = classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0)
    report_path = MODEL_DIR / "visiondraw_geometric_50_classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    np.savetxt(MODEL_DIR / "visiondraw_geometric_50_confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    print(f"[SAVE] Report: {report_path}")
    print(f"[SAVE] Confusion matrix: {MODEL_DIR / 'visiondraw_geometric_50_confusion_matrix.csv'}")
    print(f"[DONE] Test accuracy: {test_acc*100:.2f}%")
    print("[NOTE] This test measures generalization across generated samples, not human/webcam sketches.")


if __name__ == "__main__":
    main()
