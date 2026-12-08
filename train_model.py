"""
VisionDraw CNN training pipeline.

Classes:
- heart: procedurally generated, augmented heart-outline sketches
- circle, square, triangle: Google Quick, Draw! NumPy bitmap dataset

IMPORTANT:
The heart class is synthetic (not human-collected Quick, Draw! data), because
Google Quick, Draw! has no "heart" category. Validate with real webcam drawings.
"""

import argparse
from pathlib import Path
import urllib.request

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

CLASSES = ["heart", "circle", "square", "triangle"]
QUICKDRAW_CLASSES = ["circle", "square", "triangle"]
DATA_DIR = Path("data/quickdraw")
OUTPUT_DIR = Path("models")
IMAGE_SIZE = 28
URL_BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"


def download_class(name):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.npy"
    if path.exists():
        print(f"[OK] Found {path}")
        return path

    url = f"{URL_BASE}/{name}.npy"
    print(f"[DOWNLOAD] {name} ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as exc:
        if path.exists():
            path.unlink()
        raise RuntimeError(
            f"Could not download {name}. Check internet and URL: {url}"
        ) from exc

    print(f"[OK] Downloaded {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def make_heart_image(rng):
    """Create one varied 28x28 white-on-black heart outline."""
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

    # Parametric heart outline, then introduce small hand-drawn irregularities.
    t = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t)
          - 2 * np.cos(3 * t) - np.cos(4 * t))

    # Slightly vary width/height and add smooth, low-amplitude wobble.
    x *= rng.uniform(0.78, 1.02)
    y *= rng.uniform(0.78, 1.02)
    phase = rng.uniform(0, 2 * np.pi)
    wobble = rng.uniform(0.0, 0.65)
    x += wobble * np.sin(3 * t + phase)
    y += wobble * np.cos(2 * t + phase)

    # Rotate slightly, then fit inside a safe canvas margin.
    angle = np.deg2rad(rng.uniform(-18, 18))
    xr = x * np.cos(angle) - y * np.sin(angle)
    yr = x * np.sin(angle) + y * np.cos(angle)

    points = np.column_stack([xr, yr]).astype(np.float32)
    points -= points.mean(axis=0, keepdims=True)

    scale = rng.uniform(0.72, 0.94) * 12.0 / max(
        np.max(np.abs(points)), 1e-6
    )
    points *= scale
    points[:, 0] += rng.uniform(13.0, 15.0)
    points[:, 1] += rng.uniform(13.0, 15.0)

    # Tiny point jitter imitates imperfect hand movement.
    points += rng.normal(0, rng.uniform(0.0, 0.38), points.shape)
    points = np.clip(np.round(points), 2, 25).astype(np.int32)

    thickness = int(rng.choice([1, 1, 1, 2]))
    cv2.polylines(
        canvas, [points.reshape(-1, 1, 2)], isClosed=True,
        color=255, thickness=thickness, lineType=cv2.LINE_AA
    )

    # Occasional mild blur/threshold variation to diversify rasterization.
    if rng.random() < 0.25:
        canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.2, 0.6))
    return canvas


def load_dataset(samples_per_class, seed):
    rng = np.random.default_rng(seed)
    images, labels = [], []

    print(f"[DATA] Generating {samples_per_class:,} synthetic heart sketches...")
    heart_images = np.stack(
        [make_heart_image(rng) for _ in range(samples_per_class)],
        axis=0
    )
    images.append(heart_images.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE))
    labels.append(np.full(samples_per_class, 0, dtype=np.int64))
    print(f"[DATA] heart: {samples_per_class:,} synthetic sketches")

    for label, name in enumerate(QUICKDRAW_CLASSES, start=1):
        path = download_class(name)
        data = np.load(path, mmap_mode="r")
        count = min(samples_per_class, len(data))
        indices = rng.choice(len(data), size=count, replace=False)
        selected = np.asarray(data[indices], dtype=np.uint8)
        images.append(selected.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE))
        labels.append(np.full(count, label, dtype=np.int64))
        print(f"[DATA] {name}: {count:,} Quick, Draw! sketches")

    x = np.concatenate(images, axis=0).astype(np.float32) / 255.0
    y = np.concatenate(labels, axis=0)
    order = rng.permutation(len(y))
    x, y = x[order], y[order]
    return torch.from_numpy(x), torch.from_numpy(y)


class SketchCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            total_loss += criterion(logits, yb).item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-class", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x, y = load_dataset(args.samples_per_class, args.seed)
    dataset = TensorDataset(x, y)

    val_size = max(1, int(0.15 * len(dataset)))
    test_size = max(1, int(0.15 * len(dataset)))
    train_size = len(dataset) - val_size - test_size
    generator = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds, test_ds = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"\n[INFO] Device: {device}")
    print(f"[INFO] Train/validation/test: "
          f"{len(train_ds):,}/{len(val_ds):,}/{len(test_ds):,}")

    model = SketchCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_val = 0.0
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUTPUT_DIR / "visiondraw_cnn_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate(model, val_loader, device, criterion)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc*100:.2f}% | "
            f"val loss {val_loss:.4f} acc {val_acc*100:.2f}%"
        )

        if val_acc > best_val:
            best_val = val_acc
            torch.save(
                {
                    "model_state_dict": model.cpu().state_dict(),
                    "classes": CLASSES,
                    "image_size": IMAGE_SIZE,
                    "validation_accuracy": best_val,
                    "heart_data": "synthetic_augmented",
                },
                best_path,
            )
            model.to(device)
            print(f"  [SAVED] Best model -> {best_path}")

    if not best_path.exists():
        raise RuntimeError("No model checkpoint was saved.")

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = evaluate(model, test_loader, device, criterion)

    print("\n========== FINAL TEST RESULT ==========")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc*100:.2f}%")
    print(f"Best validation accuracy: {best_val*100:.2f}%")
    print(f"Model saved at: {best_path.resolve()}")
    print("NOTE: Heart training samples are synthetic, not human-collected.")
    print("Webcam sketch accuracy must be tested separately.")


if __name__ == "__main__":
    main()
