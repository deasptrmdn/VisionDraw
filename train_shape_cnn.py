"""Train and evaluate the custom ShapeCNN model on traditional-CV-preprocessed drawings (LO1 & LO2)."""

import os
import random
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from cv_preprocessing import extract_drawing_roi
from shape_cnn import SHAPE_CLASSES, ShapeCNN, generate_shape_dataset, synthesize_shape_image

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_model(
    model: nn.Module, x_data: np.ndarray, y_data: np.ndarray, batch_size: int = 64
) -> Tuple[float, np.ndarray]:
    """Return (accuracy_0_to_1, predictions_array)."""
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x_data), batch_size):
            xb = torch.from_numpy(x_data[start : start + batch_size])
            logits = model(xb)
            preds.append(logits.argmax(dim=1).numpy())
    y_pred = np.concatenate(preds, axis=0)
    acc = float((y_pred == y_data).mean())
    return acc, y_pred


def plot_training_curves(history: Dict[str, list], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    ax1.set_title("ShapeCNN Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc", marker="o", markersize=3)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Acc", marker="s", markersize=3)
    ax2.set_title("ShapeCNN Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ticks = np.arange(len(SHAPE_CLASSES))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(SHAPE_CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(SHAPE_CLASSES)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("ShapeCNN Test Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_preprocessing_visualization(out_path: Path) -> None:
    """Visualize LO1.1 traditional CV stages on a synthetic shape and a real saved VisionDraw PNG."""
    rng = random.Random(7)
    synth_rgb = synthesize_shape_image("star", rng, canvas_size=160)
    synth_res = extract_drawing_roi(synth_rgb, target_size=32)

    rows = [("Synthetic Air-Drawn Star", synth_rgb, synth_res)]

    real_png = Path(__file__).resolve().parent / "visiondraw_20261021_063116.png"
    if real_png.exists():
        real_rgb = np.array(Image.open(real_png).convert("RGB"))
        real_res = extract_drawing_roi(real_rgb, target_size=32)
        rows.append(("Real VisionDraw Canvas", real_rgb, real_res))

    stage_keys = ["gray", "blurred", "binary", "morph", "edges", "roi"]
    stage_titles = ["Grayscale", "Gaussian Blur", "Otsu Binary", "Morph Cleanup", "Sobel Edges", "32x32 ROI"]

    fig, axes = plt.subplots(len(rows), 7, figsize=(15, 2.8 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, (row_label, raw_img, res) in enumerate(rows):
        axes[r_idx, 0].imshow(raw_img)
        axes[r_idx, 0].set_title(f"{row_label}\n(Input)")
        axes[r_idx, 0].axis("off")

        for c_idx, (key, title) in enumerate(zip(stage_keys, stage_titles), start=1):
            axes[r_idx, c_idx].imshow(res.stages[key], cmap="gray")
            if key == "roi":
                axes[r_idx, c_idx].set_title(f"{title}\n(edge={res.edge_density:.2f})")
            else:
                axes[r_idx, c_idx].set_title(title)
            axes[r_idx, c_idx].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train(
    samples_per_class: int = 350,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, float]:
    set_seed(seed)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Generating dataset ({samples_per_class} samples/class x {len(SHAPE_CLASSES)} classes)...")
    x_all, y_all, class_to_idx = generate_shape_dataset(
        samples_per_class=samples_per_class, seed=seed
    )

    x_train, x_temp, y_train, y_temp = train_test_split(
        x_all, y_all, test_size=0.30, stratify=y_all, random_state=seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = ShapeCNN(num_classes=len(SHAPE_CLASSES))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += len(yb)

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(x_val))
            val_loss = float(criterion(val_logits, torch.from_numpy(y_val)).item())
            val_acc = float((val_logits.argmax(dim=1).numpy() == y_val).mean())

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_acc, y_pred = evaluate_model(model, x_test, y_test)

    print("\n=== Held-Out Test Evaluation ===")
    print(f"Test Accuracy: {test_acc * 100:.2f}% ({len(y_test)} samples)")
    print(classification_report(y_test, y_pred, target_names=SHAPE_CLASSES, digits=4))

    ckpt_path = ARTIFACTS_DIR / "shape_cnn_fp32.pth"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": SHAPE_CLASSES,
            "class_to_idx": class_to_idx,
            "input_size": 32,
            "test_accuracy": test_acc,
            "val_accuracy": best_val_acc,
        },
        ckpt_path,
    )

    # Save fixed train-cal / test split for reproducible LO3 optimization & benchmarking
    np.savez_compressed(
        ARTIFACTS_DIR / "dataset_splits.npz",
        x_cal=x_train[:200],
        y_cal=y_train[:200],
        x_test=x_test,
        y_test=y_test,
    )

    plot_training_curves(history, ARTIFACTS_DIR / "training_curves.png")
    plot_confusion_matrix(y_test, y_pred, ARTIFACTS_DIR / "confusion_matrix.png")
    save_preprocessing_visualization(ARTIFACTS_DIR / "preprocessing_pipeline.png")

    print(f"Saved FP32 checkpoint -> {ckpt_path}")
    print(f"Saved plots -> {ARTIFACTS_DIR}")
    return {"val_acc": best_val_acc, "test_acc": test_acc}


if __name__ == "__main__":
    train()
