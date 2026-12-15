"""Controlled multi-architecture CNN comparison on a fixed 28x28 split (LO2)."""

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from optimize_sketch_cnn import _synthetic_fallback_dataset
from predictor import CLASSES, SketchCNN
from shape_cnn import ShapeCNN

REPO_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = REPO_DIR / "artifacts"


class _DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MobileSketchCNN(nn.Module):
    """Compact depthwise-separable CNN for 28x28 edge sketch classification."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            _DepthwiseSeparableBlock(16, 32),
            nn.MaxPool2d(2),
            _DepthwiseSeparableBlock(32, 64),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_fixed_28x28_dataset(samples_per_class: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
    try:
        from train_model import load_dataset

        x_t, y_t = load_dataset(samples_per_class=samples_per_class, seed=seed)
        return x_t, y_t, "quickdraw_plus_synthetic_heart"
    except Exception as exc:
        print(f"[WARN] Quick, Draw! unavailable ({exc}); using synthetic fallback.")
        x_np, y_np = _synthetic_fallback_dataset(samples_per_class=min(samples_per_class, 500), seed=seed)
        return torch.from_numpy(x_np), torch.from_numpy(y_np), "synthetic_fallback"


def evaluate_predictions(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    preds_all, targets_all = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            preds_all.append(logits.argmax(dim=1).cpu().numpy())
            targets_all.append(yb.numpy())
    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)
    acc = float((y_pred == y_true).mean())
    return acc, y_true, y_pred


def measure_cpu_latency(model: nn.Module, x_sample: torch.Tensor, warmup: int = 40, runs: int = 300) -> Tuple[float, float, float]:
    cpu_model = model.cpu().eval()
    inp = x_sample[:1].cpu()
    with torch.no_grad():
        for _ in range(warmup):
            _ = cpu_model(inp)
        latencies: List[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = cpu_model(inp)
            latencies.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return mean_ms, p95_ms, fps


def train_and_evaluate(
    name: str,
    model_fn,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    x_sample: torch.Tensor,
    epochs: int,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_fn().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        val_acc, _, _ = evaluate_predictions(model, val_loader, device)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [{name}] Epoch {epoch:02d}/{epochs} | val acc {val_acc * 100:.2f}%")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    test_acc, y_true, y_pred = evaluate_predictions(model, test_loader, device)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))

    per_class_acc: Dict[str, float] = {}
    for idx, cls_name in enumerate(CLASSES):
        mask = y_true == idx
        per_class_acc[cls_name] = round(float((y_pred[mask] == y_true[mask]).mean()) * 100.0, 2) if np.any(mask) else 0.0

    params = sum(p.numel() for p in model.parameters())
    tmp_weights = ARTIFACTS_DIR / f"_tmp_{name.lower()}.pt"
    torch.save(best_state, tmp_weights)
    size_kb = tmp_weights.stat().st_size / 1024.0
    tmp_weights.unlink(missing_ok=True)

    mean_ms, p95_ms, fps = measure_cpu_latency(model, x_sample)

    return {
        "model": name,
        "params": int(params),
        "size_kb": round(size_kb, 2),
        "val_accuracy_pct": round(best_val * 100.0, 2),
        "test_accuracy_pct": round(test_acc * 100.0, 2),
        "macro_f1_pct": round(macro_f1 * 100.0, 2),
        "per_class_accuracy_pct": per_class_acc,
        "mean_latency_ms": round(mean_ms, 4),
        "p95_latency_ms": round(p95_ms, 4),
        "throughput_fps": round(fps, 1),
    }


def plot_comparison(results: List[Dict[str, Any]], out_path: Path) -> None:
    names = [r["model"] for r in results]
    accs = [r["test_accuracy_pct"] for r in results]
    f1s = [r["macro_f1_pct"] for r in results]
    sizes = [r["size_kb"] for r in results]
    lats = [r["mean_latency_ms"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    x = np.arange(len(names))

    # Panel 1: Accuracy & Macro F1
    w = 0.35
    b1 = axes[0].bar(x - w / 2, accs, width=w, label="Test Acc (%)", color="#4c72b0")
    b2 = axes[0].bar(x + w / 2, f1s, width=w, label="Macro F1 (%)", color="#55a868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=15, ha="right")
    axes[0].set_ylim(0, 112)
    axes[0].set_title("Accuracy & Macro F1 (28x28 Split)")
    axes[0].set_ylabel("Score (%)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)

    # Panel 2: Model Size (KB)
    b3 = axes[1].bar(x, sizes, color=["#4c72b0", "#dd8452", "#55a868"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=15, ha="right")
    axes[1].set_title("FP32 State-Dict Size")
    axes[1].set_ylabel("Size (KB)")
    axes[1].grid(axis="y", alpha=0.3)
    for bar in b3:
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    # Panel 3: Mean CPU Latency (ms)
    b4 = axes[2].bar(x, lats, color=["#4c72b0", "#dd8452", "#55a868"])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=15, ha="right")
    axes[2].set_title("Mean CPU Inference Latency")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].grid(axis="y", alpha=0.3)
    for bar in b4:
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 28x28 CNN architecture comparison (LO2).")
    parser.add_argument("--samples-per-class", type=int, default=2500)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x_t, y_t, dataset_source = load_fixed_28x28_dataset(args.samples_per_class, args.seed)
    dataset = TensorDataset(x_t, y_t)

    val_size = max(1, int(0.15 * len(dataset)))
    test_size = max(1, int(0.15 * len(dataset)))
    train_size = len(dataset) - val_size - test_size
    gen = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"[LO2] Dataset: {dataset_source} | Train/Val/Test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    architectures = [
        ("SketchCNN", lambda: SketchCNN(num_classes=4)),
        ("ShapeCNN", lambda: ShapeCNN(num_classes=4)),
        ("MobileSketchCNN", lambda: MobileSketchCNN(num_classes=4)),
    ]

    results = [
        train_and_evaluate(name, fn, train_loader, val_loader, test_loader, x_t, args.epochs, args.seed)
        for name, fn in architectures
    ]

    print("\n" + "=" * 96)
    print(f"{'Model':<16} | {'Params':>8} | {'Size (KB)':>9} | {'Test Acc':>8} | {'Macro F1':>8} | {'Mean ms':>8} | {'FPS':>7}")
    print("-" * 96)
    for r in results:
        print(
            f"{r['model']:<16} | {r['params']:>8,} | {r['size_kb']:>9.2f} | "
            f"{r['test_accuracy_pct']:>7.2f}% | {r['macro_f1_pct']:>7.2f}% | "
            f"{r['mean_latency_ms']:>8.4f} | {r['throughput_fps']:>7.1f}"
        )
    print("=" * 96)

    out_json = ARTIFACTS_DIR / "architecture_comparison.json"
    out_json.write_text(
        json.dumps(
            {
                "dataset_source": dataset_source,
                "samples_per_class": args.samples_per_class,
                "epochs": args.epochs,
                "seed": args.seed,
                "splits": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_comparison(results, ARTIFACTS_DIR / "architecture_comparison.png")
    print(f"Saved architecture comparison -> {out_json} and {ARTIFACTS_DIR / 'architecture_comparison.png'}")


if __name__ == "__main__":
    main()
