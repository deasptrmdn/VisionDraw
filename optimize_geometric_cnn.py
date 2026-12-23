"""Model optimization (L1 pruning + INT8 quantization) & Edge AI benchmark for 50-class GeometricCNN (LO3)."""

import copy
import json
from pathlib import Path
import random
import time
import tracemalloc
from typing import Any, Dict, List, Tuple
import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
import torch.nn.utils.prune as prune

from generate_geometric_dataset import CLASSES, HI, SIZE, draw_shape
from optimize_and_benchmark import (
    compute_sparsity,
    plot_benchmark,
    save_compressed_pruned,
    select_quantized_engine,
)
from predictor import GEOMETRIC_INT8_MODEL_PATH, GEOMETRIC_MODEL_PATH, GeometricCNN

REPO_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = REPO_DIR / "artifacts"
MODELS_DIR = REPO_DIR / "models"


class QuantizableGeometricCNN(nn.Module):
    """Quantization-ready wrapper matching GeometricCNN's exact state_dict keys."""

    def __init__(self, num_classes: int = 50) -> None:
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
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
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        return self.dequant(x)

    def fuse_for_quantization(self) -> None:
        torch.ao.quantization.fuse_modules(
            self,
            [
                ["features.0", "features.1", "features.2"],
                ["features.4", "features.5", "features.6"],
                ["features.8", "features.9", "features.10"],
                ["features.12", "features.13", "features.14"],
                ["classifier.2", "classifier.3"],
            ],
            inplace=True,
        )


def generate_eval_and_cal_splits(
    cal_per_class: int = 5, eval_per_class: int = 10, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 64x64 [-1, 1] normalized tensors using the exact geometric dataset generator."""
    rng = random.Random(seed)
    cal_imgs, eval_imgs, eval_lbls = [], [], []
    total_per_class = cal_per_class + eval_per_class

    for cls_idx, cls_name in enumerate(CLASSES):
        for i in range(total_per_class):
            canvas = Image.new("L", (HI, HI), 0)
            draw = ImageDraw.Draw(canvas)
            draw_shape(cls_name, draw, rng)
            resized = np.asarray(
                canvas.resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.float32
            )
            norm = ((resized / 255.0) - 0.5) / 0.5
            tensor = norm.reshape(1, SIZE, SIZE)
            if i < cal_per_class:
                cal_imgs.append(tensor)
            else:
                eval_imgs.append(tensor)
                eval_lbls.append(cls_idx)

    return (
        np.stack(cal_imgs, axis=0),
        np.stack(eval_imgs, axis=0),
        np.asarray(eval_lbls, dtype=np.int64),
    )


def apply_l1_pruning(model: nn.Module, amount: float = 0.40) -> nn.Module:
    pruned = copy.deepcopy(model).eval()
    for module in pruned.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return pruned


def evaluate_model(
    model: nn.Module, x_data: np.ndarray, y_data: np.ndarray, batch_size: int = 64
) -> float:
    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(x_data), batch_size):
            xb = torch.from_numpy(x_data[start : start + batch_size])
            yb = torch.from_numpy(y_data[start : start + batch_size])
            preds = model(xb).argmax(dim=1)
            correct += int((preds == yb).sum().item())
    return float(correct) / max(len(y_data), 1)


def benchmark_variant(
    name: str,
    model: nn.Module,
    x_test: np.ndarray,
    y_test: np.ndarray,
    size_kb: float,
    sparsity_pct: float,
    warmup_runs: int = 30,
    timed_runs: int = 250,
) -> Dict[str, Any]:
    model.eval()
    acc = evaluate_model(model, x_test, y_test)
    sample = torch.from_numpy(x_test[:1])

    with torch.inference_mode():
        for _ in range(warmup_runs):
            _ = model(sample)

        latencies_ms: List[float] = []
        tracemalloc.start()
        for i in range(timed_runs):
            inp = torch.from_numpy(x_test[i % len(x_test) : (i % len(x_test)) + 1])
            t0 = time.perf_counter()
            _ = model(inp)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(lat_arr.mean())
    p95_ms = float(np.percentile(lat_arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    return {
        "variant": name,
        "accuracy_pct": round(acc * 100.0, 2),
        "size_kb": round(size_kb, 2),
        "sparsity_pct": round(sparsity_pct, 2),
        "mean_latency_ms": round(mean_ms, 4),
        "p95_latency_ms": round(p95_ms, 4),
        "throughput_fps": round(fps, 1),
        "peak_py_mem_kb": round(peak_bytes / 1024.0, 2),
    }


def run_geometric_cnn_optimization() -> List[Dict[str, Any]]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not GEOMETRIC_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing GeometricCNN checkpoint: {GEOMETRIC_MODEL_PATH}"
        )

    engine = select_quantized_engine()
    checkpoint = torch.load(
        GEOMETRIC_MODEL_PATH, map_location="cpu", weights_only=False
    )
    state_dict = checkpoint["model_state_dict"]
    classes = list(checkpoint.get("classes", CLASSES))
    num_classes = len(classes)

    fp32_model = GeometricCNN(num_classes=num_classes)
    fp32_model.load_state_dict(state_dict)
    fp32_model.eval()

    x_cal, x_test, y_test = generate_eval_and_cal_splits()

    fp32_weights_path = ARTIFACTS_DIR / "geometric_cnn_weights_fp32.pt"
    torch.save(fp32_model.state_dict(), fp32_weights_path)
    fp32_size_kb = fp32_weights_path.stat().st_size / 1024.0
    _, _, fp32_sparsity = compute_sparsity(fp32_model)

    # 1. L1 Unstructured Pruning (40%)
    pruned_model = apply_l1_pruning(fp32_model, amount=0.40)
    _, _, pruned_sparsity = compute_sparsity(pruned_model)
    pruned_size_kb = save_compressed_pruned(
        pruned_model, ARTIFACTS_DIR / "geometric_cnn_pruned_40.npz"
    )

    # 2. INT8 Dynamic Quantization (Linear layers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        dyn_model = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(fp32_model).eval(), {nn.Linear}, dtype=torch.qint8
        )
    dyn_path = ARTIFACTS_DIR / "geometric_cnn_int8_dynamic.pt"
    torch.save(dyn_model.state_dict(), dyn_path)
    dyn_size_kb = dyn_path.stat().st_size / 1024.0

    # 3. INT8 Static PTQ (Conv2d + Linear fused) + TorchScript export
    q_model = QuantizableGeometricCNN(num_classes=num_classes)
    q_model.load_state_dict(state_dict)
    q_model.eval()
    q_model.fuse_for_quantization()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q_model.qconfig = torch.ao.quantization.get_default_qconfig(engine)
        prepared = torch.ao.quantization.prepare(q_model)
        with torch.inference_mode():
            prepared(torch.from_numpy(x_cal))
        static_model = torch.ao.quantization.convert(prepared)

    traced = torch.jit.trace(static_model, torch.from_numpy(x_test[:1]))
    torch.jit.save(traced, GEOMETRIC_INT8_MODEL_PATH)
    static_size_kb = GEOMETRIC_INT8_MODEL_PATH.stat().st_size / 1024.0

    results = [
        benchmark_variant(
            "FP32 Baseline", fp32_model, x_test, y_test, fp32_size_kb, fp32_sparsity
        ),
        benchmark_variant(
            "L1 Pruned (40%)",
            pruned_model,
            x_test,
            y_test,
            pruned_size_kb,
            pruned_sparsity,
        ),
        benchmark_variant(
            "INT8 Dynamic", dyn_model, x_test, y_test, dyn_size_kb, 0.0
        ),
        benchmark_variant(
            "INT8 Static PTQ", static_model, x_test, y_test, static_size_kb, 0.0
        ),
    ]

    print(f"\nGeometricCNN (50-class) LO3 Optimization (engine={engine})")
    print("=" * 94)
    print(
        f"{'Variant':<18} | {'Acc (%)':>7} | {'Size (KB)':>9} | {'Sparsity':>8} | "
        f"{'Mean (ms)':>9} | {'P95 (ms)':>8} | {'FPS':>7} | {'Mem (KB)':>8}"
    )
    print("-" * 94)
    for r in results:
        print(
            f"{r['variant']:<18} | {r['accuracy_pct']:>7.2f} | {r['size_kb']:>9.2f} | "
            f"{r['sparsity_pct']:>7.1f}% | {r['mean_latency_ms']:>9.4f} | "
            f"{r['p95_latency_ms']:>8.4f} | {r['throughput_fps']:>7.1f} | {r['peak_py_mem_kb']:>8.2f}"
        )
    print("=" * 94)

    out_json = ARTIFACTS_DIR / "geometric_cnn_benchmark.json"
    out_json.write_text(
        json.dumps(
            {
                "model": "GeometricCNN",
                "num_classes": num_classes,
                "dataset_source": "synthetic_geometric_generator",
                "eval_samples": int(len(y_test)),
                "quantized_engine": engine,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_benchmark(results, ARTIFACTS_DIR / "geometric_cnn_benchmark.png")
    print(f"Saved quantized GeometricCNN -> {GEOMETRIC_INT8_MODEL_PATH}")
    return results


if __name__ == "__main__":
    run_geometric_cnn_optimization()
