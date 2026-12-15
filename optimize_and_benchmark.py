"""Model optimization (pruning + INT8 quantization) and Edge AI benchmarking (LO3)."""

import copy
import json
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from shape_cnn import SHAPE_CLASSES, ShapeCNN
from train_shape_cnn import evaluate_model

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def select_quantized_engine() -> str:
    """Pick the best supported PyTorch quantized backend for the current CPU."""
    supported = list(torch.backends.quantized.supported_engines)
    for preferred in ("onednn", "fbgemm", "qnnpack"):
        if preferred in supported:
            torch.backends.quantized.engine = preferred
            return preferred
    raise RuntimeError(f"No supported quantized engine found in: {supported}")


def apply_l1_pruning(model: ShapeCNN, amount: float = 0.40) -> ShapeCNN:
    """Apply global-style L1 unstructured pruning to Conv2d and Linear weights."""
    pruned = copy.deepcopy(model).eval()
    for module in pruned.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return pruned


def compute_sparsity(model: nn.Module) -> Tuple[int, int, float]:
    """Return (total_weights, nonzero_weights, sparsity_percent)."""
    total = 0
    zeros = 0
    for param in model.parameters():
        total += param.numel()
        zeros += int((param == 0).sum().item())
    nonzero = total - zeros
    sparsity_pct = (zeros / total * 100.0) if total > 0 else 0.0
    return total, nonzero, sparsity_pct


def save_compressed_pruned(model: nn.Module, out_path: Path) -> float:
    """Save pruned state tensors with zlib compression (KB) to show sparse storage gain."""
    arrays = {}
    for name, tensor in model.state_dict().items():
        arrays[name] = tensor.detach().cpu().numpy()
    np.savez_compressed(out_path, **arrays)
    return out_path.stat().st_size / 1024.0


def build_dynamic_int8(model: ShapeCNN) -> nn.Module:
    """Apply dynamic INT8 quantization to Linear layers."""
    base = copy.deepcopy(model).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return torch.ao.quantization.quantize_dynamic(
            base, {nn.Linear}, dtype=torch.qint8
        )


def build_static_int8(model: ShapeCNN, x_cal: np.ndarray, engine: str) -> nn.Module:
    """Apply static Post-Training Quantization (PTQ) to Conv2d + Linear layers."""
    base = copy.deepcopy(model).eval()
    base.fuse_for_quantization()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base.qconfig = torch.ao.quantization.get_default_qconfig(engine)
        prepared = torch.ao.quantization.prepare(base)
        with torch.no_grad():
            prepared(torch.from_numpy(x_cal))
        return torch.ao.quantization.convert(prepared)


def benchmark_variant(
    name: str,
    model: nn.Module,
    x_test: np.ndarray,
    y_test: np.ndarray,
    size_kb: float,
    sparsity_pct: float,
    warmup_runs: int = 40,
    timed_runs: int = 400,
) -> Dict[str, Any]:
    """Measure accuracy, single-frame latency (ms), FPS, size, and peak memory."""
    model.eval()
    acc, _ = evaluate_model(model, x_test, y_test)

    sample = torch.from_numpy(x_test[:1])
    with torch.no_grad():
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


def plot_benchmark(results: List[Dict[str, Any]], out_path: Path) -> None:
    names = [r["variant"] for r in results]
    sizes = [r["size_kb"] for r in results]
    latencies = [r["mean_latency_ms"] for r in results]
    accs = [r["accuracy_pct"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]

    for ax, vals, title, ylabel in [
        (axes[0], sizes, "Serialized Model Size", "Size (KB)"),
        (axes[1], latencies, "Single-Frame Latency", "Mean Latency (ms)"),
        (axes[2], accs, "Test Accuracy", "Accuracy (%)"),
    ]:
        bars = ax.bar(range(len(names)), vals, color=colors[: len(names)])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{v:.2f}" if isinstance(v, float) and v < 10 else f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes[2].set_ylim(0, 110)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_optimization_and_benchmark() -> List[Dict[str, Any]]:
    fp32_ckpt = ARTIFACTS_DIR / "shape_cnn_fp32.pth"
    splits_path = ARTIFACTS_DIR / "dataset_splits.npz"
    if not fp32_ckpt.exists() or not splits_path.exists():
        raise FileNotFoundError("Run train_shape_cnn.py first to create artifacts.")

    engine = select_quantized_engine()
    ckpt = torch.load(fp32_ckpt, map_location="cpu", weights_only=False)
    splits = np.load(splits_path)
    x_cal = splits["x_cal"]
    x_test = splits["x_test"]
    y_test = splits["y_test"]

    fp32_model = ShapeCNN(num_classes=len(ckpt.get("classes", SHAPE_CLASSES)))
    fp32_model.load_state_dict(ckpt["state_dict"])
    fp32_model.eval()

    # Save pure state_dict FP32 size for fair comparison against quantized state_dict
    fp32_weights_path = ARTIFACTS_DIR / "weights_fp32.pt"
    torch.save(fp32_model.state_dict(), fp32_weights_path)
    fp32_size_kb = fp32_weights_path.stat().st_size / 1024.0
    _, _, fp32_sparsity = compute_sparsity(fp32_model)

    # 1. Pruned FP32 (40% L1 unstructured pruning)
    pruned_model = apply_l1_pruning(fp32_model, amount=0.40)
    _, _, pruned_sparsity = compute_sparsity(pruned_model)
    pruned_size_kb = save_compressed_pruned(pruned_model, ARTIFACTS_DIR / "weights_pruned_40.npz")

    # 2. Dynamic INT8 (Linear layers)
    dyn_model = build_dynamic_int8(fp32_model)
    dyn_path = ARTIFACTS_DIR / "weights_int8_dynamic.pt"
    torch.save(dyn_model.state_dict(), dyn_path)
    dyn_size_kb = dyn_path.stat().st_size / 1024.0

    # 3. Static INT8 PTQ (Conv2d + Linear layers) + TorchScript export for easy runtime loading
    static_model = build_static_int8(fp32_model, x_cal, engine=engine)
    static_ts_path = ARTIFACTS_DIR / "shape_cnn_int8_static.pt"
    traced = torch.jit.trace(static_model, torch.from_numpy(x_test[:1]))
    torch.jit.save(traced, static_ts_path)
    static_size_kb = static_ts_path.stat().st_size / 1024.0

    results = [
        benchmark_variant("FP32 Baseline", fp32_model, x_test, y_test, fp32_size_kb, fp32_sparsity),
        benchmark_variant("L1 Pruned (40%)", pruned_model, x_test, y_test, pruned_size_kb, pruned_sparsity),
        benchmark_variant("INT8 Dynamic", dyn_model, x_test, y_test, dyn_size_kb, 0.0),
        benchmark_variant("INT8 Static PTQ", static_model, x_test, y_test, static_size_kb, 0.0),
    ]

    print(f"\nQuantization Backend: {engine}")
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

    json_path = ARTIFACTS_DIR / "benchmark_results.json"
    json_path.write_text(
        json.dumps({"quantized_engine": engine, "results": results}, indent=2),
        encoding="utf-8",
    )
    plot_benchmark(results, ARTIFACTS_DIR / "optimization_benchmark.png")
    print(f"Saved quantized TorchScript model -> {static_ts_path}")
    print(f"Saved benchmark JSON & chart -> {ARTIFACTS_DIR}")
    return results


if __name__ == "__main__":
    run_optimization_and_benchmark()
