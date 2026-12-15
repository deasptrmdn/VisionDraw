"""Custom PyTorch CNN and synthetic air-drawn shape dataset for VisionDraw (LO2)."""

import math
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

from cv_preprocessing import extract_drawing_roi

SHAPE_CLASSES: List[str] = ["circle", "square", "triangle", "star", "arrow"]


class ShapeCNN(nn.Module):
    """Lightweight quantization-ready CNN for 32x32 air-drawn shape classification."""

    def __init__(self, num_classes: int = len(SHAPE_CLASSES)) -> None:
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()

        # Conv + ReLU pairs are kept cleanly fusable for INT8 static quantization
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)  # 32 -> 16

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)  # 16 -> 8

        self.conv3 = nn.Conv2d(32, 48, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool2d((2, 2))  # 48 * 2 * 2 = 192

        self.fc1 = nn.Linear(192, 64)
        self.relu_fc = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)

        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.gap(self.relu3(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = self.relu_fc(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)

    def fuse_for_quantization(self) -> None:
        """Fuse Conv2d+ReLU and Linear+ReLU modules before static PTQ."""
        torch.ao.quantization.fuse_modules(
            self,
            [["conv1", "relu1"], ["conv2", "relu2"], ["conv3", "relu3"], ["fc1", "relu_fc"]],
            inplace=True,
        )


def _jitter_point(x: float, y: float, jitter: float, rng: random.Random) -> Tuple[float, float]:
    return x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter)


def _draw_polyline_with_tremor(
    draw: ImageDraw.ImageDraw,
    points: List[Tuple[float, float]],
    color: Tuple[int, int, int],
    width: int,
    jitter: float,
    rng: random.Random,
    subdivide: int = 4,
) -> None:
    """Draw a hand-tremor polyline simulating fingertip jitter from a webcam."""
    dense: List[Tuple[float, float]] = []
    for i in range(len(points) - 1):
        x0, y0 = points[i]
        x1, y1 = points[i + 1]
        for s in range(subdivide):
            t = s / float(subdivide)
            px = x0 + t * (x1 - x0)
            py = y0 + t * (y1 - y0)
            dense.append(_jitter_point(px, py, jitter, rng))
    dense.append(_jitter_point(points[-1][0], points[-1][1], jitter, rng))

    for i in range(len(dense) - 1):
        # Occasional slight stroke drop simulates brief webcam tracking gaps
        if rng.random() < 0.04:
            continue
        draw.line([dense[i], dense[i + 1]], fill=color, width=width)


def _rotate_points(
    points: List[Tuple[float, float]], cx: float, cy: float, angle_rad: float
) -> List[Tuple[float, float]]:
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    rotated = []
    for x, y in points:
        dx, dy = x - cx, y - cy
        rx = cx + dx * cos_a - dy * sin_a
        ry = cy + dx * sin_a + dy * cos_a
        rotated.append((rx, ry))
    return rotated


def synthesize_shape_image(
    label: str, rng: random.Random, canvas_size: int = 160
) -> np.ndarray:
    """Render a realistic air-drawn RGB shape on a black background."""
    img = Image.new("RGB", (canvas_size, canvas_size), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = canvas_size * rng.uniform(0.42, 0.58)
    cy = canvas_size * rng.uniform(0.42, 0.58)
    radius = canvas_size * rng.uniform(0.24, 0.36)
    stroke_width = rng.randint(4, 9)
    jitter = rng.uniform(1.0, 2.8)
    palette = [(255, 0, 0), (0, 200, 0), (0, 100, 255), (255, 220, 0), (255, 255, 255)]
    color = rng.choice(palette)

    if label == "circle":
        steps = rng.randint(24, 34)
        rx = radius * rng.uniform(0.88, 1.12)
        ry = radius * rng.uniform(0.88, 1.12)
        pts = []
        start_angle = rng.uniform(0, 2 * math.pi)
        arc_span = rng.uniform(1.88 * math.pi, 2.08 * math.pi)
        for i in range(steps + 1):
            a = start_angle + arc_span * (i / steps)
            pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
        _draw_polyline_with_tremor(draw, pts, color, stroke_width, jitter, rng, subdivide=1)

    elif label == "square":
        hw = radius * rng.uniform(0.82, 1.05)
        hh = radius * rng.uniform(0.82, 1.05)
        corners = [
            (cx - hw, cy - hh),
            (cx + hw, cy - hh),
            (cx + hw, cy + hh),
            (cx - hw, cy + hh),
            (cx - hw, cy - hh),
        ]
        corners = _rotate_points(corners, cx, cy, rng.uniform(-0.35, 0.35))
        _draw_polyline_with_tremor(draw, corners, color, stroke_width, jitter, rng, subdivide=5)

    elif label == "triangle":
        angle0 = rng.uniform(-0.4, 0.4) - math.pi / 2
        verts = []
        for k in range(3):
            a = angle0 + k * (2 * math.pi / 3) + rng.uniform(-0.12, 0.12)
            r = radius * rng.uniform(0.88, 1.12)
            verts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        verts.append(verts[0])
        _draw_polyline_with_tremor(draw, verts, color, stroke_width, jitter, rng, subdivide=5)

    elif label == "star":
        angle0 = rng.uniform(-0.25, 0.25) - math.pi / 2
        outer_r = radius * rng.uniform(0.95, 1.1)
        inner_r = outer_r * rng.uniform(0.38, 0.48)
        verts = []
        for k in range(10):
            a = angle0 + k * (math.pi / 5)
            r = outer_r if k % 2 == 0 else inner_r
            verts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        verts.append(verts[0])
        _draw_polyline_with_tremor(draw, verts, color, stroke_width, jitter * 0.75, rng, subdivide=3)

    elif label == "arrow":
        length = radius * rng.uniform(1.6, 1.95)
        head = radius * rng.uniform(0.55, 0.78)
        x_tail = cx - length * 0.5
        x_tip = cx + length * 0.5
        shaft = [(x_tail, cy), (x_tip, cy)]
        head_top = [(x_tip - head, cy - head * 0.65), (x_tip, cy)]
        head_bot = [(x_tip - head, cy + head * 0.65), (x_tip, cy)]
        angle = rng.choice([0.0, math.pi / 2, math.pi, -math.pi / 2]) + rng.uniform(-0.22, 0.22)
        for seg in (shaft, head_top, head_bot):
            rot_seg = _rotate_points(seg, cx, cy, angle)
            _draw_polyline_with_tremor(draw, rot_seg, color, stroke_width, jitter * 0.75, rng, subdivide=4)

    else:
        raise ValueError(f"Unknown shape class: {label}")

    arr = np.array(img, dtype=np.uint8)
    # Add occasional stray single-pixel camera noise
    num_specks = rng.randint(0, 6)
    for _ in range(num_specks):
        sy = rng.randint(0, canvas_size - 1)
        sx = rng.randint(0, canvas_size - 1)
        arr[sy, sx] = color
    return arr


def generate_shape_dataset(
    samples_per_class: int = 350, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Generate preprocessed (N, 1, 32, 32) float32 tensor dataset and int64 labels."""
    rng = random.Random(seed)
    features: List[np.ndarray] = []
    labels: List[int] = []
    class_to_idx = {name: idx for idx, name in enumerate(SHAPE_CLASSES)}

    for cls_name, cls_idx in class_to_idx.items():
        for _ in range(samples_per_class):
            raw = synthesize_shape_image(cls_name, rng)
            prep = extract_drawing_roi(raw, target_size=32)
            features.append(prep.roi_tensor[np.newaxis, :, :])
            labels.append(cls_idx)

    x_arr = np.stack(features, axis=0).astype(np.float32)
    y_arr = np.array(labels, dtype=np.int64)

    # Shuffle deterministically
    perm = np.random.default_rng(seed).permutation(len(y_arr))
    return x_arr[perm], y_arr[perm], class_to_idx
