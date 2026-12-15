"""Traditional Computer Vision preprocessing pipeline for VisionDraw (LO1.1).

Extracts normalized 32x32 grayscale ROIs and geometric/edge features from raw
BGR/RGB drawing canvases using OpenCV when available, with a pure NumPy/SciPy/PIL
fallback so the pipeline runs identically in headless evaluation environments.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False


@dataclass
class PreprocessResult:
    """Output of the traditional CV preprocessing pipeline."""

    roi_tensor: np.ndarray  # shape (32, 32), float32 in [0.0, 1.0]
    bbox: Optional[Tuple[int, int, int, int]]  # (x1, y1, x2, y2) in source image
    edge_density: float
    aspect_ratio: float
    fill_ratio: float
    stages: Dict[str, np.ndarray]


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR/RGB or 2D image into high-contrast uint8 grayscale.

    Uses channel-wise maximum so colored strokes (red/blue/green/yellow) drawn
    on a black canvas retain full intensity instead of darkening under luma weights.
    """
    if image.ndim == 2:
        return image.astype(np.uint8)
    if image.ndim == 3 and image.shape[2] >= 3:
        return np.max(image[:, :, :3], axis=2).astype(np.uint8)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def gaussian_blur(gray: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Apply Gaussian smoothing to reduce stroke jitter and pixel noise."""
    if HAS_CV2:
        return cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigmaX=sigma)
    blurred = ndimage.gaussian_filter(gray.astype(np.float32), sigma=sigma)
    return np.clip(blurred, 0, 255).astype(np.uint8)


def otsu_threshold(gray: np.ndarray) -> Tuple[int, np.ndarray]:
    """Compute Otsu threshold and return (threshold_value, binary_mask_uint8)."""
    if int(gray.max()) == 0:
        return 0, np.zeros_like(gray, dtype=np.uint8)

    if HAS_CV2:
        thresh_val, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return int(thresh_val), binary

    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    sum_total = np.dot(np.arange(256, dtype=np.float64), hist)

    sum_bg = 0.0
    weight_bg = 0.0
    max_var = -1.0
    best_thresholds = []

    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between_var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

        if between_var > max_var + 1e-9:
            max_var = between_var
            best_thresholds = [t]
        elif abs(between_var - max_var) <= 1e-9:
            best_thresholds.append(t)

    best_thresh = int(round(sum(best_thresholds) / len(best_thresholds))) if best_thresholds else 0
    binary = np.where(gray > best_thresh, 255, 0).astype(np.uint8)
    return best_thresh, binary


def morphological_cleanup(binary: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Bridge small stroke breaks and thicken thin air-drawn lines."""
    if HAS_CV2:
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        return cv2.dilate(closed, kernel, iterations=1)

    mask = binary > 0
    structure = np.ones((kernel_size, kernel_size), dtype=bool)
    closed = ndimage.binary_closing(mask, structure=structure)
    dilated = ndimage.binary_dilation(closed, structure=structure)
    return (dilated.astype(np.uint8)) * 255


def sobel_edge_map(gray: np.ndarray) -> np.ndarray:
    """Compute normalized Sobel gradient magnitude map (uint8 0..255)."""
    if HAS_CV2:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
    else:
        gray_f = gray.astype(np.float32)
        gx = ndimage.sobel(gray_f, axis=1)
        gy = ndimage.sobel(gray_f, axis=0)
        mag = np.hypot(gx, gy)

    max_val = float(mag.max())
    if max_val > 0:
        mag = (mag / max_val) * 255.0
    return np.clip(mag, 0, 255).astype(np.uint8)


def _filter_small_components(binary: np.ndarray, min_area: int) -> np.ndarray:
    """Remove isolated noise specks smaller than min_area pixels."""
    if HAS_CV2:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        cleaned = np.zeros_like(binary)
        for idx in range(1, num_labels):
            if stats[idx, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == idx] = 255
        return cleaned

    labeled, num_features = ndimage.label(binary > 0)
    if num_features == 0:
        return np.zeros_like(binary, dtype=np.uint8)
    counts = np.bincount(labeled.ravel())
    keep = counts >= min_area
    keep[0] = False
    return (keep[labeled].astype(np.uint8)) * 255


def _resize_gray(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize 2D uint8 array to (width, height)."""
    if HAS_CV2:
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    pil_img = Image.fromarray(img, mode="L")
    return np.array(pil_img.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)


def extract_drawing_roi(
    image: np.ndarray,
    target_size: int = 32,
    min_area: int = 20,
    pad_ratio: float = 0.15,
) -> PreprocessResult:
    """Run full traditional CV pipeline and return normalized 32x32 ROI + features."""
    gray = to_grayscale(image)
    blurred = gaussian_blur(gray, kernel_size=5, sigma=1.0)
    _, binary = otsu_threshold(blurred)
    cleaned = morphological_cleanup(binary, kernel_size=3)
    filtered = _filter_small_components(cleaned, min_area=min_area)
    edges = sobel_edge_map(blurred)

    ys, xs = np.where(filtered > 0)
    if len(xs) == 0 or len(ys) == 0:
        empty = np.zeros((target_size, target_size), dtype=np.float32)
        return PreprocessResult(
            roi_tensor=empty,
            bbox=None,
            edge_density=0.0,
            aspect_ratio=0.0,
            fill_ratio=0.0,
            stages={
                "gray": gray,
                "blurred": blurred,
                "binary": binary,
                "morph": filtered,
                "edges": edges,
                "roi": (empty * 255).astype(np.uint8),
            },
        )

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    crop = filtered[y1 : y2 + 1, x1 : x2 + 1]
    crop_edges = edges[y1 : y2 + 1, x1 : x2 + 1]

    crop_h, crop_w = crop.shape
    aspect_ratio = float(crop_w) / max(1.0, float(crop_h))
    fill_ratio = float(np.count_nonzero(crop)) / float(crop_h * crop_w)
    edge_density = float(np.count_nonzero(crop_edges > 50)) / float(crop_h * crop_w)

    # Pad to a square canvas while preserving the drawing's aspect ratio
    side = max(crop_h, crop_w)
    pad = max(2, int(round(side * pad_ratio)))
    square_size = side + 2 * pad
    square = np.zeros((square_size, square_size), dtype=np.uint8)

    y_off = (square_size - crop_h) // 2
    x_off = (square_size - crop_w) // 2
    square[y_off : y_off + crop_h, x_off : x_off + crop_w] = crop

    resized = _resize_gray(square, (target_size, target_size))
    roi_tensor = (resized.astype(np.float32)) / 255.0

    return PreprocessResult(
        roi_tensor=roi_tensor,
        bbox=(x1, y1, x2, y2),
        edge_density=edge_density,
        aspect_ratio=aspect_ratio,
        fill_ratio=fill_ratio,
        stages={
            "gray": gray,
            "blurred": blurred,
            "binary": binary,
            "morph": filtered,
            "edges": edges,
            "roi": resized,
        },
    )
