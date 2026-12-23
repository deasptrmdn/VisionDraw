"""
Inference helper for VisionDraw.
Supports both the 50-class GeometricCNN (64x64) and the legacy 4-class
SketchCNN (28x28), with FP32 and INT8 Static PTQ backends and full LO1
PreprocessResult stages for debugging and telemetry.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import warnings

import cv2
import numpy as np
import torch
import torch.nn as nn

from cv_preprocessing import (
    PreprocessResult,
    extract_drawing_roi,
    gaussian_blur,
    otsu_threshold,
    sobel_edge_map,
    to_grayscale,
)
from shape_presets import ALL_PRESETS

ROOT = Path(__file__).resolve().parent
GEOMETRIC_MODEL_PATH = ROOT / "models" / "visiondraw_geometric_50_mixed_best.pt"
GEOMETRIC_INT8_MODEL_PATH = ROOT / "models" / "visiondraw_geometric_50_int8.pt"
LEGACY_MODEL_PATH = ROOT / "models" / "visiondraw_cnn_best.pt"
DEFAULT_INT8_MODEL_PATH = ROOT / "models" / "visiondraw_cnn_int8.pt"
DEFAULT_MODEL_PATH = (
    GEOMETRIC_MODEL_PATH if GEOMETRIC_MODEL_PATH.exists() else LEGACY_MODEL_PATH
)

LEGACY_CLASSES = ["heart", "circle", "square", "triangle"]
CLASSES = LEGACY_CLASSES


class SketchCNN(nn.Module):
    """Original 4-class architecture retained for old checkpoints."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1),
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class GeometricCNN(nn.Module):
    """50-class geometric CNN matching train_geometric_model.py."""

    def __init__(self, num_classes: int = 50) -> None:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _select_quantized_engine() -> None:
    supported = list(torch.backends.quantized.supported_engines)
    for preferred in ("onednn", "fbgemm", "qnnpack"):
        if preferred in supported:
            torch.backends.quantized.engine = preferred
            return


class VisionDrawPredictor:
    def __init__(self, model_path=None, device=None, backend: str = "fp32") -> None:
        requested_backend = str(backend).lower()
        if requested_backend not in ("fp32", "int8"):
            raise ValueError(
                f"Unsupported backend '{backend}'; expected 'fp32' or 'int8'."
            )

        self.normalization = None

        if requested_backend == "int8":
            int8_path, classes, image_size, is_geometric = self._resolve_int8_target(
                model_path
            )
            if int8_path is not None and int8_path.exists():
                _select_quantized_engine()
                self.device = torch.device("cpu")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    self.model = torch.jit.load(str(int8_path), map_location="cpu")
                self.classes = list(classes)
                self.image_size = int(image_size)
                self.is_geometric = bool(is_geometric)
                self.normalization = (
                    {"mean": 0.5, "std": 0.5} if self.is_geometric else None
                )
                self.model_path = int8_path
                self.backend = "int8"
                self.model.eval()
                return
            print(
                f"[WARN] INT8 model not found ({int8_path}); falling back to FP32."
            )
            if model_path is not None and "int8" in Path(model_path).name.lower():
                model_path = None

        requested = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not requested.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {requested}")

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        checkpoint = torch.load(requested, map_location="cpu", weights_only=False)
        self.classes = list(checkpoint.get("classes", LEGACY_CLASSES))
        self.image_size = int(checkpoint.get("image_size", 28))
        self.normalization = checkpoint.get("normalization")
        self.is_geometric = (
            len(self.classes) == 50
            or checkpoint.get("model_name") == "GeometricCNN"
        )

        if self.is_geometric:
            self.model = GeometricCNN(num_classes=len(self.classes))
        else:
            self.model = SketchCNN(num_classes=len(self.classes))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()
        self.model_path = requested
        self.backend = "fp32"

    @staticmethod
    def _resolve_int8_target(
        model_path,
    ) -> Tuple[Optional[Path], List[str], int, bool]:
        if model_path is None:
            if GEOMETRIC_INT8_MODEL_PATH.exists():
                return GEOMETRIC_INT8_MODEL_PATH, ALL_PRESETS, 64, True
            if DEFAULT_INT8_MODEL_PATH.exists():
                return DEFAULT_INT8_MODEL_PATH, LEGACY_CLASSES, 28, False
            return GEOMETRIC_INT8_MODEL_PATH, ALL_PRESETS, 64, True

        req = Path(model_path)
        name_low = req.name.lower()
        if "visiondraw_cnn_best" in name_low or "visiondraw_cnn_int8" in name_low:
            target = DEFAULT_INT8_MODEL_PATH if "best" in name_low else req
            return target, LEGACY_CLASSES, 28, False
        if "int8" in name_low and req.exists():
            is_geo = "geometric" in name_low or "50" in name_low
            return req, (ALL_PRESETS if is_geo else LEGACY_CLASSES), (64 if is_geo else 28), is_geo
        return GEOMETRIC_INT8_MODEL_PATH, ALL_PRESETS, 64, True

    def preprocess_with_details(
        self,
        image: np.ndarray,
        target_size: Optional[int] = None,
        min_area: Optional[int] = None,
        pad_ratio: float = 0.15,
    ) -> Tuple[Optional[torch.Tensor], PreprocessResult]:
        """Run traditional CV stages + ROI extraction and return (tensor, PreprocessResult)."""
        size = int(target_size or self.image_size)

        if not self.is_geometric:
            eff_min = 20 if min_area is None else int(min_area)
            cv_res = extract_drawing_roi(
                image,
                target_size=size,
                min_area=eff_min,
                pad_ratio=pad_ratio,
            )
            if cv_res.bbox is None:
                return None, cv_res
            tensor = torch.from_numpy(cv_res.roi_tensor).unsqueeze(0).unsqueeze(0)
            return tensor, cv_res

        gray = to_grayscale(image)
        blurred = gaussian_blur(gray, kernel_size=5, sigma=1.0)
        edges = sobel_edge_map(blurred)

        if gray.shape == (size, size):
            resized = gray.copy()
            binary = gray.copy()
            cleaned = gray.copy()
            bbox = (0, 0, size - 1, size - 1)
            aspect_ratio = 1.0
        else:
            otsu_val, _ = otsu_threshold(gray)
            thresh = max(16, otsu_val // 2) if int(gray.max()) > 64 else 16
            _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)

            eff_min = 2 if min_area is None else int(min_area)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            cleaned = np.zeros_like(mask)
            for component in range(1, count):
                if stats[component, cv2.CC_STAT_AREA] >= eff_min:
                    cleaned[labels == component] = 255

            ys, xs = np.where(cleaned > 0)
            if len(xs) == 0:
                empty_f = np.zeros((size, size), dtype=np.float32)
                empty_u8 = np.zeros((size, size), dtype=np.uint8)
                return None, PreprocessResult(
                    roi_tensor=empty_f,
                    bbox=None,
                    edge_density=0.0,
                    aspect_ratio=0.0,
                    fill_ratio=0.0,
                    stages={
                        "gray": gray,
                        "blurred": blurred,
                        "binary": mask,
                        "morph": cleaned,
                        "edges": edges,
                        "roi": empty_u8,
                    },
                )

            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            crop = cleaned[y1 : y2 + 1, x1 : x2 + 1]
            crop_h, crop_w = crop.shape
            aspect_ratio = float(crop_w) / max(1.0, float(crop_h))

            target_extent = int(round(size * 0.66))
            scale = target_extent / float(max(crop_h, crop_w))
            new_w = max(1, int(round(crop_w * scale)))
            new_h = max(1, int(round(crop_h * scale)))
            interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            fitted = cv2.resize(crop, (new_w, new_h), interpolation=interpolation)

            resized = np.zeros((size, size), dtype=np.uint8)
            ox = (size - new_w) // 2
            oy = (size - new_h) // 2
            resized[oy : oy + new_h, ox : ox + new_w] = fitted
            bbox = (x1, y1, x2, y2)
            binary = mask

        roi_float = resized.astype(np.float32) / 255.0
        tensor_array = (roi_float - 0.5) / 0.5
        edge_density = float(np.count_nonzero(cv2.Canny(resized, 50, 150))) / float(
            max(1, size * size)
        )
        fill_ratio = float(np.count_nonzero(resized)) / float(max(1, size * size))

        cv_res = PreprocessResult(
            roi_tensor=roi_float,
            bbox=bbox,
            edge_density=edge_density,
            aspect_ratio=aspect_ratio,
            fill_ratio=fill_ratio,
            stages={
                "gray": gray,
                "blurred": blurred,
                "binary": binary,
                "morph": cleaned,
                "edges": edges,
                "roi": resized,
            },
        )
        return torch.from_numpy(tensor_array).unsqueeze(0).unsqueeze(0), cv_res

    def preprocess(
        self, canvas: np.ndarray, target_size: Optional[int] = None
    ) -> Optional[torch.Tensor]:
        tensor, _ = self.preprocess_with_details(canvas, target_size=target_size)
        return tensor

    def predict_top_k(
        self, image: np.ndarray, k: int = 3
    ) -> Tuple[List[Tuple[str, float]], PreprocessResult]:
        """Return top-k (class_name, probability) predictions and PreprocessResult."""
        tensor, cv_res = self.preprocess_with_details(
            image, target_size=self.image_size
        )
        if tensor is None:
            return [], cv_res
        with torch.inference_mode():
            logits = self.model(tensor.to(self.device))
            probs = torch.softmax(logits.float(), dim=1)[0]
        top_n = min(max(1, int(k)), len(self.classes))
        values, indices = torch.topk(probs, k=top_n)
        top_k = [
            (self.classes[int(idx.item())], float(val.item()))
            for val, idx in zip(values, indices)
        ]
        return top_k, cv_res

    def predict_with_details(
        self, canvas: np.ndarray
    ) -> Tuple[Optional[str], float, PreprocessResult]:
        """Predict shape class along with confidence and CV preprocessing details."""
        top_k, cv_res = self.predict_top_k(canvas, k=1)
        if not top_k:
            return None, 0.0, cv_res
        return top_k[0][0], top_k[0][1], cv_res

    def predict(self, canvas: np.ndarray) -> Tuple[Optional[str], float]:
        label, confidence, _ = self.predict_with_details(canvas)
        return label, confidence

    def predict_stroke_top_k(
        self,
        stroke_image: np.ndarray,
        stroke_points=None,
        confidence_threshold: Optional[float] = None,
        heart_threshold: float = 0.60,
        k: int = 3,
    ) -> Tuple[Optional[str], float, PreprocessResult, List[Tuple[str, float]]]:
        """Classify an isolated stroke and also return top-k candidate classes."""
        if self.is_geometric:
            eff_thresh = 0.65 if confidence_threshold is None else float(confidence_threshold)
            top_k, cv_res = self.predict_top_k(stroke_image, k=k)
            if not top_k:
                return None, 0.0, cv_res, []
            label, conf = top_k[0]
            threshold = min(eff_thresh, heart_threshold) if label == "heart" else eff_thresh
            if conf >= threshold:
                return label, conf, cv_res, top_k
            return None, conf, cv_res, top_k

        # Legacy 4-class SketchCNN path with gap-closing, rotation TTA, and heart cleft check
        eff_thresh = 0.80 if confidence_threshold is None else float(confidence_threshold)
        work_img = stroke_image.copy()
        is_near_closed = True
        if stroke_points is not None and len(stroke_points) >= 8:
            pts = np.asarray(stroke_points, dtype=np.int32)
            _, _, w, h = cv2.boundingRect(pts)
            pts_f = pts.astype(np.float32)
            n_seg = max(1, len(pts_f) // 4)
            dmat = np.linalg.norm(
                pts_f[:n_seg, None, :] - pts_f[-n_seg:, :][None, :, :], axis=2
            )
            loop_gap = float(dmat.min())
            is_near_closed = loop_gap <= 0.40 * max(w, h)
            gap = float(np.linalg.norm(pts_f[0] - pts_f[-1]))
            if gap <= 0.35 * max(w, h):
                p0 = tuple(int(v) for v in pts[0])
                p1 = tuple(int(v) for v in pts[-1])
                cv2.line(work_img, p0, p1, (255, 255, 255), 6, cv2.LINE_AA)

        top_k, cv_res = self.predict_top_k(work_img, k=k)
        label, conf = top_k[0] if top_k else (None, 0.0)

        if label == "heart":
            if conf >= eff_thresh:
                return "heart", conf, cv_res, top_k
            if conf >= heart_threshold and has_heart_cleft(cv_res.stages["morph"]):
                return "heart", conf, cv_res, top_k

        if label in ("square", "triangle") and conf >= eff_thresh:
            return label, conf, cv_res, top_k

        best_h_conf = conf if label == "heart" else 0.0
        best_h_res = cv_res
        for ang in (-25.0, -15.0, 15.0, 25.0):
            rot_img = _rotate_stroke_image(work_img, ang)
            r_lbl, r_conf, r_res = self.predict_with_details(rot_img)
            if (
                r_lbl == "heart"
                and r_conf > best_h_conf
                and has_heart_cleft(r_res.stages["morph"])
            ):
                best_h_conf = r_conf
                best_h_res = r_res

        if best_h_conf >= max(heart_threshold, 0.65) and has_heart_cleft(
            best_h_res.stages["morph"]
        ):
            merged_top = [("heart", best_h_conf)] + [
                (lbl, c) for lbl, c in top_k if lbl != "heart"
            ]
            return "heart", best_h_conf, best_h_res, merged_top[:k]

        if is_near_closed and label in ("circle", "heart", None):
            if has_heart_cleft(cv_res.stages["morph"], min_dip=0.07, max_taper=0.70):
                promoted_conf = max(conf, heart_threshold)
                merged_top = [("heart", promoted_conf)] + [
                    (lbl, c) for lbl, c in top_k if lbl != "heart"
                ]
                return "heart", promoted_conf, cv_res, merged_top[:k]
            for ang in (-20.0, 20.0):
                rot_img = _rotate_stroke_image(work_img, ang)
                _, rot_res = self.preprocess_with_details(
                    rot_img, target_size=self.image_size
                )
                if has_heart_cleft(
                    rot_res.stages["morph"], min_dip=0.07, max_taper=0.70
                ):
                    promoted_conf = max(conf, heart_threshold)
                    merged_top = [("heart", promoted_conf)] + [
                        (lbl, c) for lbl, c in top_k if lbl != "heart"
                    ]
                    return "heart", promoted_conf, rot_res, merged_top[:k]

        if label is not None and conf >= eff_thresh:
            return label, conf, cv_res, top_k

        return None, conf, cv_res, top_k

    def predict_stroke(
        self,
        stroke_image: np.ndarray,
        stroke_points=None,
        confidence_threshold: Optional[float] = None,
        heart_threshold: float = 0.60,
    ) -> Tuple[Optional[str], float, PreprocessResult]:
        """Classify an isolated stroke (returns 3-tuple for backward compatibility)."""
        label, conf, cv_res, _ = self.predict_stroke_top_k(
            stroke_image,
            stroke_points=stroke_points,
            confidence_threshold=confidence_threshold,
            heart_threshold=heart_threshold,
            k=3,
        )
        return label, conf, cv_res


def _rotate_stroke_image(stroke_image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a BGR/gray stroke image around its non-zero bounding box center."""
    if angle_deg == 0:
        return stroke_image
    intensity = (
        np.max(stroke_image[:, :, :3], axis=2)
        if stroke_image.ndim == 3
        else stroke_image
    )
    nz = cv2.findNonZero((intensity > 0).astype(np.uint8))
    if nz is None:
        return stroke_image
    x, y, w, h = cv2.boundingRect(nz)
    cx, cy = x + w / 2.0, y + h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    return cv2.warpAffine(
        stroke_image,
        mat,
        (stroke_image.shape[1], stroke_image.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderValue=(0, 0, 0),
    )


def has_heart_cleft(
    morph_mask: np.ndarray,
    min_dip: float = 0.05,
    max_taper: float = 0.80,
) -> bool:
    """Return True if the outer silhouette shows a heart's top cleft dip and bottom taper."""
    contours, _ = cv2.findContours(
        morph_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return False
    cnt = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(cnt)
    if bw < 15 or bh < 15:
        return False

    filled = np.zeros((bh, bw), dtype=np.uint8)
    shifted = cnt.copy()
    shifted[:, 0, 0] -= bx
    shifted[:, 0, 1] -= by
    cv2.drawContours(filled, [shifted], -1, 255, -1)

    top_y = np.full(bw, float(bh), dtype=np.float32)
    for col_idx in range(bw):
        ys = np.where(filled[:, col_idx] > 0)[0]
        if len(ys) > 0:
            top_y[col_idx] = float(ys[0])

    l1 = int(0.08 * bw)
    l2 = max(l1 + 1, int(0.46 * bw))
    r1 = int(0.54 * bw)
    r2 = max(r1 + 1, int(0.92 * bw))
    x_l = l1 + int(np.argmin(top_y[l1:l2]))
    x_r = r1 + int(np.argmin(top_y[r1:r2]))
    valley = float(np.max(top_y[x_l : x_r + 1]))
    peak_ref = max(float(top_y[x_l]), float(top_y[x_r]))
    top_dip = (valley - peak_ref) / max(float(bh), 1.0)

    u1, u2 = int(0.20 * bh), max(int(0.20 * bh) + 1, int(0.45 * bh))
    b1, b2 = int(0.75 * bh), max(int(0.75 * bh) + 1, int(0.92 * bh))
    upper_w = float(np.mean(np.sum(filled[u1:u2, :] > 0, axis=1)))
    lower_w = float(np.mean(np.sum(filled[b1:b2, :] > 0, axis=1)))
    taper = lower_w / max(upper_w, 1.0)
    return top_dip >= min_dip and taper <= max_taper
