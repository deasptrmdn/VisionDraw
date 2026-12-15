"""
Inference helper for VisionDraw.
Preprocesses a black-background, colored/white-stroke canvas using the
traditional CV preprocessing pipeline and predicts one of:
heart, circle, square, triangle.

This helper does not alter the drawing canvas. The main VisionDraw app should
only replace a sketch with a clean shape when confidence is high.
"""
from pathlib import Path
from typing import Optional, Tuple

import warnings

import cv2
import numpy as np
import torch
from torch import nn

from cv_preprocessing import PreprocessResult, extract_drawing_roi

CLASSES = ["heart", "circle", "square", "triangle"]
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "visiondraw_cnn_best.pt"
)
DEFAULT_INT8_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "visiondraw_cnn_int8.pt"
)


class SketchCNN(nn.Module):
    """CNN architecture matching train_model.py checkpoints."""

    def __init__(self, num_classes=4):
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

    def forward(self, x):
        return self.classifier(self.features(x))


class VisionDrawPredictor:
    def __init__(self, model_path=None, device=None, backend: str = "fp32"):
        requested_backend = str(backend).lower()
        if requested_backend not in ("fp32", "int8"):
            raise ValueError(f"Unsupported backend '{backend}'; expected 'fp32' or 'int8'.")

        if requested_backend == "int8":
            int8_path = Path(model_path) if model_path is not None else DEFAULT_INT8_MODEL_PATH
            if int8_path.exists():
                supported = list(torch.backends.quantized.supported_engines)
                for preferred in ("onednn", "fbgemm", "qnnpack"):
                    if preferred in supported:
                        torch.backends.quantized.engine = preferred
                        break
                self.device = torch.device("cpu")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    self.model = torch.jit.load(str(int8_path), map_location="cpu")
                self.classes = list(CLASSES)
                self.image_size = 28
                self.model_path = int8_path
                self.backend = "int8"
                self.model.eval()
                return
            print(f"[WARN] INT8 model not found at {int8_path}; falling back to FP32.")
            model_path = None

        resolved_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if device is not None:
            self.device = torch.device(device)
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.model = SketchCNN().to(self.device)
        checkpoint = torch.load(
            resolved_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.classes = checkpoint.get("classes", CLASSES)
        self.image_size = int(checkpoint.get("image_size", 28))
        self.model_path = resolved_path
        self.backend = "fp32"
        self.model.eval()

    @staticmethod
    def preprocess_with_details(
        canvas,
        target_size: int = 28,
        min_area: int = 20,
        pad_ratio: float = 0.15,
    ) -> Tuple[Optional[torch.Tensor], PreprocessResult]:
        """Run traditional CV ROI extraction and convert to a (1, 1, H, W) tensor."""
        result = extract_drawing_roi(
            canvas,
            target_size=target_size,
            min_area=min_area,
            pad_ratio=pad_ratio,
        )
        if result.bbox is None:
            return None, result
        tensor = torch.from_numpy(result.roi_tensor).unsqueeze(0).unsqueeze(0)
        return tensor, result

    @staticmethod
    def preprocess(canvas, target_size: int = 28) -> Optional[torch.Tensor]:
        tensor, _ = VisionDrawPredictor.preprocess_with_details(
            canvas, target_size=target_size
        )
        return tensor

    def predict_with_details(
        self, canvas
    ) -> Tuple[Optional[str], float, PreprocessResult]:
        """Predict shape class along with confidence and CV preprocessing details."""
        tensor, cv_result = self.preprocess_with_details(
            canvas, target_size=self.image_size
        )
        if tensor is None:
            return None, 0.0, cv_result
        with torch.no_grad():
            logits = self.model(tensor.to(self.device))
            probabilities = torch.softmax(logits, dim=1)[0]
        index = int(torch.argmax(probabilities).item())
        return self.classes[index], float(probabilities[index].item()), cv_result

    def predict(self, canvas):
        label, confidence, _ = self.predict_with_details(canvas)
        return label, confidence

    def predict_stroke(
        self,
        stroke_image: np.ndarray,
        stroke_points=None,
        confidence_threshold: float = 0.80,
        heart_threshold: float = 0.60,
    ) -> Tuple[Optional[str], float, PreprocessResult]:
        """Classify an isolated stroke with gap-closing and upright-rotation TTA for hearts."""
        work_img = stroke_image.copy()
        is_near_closed = True
        if stroke_points is not None and len(stroke_points) >= 8:
            pts = np.asarray(stroke_points, dtype=np.int32)
            _, _, w, h = cv2.boundingRect(pts)
            pts_f = pts.astype(np.float32)
            k = max(1, len(pts_f) // 4)
            dmat = np.linalg.norm(
                pts_f[:k, None, :] - pts_f[-k:, :][None, :, :], axis=2
            )
            loop_gap = float(dmat.min())
            is_near_closed = loop_gap <= 0.40 * max(w, h)
            gap = float(np.linalg.norm(pts_f[0] - pts_f[-1]))
            if gap <= 0.35 * max(w, h):
                p0 = tuple(int(v) for v in pts[0])
                p1 = tuple(int(v) for v in pts[-1])
                cv2.line(work_img, p0, p1, (255, 255, 255), 6, cv2.LINE_AA)

        label, conf, cv_res = self.predict_with_details(work_img)
        if label == "heart":
            if conf >= confidence_threshold:
                return "heart", conf, cv_res
            if conf >= heart_threshold and has_heart_cleft(cv_res.stages["morph"]):
                return "heart", conf, cv_res

        if label in ("square", "triangle") and conf >= confidence_threshold:
            return label, conf, cv_res

        # Check small rotations to catch slightly tilted hand-drawn hearts
        # (which upright CNN often confuses with "circle")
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
            return "heart", best_h_conf, best_h_res

        # Promote small/smoothed hearts that CNN mislabels as circle or low-confidence
        # when the silhouette clearly has a heart top-cleft and bottom taper.
        if is_near_closed and label in ("circle", "heart", None):
            if has_heart_cleft(cv_res.stages["morph"], min_dip=0.07, max_taper=0.70):
                return "heart", max(conf, heart_threshold), cv_res
            for ang in (-20.0, 20.0):
                rot_img = _rotate_stroke_image(work_img, ang)
                _, rot_res = self.preprocess_with_details(
                    rot_img, target_size=self.image_size
                )
                if has_heart_cleft(
                    rot_res.stages["morph"], min_dip=0.07, max_taper=0.70
                ):
                    return "heart", max(conf, heart_threshold), rot_res

        if label is not None and conf >= confidence_threshold:
            return label, conf, cv_res

        return None, conf, cv_res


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
