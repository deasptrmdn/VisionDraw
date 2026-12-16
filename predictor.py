"""VisionDraw inference for the 50-class geometric CNN, with legacy 4-class fallback."""
from pathlib import Path
import math
import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
GEOMETRIC_MODEL_PATH = ROOT / "models" / "visiondraw_geometric_50_mixed_best.pt"
LEGACY_MODEL_PATH = ROOT / "models" / "visiondraw_cnn_best.pt"
DEFAULT_MODEL_PATH = GEOMETRIC_MODEL_PATH if GEOMETRIC_MODEL_PATH.exists() else LEGACY_MODEL_PATH
DEFAULT_INT8_MODEL_PATH = ROOT / "models" / "visiondraw_cnn_int8.pt"
LEGACY_CLASSES = ["heart", "circle", "square", "triangle"]
CLASSES = LEGACY_CLASSES


class SketchCNN(nn.Module):
    """Original 4-class architecture retained for old checkpoints."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.25), nn.Linear(96, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.15), nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class GeometricCNN(nn.Module):
    """Must exactly match train_geometric_model.py."""
    def __init__(self, num_classes=50):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1, bias=False), nn.BatchNorm2d(192),
            nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.25), nn.Linear(192, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.15), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class VisionDrawPredictor:
    def __init__(self, model_path=None, device=None, backend="fp32"):
        self.backend = "fp32"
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
        self.is_geometric = len(self.classes) == 50 or checkpoint.get("model_name") == "GeometricCNN"

        if self.is_geometric:
            self.model = GeometricCNN(num_classes=len(self.classes))
        else:
            self.model = SketchCNN(num_classes=len(self.classes))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()
        self.model_path = requested

    @staticmethod
    def _gray(image):
        if image.ndim == 2:
            return image.astype(np.uint8)
        if image.ndim == 3 and image.shape[2] >= 3:
            return np.max(image[:, :, :3], axis=2).astype(np.uint8)
        raise ValueError(f"Unsupported image shape: {image.shape}")

    def preprocess_with_details(self, image, target_size=None):
        """
        Preprocess both native 64x64 dataset samples and large app canvases.

        Training images are 64x64 white outlines on black, with the shape
        occupying roughly two-thirds of the frame. For a live canvas, isolate
        the complete white stroke and place its bounding box on a black 64x64
        canvas with the same approximate occupancy.
        """
        size = int(target_size or self.image_size)
        gray = self._gray(image)

        if gray.shape == (size, size):
            # Preserve the training samples pixel-for-pixel.
            resized = gray.copy()
            bbox = (0, 0, size - 1, size - 1)
            binary = gray.copy()
            cleaned = gray.copy()
        else:
            # App input is a white stroke on a black canvas. A fixed low
            # threshold preserves antialiased edges without Otsu instability.
            _, mask = cv2.threshold(gray, 16, 255, cv2.THRESH_BINARY)

            # Remove only tiny isolated noise. Keep every meaningful component
            # because classes such as ring and hexagram can contain multiple
            # disconnected/overlapping contours.
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            cleaned = np.zeros_like(mask)
            for component in range(1, count):
                if stats[component, cv2.CC_STAT_AREA] >= 2:
                    cleaned[labels == component] = 255

            ys, xs = np.where(cleaned > 0)
            if len(xs) == 0:
                empty = np.zeros((size, size), dtype=np.uint8)
                return None, {
                    "gray": gray,
                    "binary": mask,
                    "morph": cleaned,
                    "roi": empty,
                    "bbox": None,
                    "edge_density": 0.0,
                    "fill_ratio": 0.0,
                }

            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            crop = cleaned[y1:y2 + 1, x1:x2 + 1]
            crop_h, crop_w = crop.shape

            # The synthetic training shapes typically span about 60–70% of
            # the 64x64 frame. Match that scale after extracting the stroke.
            target_extent = int(round(size * 0.66))
            scale = target_extent / float(max(crop_h, crop_w))
            new_w = max(1, int(round(crop_w * scale)))
            new_h = max(1, int(round(crop_h * scale)))
            interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            fitted = cv2.resize(crop, (new_w, new_h), interpolation=interpolation)

            # Center the resized stroke on the same black canvas convention
            # used by the training generator.
            resized = np.zeros((size, size), dtype=np.uint8)
            ox = (size - new_w) // 2
            oy = (size - new_h) // 2
            resized[oy:oy + new_h, ox:ox + new_w] = fitted
            bbox = (x1, y1, x2, y2)
            binary = mask

        tensor_array = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        edge_density = float(np.count_nonzero(cv2.Canny(resized, 50, 150))) / float(max(1, size * size))
        fill_ratio = float(np.count_nonzero(resized)) / float(max(1, size * size))
        details = {
            "gray": gray,
            "binary": binary,
            "morph": cleaned,
            "roi": resized,
            "bbox": bbox,
            "edge_density": edge_density,
            "fill_ratio": fill_ratio,
        }
        return torch.from_numpy(tensor_array).unsqueeze(0).unsqueeze(0), details

    def predict_with_details(self, image):
        tensor, details = self.preprocess_with_details(image)
        if tensor is None:
            return None, 0.0, details
        with torch.inference_mode():
            logits = self.model(tensor.to(self.device))
            probs = torch.softmax(logits.float(), dim=1)[0]
        idx = int(torch.argmax(probs).item())
        return self.classes[idx], float(probs[idx].item()), details

    def predict(self, image):
        label, confidence, _ = self.predict_with_details(image)
        return label, confidence

    def predict_stroke(self, stroke_image, stroke_points=None,
                       confidence_threshold=0.65, heart_threshold=0.60):
        # 50-class model is not mixed with the old heart-specific heuristics.
        label, confidence, details = self.predict_with_details(stroke_image)
        threshold = confidence_threshold
        if label == "heart":
            threshold = min(threshold, heart_threshold)
        if label is not None and confidence >= threshold:
            return label, confidence, details
        return None, confidence, details
