"""Runtime shape recognizer integrating Traditional CV + (Quantized) ShapeCNN."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional, Tuple

import numpy as np
import torch

from cv_preprocessing import PreprocessResult, extract_drawing_roi
from shape_cnn import SHAPE_CLASSES, ShapeCNN

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


@dataclass
class RecognitionOutput:
    label: str
    confidence: float
    latency_ms: float
    bbox: Optional[Tuple[int, int, int, int]]
    edge_density: float
    fill_ratio: float
    model_variant: str


class ShapeRecognizer:
    """Loads the quantized INT8 model (or FP32 fallback) for canvas recognition."""

    def __init__(self, use_quantized: bool = True) -> None:
        self.classes = list(SHAPE_CLASSES)
        self.model_variant = "uninitialized"
        self.model: torch.nn.Module

        static_path = ARTIFACTS_DIR / "shape_cnn_int8_static.pt"
        fp32_path = ARTIFACTS_DIR / "shape_cnn_fp32.pth"

        if use_quantized and static_path.exists():
            self._configure_quant_engine()
            self.model = torch.jit.load(static_path, map_location="cpu")
            self.model.eval()
            self.model_variant = "INT8 Static PTQ"
        elif fp32_path.exists():
            ckpt = torch.load(fp32_path, map_location="cpu", weights_only=False)
            self.classes = list(ckpt.get("classes", SHAPE_CLASSES))
            net = ShapeCNN(num_classes=len(self.classes))
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.model = net
            self.model_variant = "FP32"
        else:
            raise FileNotFoundError(
                "No trained model found in artifacts/. Run train_shape_cnn.py first."
            )

    @staticmethod
    def _configure_quant_engine() -> None:
        supported = list(torch.backends.quantized.supported_engines)
        for preferred in ("onednn", "fbgemm", "qnnpack"):
            if preferred in supported:
                torch.backends.quantized.engine = preferred
                return

    def predict_canvas(self, canvas: np.ndarray) -> Optional[RecognitionOutput]:
        """Preprocess canvas with traditional CV and classify the drawn shape."""
        t0 = time.perf_counter()
        prep: PreprocessResult = extract_drawing_roi(canvas, target_size=32)
        if prep.bbox is None:
            return None

        tensor = torch.from_numpy(prep.roi_tensor[np.newaxis, np.newaxis, :, :])
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            idx = int(probs.argmax().item())
            conf = float(probs[idx].item())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RecognitionOutput(
            label=self.classes[idx],
            confidence=conf,
            latency_ms=elapsed_ms,
            bbox=prep.bbox,
            edge_density=prep.edge_density,
            fill_ratio=prep.fill_ratio,
            model_variant=self.model_variant,
        )
