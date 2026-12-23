"""
Offline validation of all 50 VisionDraw shape templates.
Run from the project root:
    python test_shape_renderer.py
No webcam is required.
"""
from pathlib import Path
import cv2
import numpy as np
import torch
from predictor import DEFAULT_MODEL_PATH
from visiondraw_ai import _shape_template, get_shape_render_points

ROOT = Path(__file__).resolve().parent
CHECKPOINT = DEFAULT_MODEL_PATH
PREVIEW = ROOT / "models" / "geometric_50_renderer_preview.png"

def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    classes = list(checkpoint.get("classes", []))
    if len(classes) != 50:
        raise RuntimeError(f"Expected 50 classes, found {len(classes)}")

    cell_w = cell_h = 180
    cols = 5
    rows = int(np.ceil(len(classes) / cols))
    preview = np.full((rows * cell_h, cols * cell_w, 3), 245, dtype=np.uint8)
    sample_stroke = [(35, 35), (145, 35), (145, 145), (35, 145), (35, 35)]
    passed, failed = [], []

    for index, name in enumerate(classes):
        try:
            templates = _shape_template(name)
            if not templates:
                raise ValueError("No contours returned")
            for contour in templates:
                contour = np.asarray(contour)
                if contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3:
                    raise ValueError(f"Invalid contour shape: {contour.shape}")
                if not np.isfinite(contour).all():
                    raise ValueError("Contour contains NaN/Inf")

            rendered = get_shape_render_points(name, sample_stroke)
            if rendered is None or rendered[0] != "MULTI":
                raise ValueError(f"Unexpected render result: {rendered}")

            x0, y0 = (index % cols) * cell_w, (index // cols) * cell_h
            panel = preview[y0:y0 + cell_h, x0:x0 + cell_w]
            for contour in rendered[1]:
                shifted = contour.copy()
                shifted[:, 0] = np.clip(shifted[:, 0] - 35 + 20, 0, cell_w - 1)
                shifted[:, 1] = np.clip(shifted[:, 1] - 35 + 45, 0, cell_h - 1)
                cv2.polylines(panel, [shifted.reshape(-1, 1, 2)], True,
                              (30, 30, 30), 2, cv2.LINE_AA)
            cv2.putText(panel, name, (8, 165), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (20, 20, 20), 1, cv2.LINE_AA)
            passed.append(name)
        except Exception as exc:
            failed.append((name, str(exc)))

    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PREVIEW), preview)
    print("\\n========== SHAPE RENDERER TEST ==========")
    print(f"Classes in checkpoint : {len(classes)}")
    print(f"Passed                : {len(passed)}")
    print(f"Failed                : {len(failed)}")
    for name, error in failed:
        print(f"[FAIL] {name}: {error}")
    print(f"Preview saved         : {PREVIEW}")
    print("=========================================")
    if failed:
        raise SystemExit(1)
    print("[PASS] All 50 shape templates returned valid render contours.")

if __name__ == "__main__":
    main()
