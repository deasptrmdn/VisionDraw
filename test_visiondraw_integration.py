"""
End-to-end offline smoke test for VisionDraw:
stroke points -> recognize_shape -> CNN predictor -> render template.
No webcam required.

Run from the project root:
    python test_visiondraw_integration.py
"""
from pathlib import Path
import cv2
import numpy as np
import torch

import visiondraw_ai as app
from predictor import VisionDrawPredictor

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "visiondraw_geometric_50_best.pt"
OUTPUT = ROOT / "models" / "integration_smoke_test.png"

def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {CHECKPOINT}")

    app.cnn_predictor = VisionDrawPredictor(model_path=str(CHECKPOINT))
    app.canvas = np.zeros((480, 640, 3), dtype=np.uint8)

    classes = list(app.cnn_predictor.classes)
    cols, cell_w, cell_h = 5, 180, 145
    rows = int(np.ceil(len(classes) / cols))
    preview = np.full((rows * cell_h, cols * cell_w, 3), 248, dtype=np.uint8)

    passed, failed = 0, []
    for i, class_name in enumerate(classes):
        try:
            templates = app._shape_template(class_name)
            if not templates:
                raise ValueError("Template returned no contours")

            # Use the primary contour as a simulated hand-drawn stroke.
            contour = np.asarray(templates[0], dtype=np.float32)
            if len(contour) < 3:
                raise ValueError("Template contour is too short")

            # Scale the canonical template into a centered 160x160 region.
            pts = contour.copy()
            pts[:, 0] = 240 + (pts[:, 0] - 100) * 0.85
            pts[:, 1] = 160 + (pts[:, 1] - 100) * 0.85
            stroke_points = np.round(pts).astype(int).tolist()

            predicted, confidence, details = app.recognize_shape(
                stroke_points, thickness=7
            )
            if not np.isfinite(confidence):
                raise ValueError(f"Invalid confidence: {confidence}")
            if predicted is not None and predicted not in classes:
                raise ValueError(f"Unknown predicted class: {predicted}")

            # Exercise the render dispatch using the model's actual prediction.
            shown_label = predicted if predicted is not None else "not_recognized"
            if predicted is not None:
                rendered = app.get_shape_render_points(predicted, stroke_points)
                if rendered is None or rendered[0] != "MULTI":
                    raise ValueError(f"Invalid renderer output for {predicted}")

                x0, y0 = (i % cols) * cell_w, (i // cols) * cell_h
                panel = preview[y0:y0 + cell_h, x0:x0 + cell_w]
                for contour_out in rendered[1]:
                    local = contour_out.copy()
                    local[:, 0] = np.clip(local[:, 0] - 240 + 10, 0, cell_w - 1)
                    local[:, 1] = np.clip(local[:, 1] - 160 + 12, 0, 105)
                    cv2.polylines(panel, [local.reshape(-1, 1, 2)], True,
                                  (25, 25, 25), 2, cv2.LINE_AA)

            x0, y0 = (i % cols) * cell_w, (i // cols) * cell_h
            panel = preview[y0:y0 + cell_h, x0:x0 + cell_w]
            caption = f"{class_name[:12]} -> {shown_label[:12]}"
            cv2.putText(panel, caption, (5, 128), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (15, 15, 15), 1, cv2.LINE_AA)
            cv2.putText(panel, f"{confidence:.2f}", (5, 142-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1, cv2.LINE_AA)
            passed += 1
        except Exception as exc:
            failed.append((class_name, str(exc)))

    cv2.imwrite(str(OUTPUT), preview)
    print("\\n====== VISIONDRAW INTEGRATION SMOKE TEST ======")
    print(f"Tested input templates : {len(classes)}")
    print(f"Pipeline completed     : {passed}")
    print(f"Failures                : {len(failed)}")
    for name, error in failed:
        print(f"[FAIL] {name}: {error}")
    print(f"Preview                 : {OUTPUT}")
    print("==============================================")
    if failed:
        raise SystemExit(1)
    print("[PASS] CNN recognition and renderer dispatch completed for all 50 inputs.")
    print("NOTE: This validates pipeline execution, not real-world sketch accuracy.")

if __name__ == "__main__":
    main()
