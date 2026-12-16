"""
Per-class diagnostic for VisionDraw preprocessing.
Run from project root:
    python test_preprocessing_per_class.py

Reports direct-vs-canvas accuracy and most common canvas confusions per class.
No webcam required.
"""
from pathlib import Path
import json
from collections import Counter, defaultdict

import cv2
import numpy as np
from predictor import VisionDrawPredictor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "geometric_shapes"
CHECKPOINT = ROOT / "models" / "visiondraw_geometric_50_best.pt"

def main():
    required = [
        DATA / "images.npy", DATA / "labels.npy",
        DATA / "classes.json", CHECKPOINT
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    images = np.load(DATA / "images.npy", mmap_mode="r")
    labels = np.load(DATA / "labels.npy", mmap_mode="r")
    class_map = json.loads((DATA / "classes.json").read_text(encoding="utf-8"))
    classes = [class_map[str(i)] for i in range(len(class_map))]
    predictor = VisionDrawPredictor(model_path=str(CHECKPOINT))

    rng = np.random.default_rng(2026)
    samples_per_class = min(100, min(np.bincount(np.asarray(labels), minlength=50)))
    stats = defaultdict(lambda: {"n": 0, "direct_ok": 0, "canvas_ok": 0, "agree": 0})
    confusions = defaultdict(Counter)

    total = 0
    for class_id, class_name in enumerate(classes):
        indices = np.flatnonzero(np.asarray(labels) == class_id)
        chosen = rng.choice(indices, size=samples_per_class, replace=False)

        for idx in chosen:
            sample = np.array(images[idx], dtype=np.uint8, copy=True)
            direct_label, _ = predictor.predict(sample)

            enlarged = cv2.resize(sample, (512, 512), interpolation=cv2.INTER_CUBIC)
            canvas = np.zeros((600, 800), dtype=np.uint8)
            canvas[40:552, 144:656] = enlarged
            canvas_label, canvas_conf, _ = predictor.predict_with_details(canvas)

            row = stats[class_name]
            row["n"] += 1
            row["direct_ok"] += int(direct_label == class_name)
            row["canvas_ok"] += int(canvas_label == class_name)
            row["agree"] += int(direct_label == canvas_label)
            if canvas_label != class_name:
                confusions[class_name][canvas_label or "NOT_RECOGNIZED"] += 1
            total += 1

        print(f"[PROGRESS] {class_id + 1}/50: {class_name}")

    direct_correct = sum(v["direct_ok"] for v in stats.values())
    canvas_correct = sum(v["canvas_ok"] for v in stats.values())
    agreement = sum(v["agree"] for v in stats.values())

    print("\\n========== PER-CLASS PREPROCESSING DIAGNOSTIC ==========")
    print(f"Samples: {total}")
    print(f"Direct accuracy : {direct_correct / total * 100:.2f}%")
    print(f"Canvas accuracy : {canvas_correct / total * 100:.2f}%")
    print(f"Agreement       : {agreement / total * 100:.2f}%")
    print("\\nLowest canvas accuracy classes:")
    ranked = sorted(stats.items(), key=lambda item: item[1]["canvas_ok"] / item[1]["n"])
    for name, row in ranked[:15]:
        acc = row["canvas_ok"] / row["n"] * 100
        common = confusions[name].most_common(2)
        common_text = ", ".join(f"{label} ({count})" for label, count in common) or "none"
        print(f"{name:22s} {acc:6.2f}%  | most confused with: {common_text}")
    print("========================================================")

if __name__ == "__main__":
    main()
