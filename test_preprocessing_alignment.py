"""
Checks whether large-canvas preprocessing produces predictions consistent
with the same synthetic samples supplied directly as 64x64 training images.

Run from project root:
    python test_preprocessing_alignment.py
"""
from pathlib import Path
import json
import cv2
import numpy as np
import torch

from predictor import VisionDrawPredictor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "geometric_shapes"
CHECKPOINT = ROOT / "models" / "visiondraw_geometric_50_best.pt"

def main():
    for path in (DATA / "images.npy", DATA / "labels.npy", DATA / "classes.json", CHECKPOINT):
        if not path.exists():
            raise FileNotFoundError(path)

    images = np.load(DATA / "images.npy", mmap_mode="r")
    labels = np.load(DATA / "labels.npy", mmap_mode="r")
    classes_map = json.loads((DATA / "classes.json").read_text(encoding="utf-8"))
    classes = [classes_map[str(i)] for i in range(len(classes_map))]

    predictor = VisionDrawPredictor(model_path=str(CHECKPOINT))
    rng = np.random.default_rng(123)
    selected = []
    per_class = min(100, int(np.bincount(np.asarray(labels), minlength=50).min()))
    for class_id in range(50):
        indices = np.flatnonzero(np.asarray(labels) == class_id)
        selected.extend(rng.choice(indices, size=per_class, replace=False).tolist())

    same = 0
    original_correct = 0
    transformed_correct = 0
    total = len(selected)
    examples = []

    for n, idx in enumerate(selected, 1):
        sample = np.array(images[idx], dtype=np.uint8, copy=True)
        true_label = classes[int(labels[idx])]

        # Direct 64x64 path (the exact training representation).
        direct_label, direct_conf = predictor.predict(sample)

        # Simulate a larger camera canvas containing the same white-on-black
        # sample. Upscale with linear interpolation before live preprocessing.
        enlarged = cv2.resize(sample, (512, 512), interpolation=cv2.INTER_CUBIC)
        canvas = np.zeros((600, 800), dtype=np.uint8)
        canvas[40:552, 144:656] = enlarged
        live_label, live_conf, _ = predictor.predict_with_details(canvas)

        same += int(direct_label == live_label)
        original_correct += int(direct_label == true_label)
        transformed_correct += int(live_label == true_label)

        if direct_label != live_label and len(examples) < 20:
            examples.append(
                f"{true_label}: direct={direct_label} ({direct_conf:.2f}), "
                f"canvas={live_label} ({live_conf:.2f})"
            )

        if n % 250 == 0:
            print(f"[PROGRESS] {n}/{total}")

    print("\\n====== PREPROCESSING ALIGNMENT TEST ======")
    print(f"Samples tested             : {total}")
    print(f"Direct 64x64 accuracy      : {original_correct/total*100:.2f}%")
    print(f"Large-canvas accuracy      : {transformed_correct/total*100:.2f}%")
    print(f"Prediction agreement       : {same/total*100:.2f}%")
    print("Examples of disagreements:")
    for item in examples:
        print(" -", item)
    print("==========================================")
    print("NOTE: This tests preprocessing consistency on synthetic data, not human sketches.")

if __name__ == "__main__":
    main()
