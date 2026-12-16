"""Offline integration test for VisionDraw's 50-class predictor."""
import json
from pathlib import Path

import numpy as np
from predictor import VisionDrawPredictor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "geometric_shapes"
MODEL = ROOT / "models" / "visiondraw_geometric_50_best.pt"

def main():
    if not MODEL.exists():
        raise FileNotFoundError(f"Checkpoint missing: {MODEL}")

    images = np.load(DATA / "images.npy", mmap_mode="r")
    labels = np.load(DATA / "labels.npy", mmap_mode="r")
    classes_map = json.loads((DATA / "classes.json").read_text(encoding="utf-8"))
    classes = [classes_map[str(i)] for i in range(len(classes_map))]

    # Match the held-out test partition used by train_geometric_model.py (seed 42).
    indices = np.random.default_rng(42).permutation(len(images))
    test_indices = indices[int(len(images) * 0.90):]
    rng = np.random.default_rng(2026)
    chosen = rng.choice(test_indices, size=min(500, len(test_indices)), replace=False)

    predictor = VisionDrawPredictor(model_path=MODEL)
    print(f"[INFO] Device: {predictor.device}")
    print(f"[INFO] Classes: {len(predictor.classes)}")
    print(f"[INFO] Evaluating {len(chosen)} held-out synthetic images...")

    correct = 0
    failed = 0
    mistakes = {}
    for n, idx in enumerate(chosen, 1):
        image = np.array(images[idx], copy=True)
        true_label = classes[int(labels[idx])]
        predicted, confidence, _ = predictor.predict_with_details(image)
        if predicted == true_label:
            correct += 1
        else:
            failed += 1
            key = (true_label, predicted or "NO_PREDICTION")
            mistakes[key] = mistakes.get(key, 0) + 1

        if n % 100 == 0 or n == len(chosen):
            print(f"[PROGRESS] {n}/{len(chosen)}")

    accuracy = correct / len(chosen) * 100
    print("\n========== OFFLINE INFERENCE RESULT ==========")
    print(f"Correct: {correct}/{len(chosen)}")
    print(f"Incorrect: {failed}/{len(chosen)}")
    print(f"Accuracy after app preprocessing: {accuracy:.2f}%")
    print("==============================================")

    if mistakes:
        print("\nMost common mismatches:")
        for (actual, predicted), count in sorted(mistakes.items(), key=lambda x: -x[1])[:15]:
            print(f"  {actual} -> {predicted}: {count}")

    if accuracy >= 95:
        print("\n[PASS] Predictor integration looks healthy.")
    else:
        print("\n[CHECK] Preprocessing mismatch likely; do not proceed to webcam yet.")

if __name__ == "__main__":
    main()
