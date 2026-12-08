# VisionDraw CNN Training

This folder contains a small CNN training pipeline for four Quick, Draw! sketch classes:
`heart`, `circle`, `square`, and `triangle`.

## 1. Create a separate training environment (recommended)

From the `VisionDraw` project folder:

```bash
python3 -m venv ai_venv
source ai_venv/bin/activate
python -m pip install --upgrade pip
pip install torch numpy opencv-python
```

This keeps the existing MediaPipe/OpenCV environment untouched.

## 2. Run training

```bash
python train_model.py
```

Default: 10,000 samples per class, 8 epochs. It downloads the four `.npy` class files into `data/quickdraw/`, then creates:
`models/visiondraw_cnn_best.pt`

For a quicker smoke test:

```bash
python train_model.py --samples-per-class 2000 --epochs 2
```

For a larger run:

```bash
python train_model.py --samples-per-class 20000 --epochs 12
```

## 3. Test prediction after training

`predictor.py` provides `VisionDrawPredictor`. It expects a black canvas with a bright drawing, matching VisionDraw's canvas format.

```python
from predictor import VisionDrawPredictor
predictor = VisionDrawPredictor()
label, confidence = predictor.predict(canvas)
print(label, confidence)
```

Only correct a shape when confidence is sufficiently high (start testing around 0.80); otherwise preserve the user's original stroke.

## Important

- The reported test accuracy is on a held-out part of the Quick, Draw! dataset, not a guarantee of accuracy on webcam-generated strokes.
- Quick, Draw! sketches are small 28x28 bitmap drawings. Webcam strokes may differ; real-app testing and threshold tuning are required.
- The CNN predicts a class. The VisionDraw application still needs to draw a clean geometric template in the original stroke's bounding box after a high-confidence prediction.
- Keep `visiondraw_v2.py` and `visiondraw_smart.py` as backups until the integrated version has been tested.
