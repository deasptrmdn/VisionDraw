"""
Inference helper for VisionDraw.
Preprocesses a black-background, white-stroke canvas and predicts one of:
heart, circle, square, triangle.

This helper does not alter the drawing canvas. The main VisionDraw app should
only replace a sketch with a clean shape when confidence is high.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

CLASSES = ["heart", "circle", "square", "triangle"]


class SketchCNN(nn.Module):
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
    def __init__(self, model_path="models/visiondraw_cnn_best.pt", device=None):
        self.device = torch.device(
            device or ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.model = SketchCNN().to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.classes = checkpoint.get("classes", CLASSES)
        self.model.eval()

    @staticmethod
    def preprocess(canvas):
        # Canvas in VisionDraw is black background with colored strokes.
        if canvas.ndim == 3:
            gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        else:
            gray = canvas.copy()

        _, binary = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
        points = cv2.findNonZero(binary)
        if points is None:
            return None

        x, y, w, h = cv2.boundingRect(points)
        crop = binary[y:y+h, x:x+w]

        # Preserve aspect ratio and center the sketch on a square canvas.
        side = max(w, h)
        pad = max(4, int(side * 0.15))
        side += 2 * pad
        square = np.zeros((side, side), dtype=np.uint8)
        ox = (side - w) // 2
        oy = (side - h) // 2
        square[oy:oy+h, ox:ox+w] = crop
        resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)
        return tensor.unsqueeze(0).unsqueeze(0)

    def predict(self, canvas):
        tensor = self.preprocess(canvas)
        if tensor is None:
            return None, 0.0
        with torch.no_grad():
            logits = self.model(tensor.to(self.device))
            probabilities = torch.softmax(logits, dim=1)[0]
        index = int(torch.argmax(probabilities).item())
        return self.classes[index], float(probabilities[index].item())
