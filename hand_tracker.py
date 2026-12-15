"""MediaPipe hand tracking adapter compatible with both Legacy Solutions and Tasks API."""

from pathlib import Path
import time
from typing import Any, List, Optional

import cv2
import mediapipe as mp
import numpy as np

MODEL_TASK_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"


class HandTracker:
    """Unified wrapper supporting mp.solutions.hands and mp.tasks.vision.HandLandmarker."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        self._use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        self._last_timestamp_ms = -1

        if self._use_solutions:
            self._mp_hands = mp.solutions.hands
            self._mp_drawing = mp.solutions.drawing_utils
            self._detector = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._connections = None
            self.backend = "mediapipe.solutions.hands"
        else:
            if not MODEL_TASK_PATH.exists():
                raise FileNotFoundError(
                    f"Missing MediaPipe task model: {MODEL_TASK_PATH}"
                )
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(MODEL_TASK_PATH)
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)
            self._connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
            self.backend = "mediapipe.tasks.HandLandmarker"

    def detect_and_draw(
        self, frame_bgr: np.ndarray, rgb_frame: np.ndarray
    ) -> Optional[List[Any]]:
        """Detect primary hand landmarks, draw connections on frame_bgr, and return landmarks."""
        if self._use_solutions:
            results = self._detector.process(rgb_frame)
            if not results.multi_hand_landmarks:
                return None
            hand_landmarks = results.multi_hand_landmarks[0]
            self._mp_drawing.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                self._mp_hands.HAND_CONNECTIONS,
            )
            return hand_landmarks.landmark

        now_ms = int(time.monotonic() * 1000)
        timestamp_ms = max(self._last_timestamp_ms + 1, now_ms)
        self._last_timestamp_ms = timestamp_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self._detector.detect_for_video(mp_image, timestamp_ms)
        if not results.hand_landmarks:
            return None

        landmarks = results.hand_landmarks[0]
        height, width, _ = frame_bgr.shape
        pts = [
            (
                max(0, min(width - 1, int(lm.x * width))),
                max(0, min(height - 1, int(lm.y * height))),
            )
            for lm in landmarks
        ]

        for conn in self._connections:
            cv2.line(frame_bgr, pts[conn.start], pts[conn.end], (220, 220, 220), 2)
        for pt in pts:
            cv2.circle(frame_bgr, pt, 4, (0, 128, 255), -1)

        return landmarks

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
