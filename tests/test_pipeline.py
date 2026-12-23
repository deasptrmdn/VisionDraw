"""Automated unit and integration tests for VisionDraw LO1-LO3 pipeline."""

import ast
import json
import py_compile
import random
import subprocess
import sys
from types import SimpleNamespace
import unittest
from pathlib import Path

from unittest.mock import patch

import cv2
import numpy as np
import torch

from cv_preprocessing import (
    extract_drawing_roi,
    gaussian_blur,
    morphological_cleanup,
    otsu_threshold,
    sobel_edge_map,
    to_grayscale,
)
from hand_tracker import DetectedHand, HandTracker
from iot_bridge import IoTBridge
from predictor import LEGACY_MODEL_PATH, VisionDrawPredictor, has_heart_cleft
from shape_cnn import SHAPE_CLASSES, ShapeCNN, synthesize_shape_image
from shape_presets import (
    ALL_PRESETS,
    PRESET_CATEGORIES,
    draw_trace_guide,
    get_shape_template,
    render_presets_gallery,
    render_shape_in_bbox,
)
from shape_recognizer import ShapeRecognizer
import visiondraw_ai

REPO_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_DIR / "artifacts"


class TestVisionDrawPipeline(unittest.TestCase):
    def test_grayscale_preserves_colored_strokes(self) -> None:
        img = np.zeros((40, 40, 3), dtype=np.uint8)
        img[10:20, 10:20] = (0, 0, 255)  # Pure red in BGR
        gray = to_grayscale(img)
        self.assertEqual(gray.shape, (40, 40))
        self.assertEqual(int(gray[15, 15]), 255)

    def test_gaussian_blur_smooths_impulse(self) -> None:
        gray = np.zeros((32, 32), dtype=np.uint8)
        gray[16, 16] = 255
        blurred = gaussian_blur(gray, kernel_size=5, sigma=1.0)
        self.assertLess(int(blurred[16, 16]), 255)
        self.assertGreater(int(blurred[16, 15]), 0)

    def test_otsu_threshold_separates_foreground(self) -> None:
        gray = np.full((32, 32), 15, dtype=np.uint8)
        gray[8:24, 8:24] = 200
        thresh, binary = otsu_threshold(gray)
        self.assertGreaterEqual(thresh, 15)
        self.assertLess(thresh, 200)
        self.assertEqual(int(binary[16, 16]), 255)
        self.assertEqual(int(binary[0, 0]), 0)

    def test_hand_tracker_initializes_and_handles_blank_frame(self) -> None:
        tracker = HandTracker(max_num_hands=1)
        try:
            bgr = np.zeros((120, 160, 3), dtype=np.uint8)
            rgb = np.zeros((120, 160, 3), dtype=np.uint8)
            self.assertIsNone(tracker.detect_and_draw(bgr, rgb))
        finally:
            tracker.close()

    def test_otsu_blank_image_returns_zero_mask(self) -> None:
        blank = np.zeros((32, 32), dtype=np.uint8)
        thresh, binary = otsu_threshold(blank)
        self.assertEqual(thresh, 0)
        self.assertEqual(int(binary.max()), 0)

    def test_morphological_cleanup_bridges_single_pixel_gap(self) -> None:
        binary = np.zeros((20, 20), dtype=np.uint8)
        binary[10, 4:9] = 255
        binary[10, 10:15] = 255
        cleaned = morphological_cleanup(binary, kernel_size=3)
        self.assertEqual(int(cleaned[10, 9]), 255)

    def test_sobel_edge_map_detects_step_edge(self) -> None:
        gray = np.zeros((32, 32), dtype=np.uint8)
        gray[:, 16:] = 255
        edges = sobel_edge_map(gray)
        self.assertGreater(int(edges[:, 15:17].max()), 200)
        self.assertEqual(int(edges[:, 0].max()), 0)

    def test_extract_roi_blank_canvas(self) -> None:
        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        res = extract_drawing_roi(blank, target_size=32)
        self.assertIsNone(res.bbox)
        self.assertEqual(res.roi_tensor.shape, (32, 32))
        self.assertEqual(float(res.roi_tensor.max()), 0.0)

    def test_extract_roi_filters_tiny_noise_and_crops_shape(self) -> None:
        rng = random.Random(123)
        img = synthesize_shape_image("triangle", rng, canvas_size=160)
        res = extract_drawing_roi(img, target_size=32)
        self.assertIsNotNone(res.bbox)
        self.assertEqual(res.roi_tensor.shape, (32, 32))
        self.assertGreater(res.edge_density, 0.0)
        self.assertGreater(res.fill_ratio, 0.0)

    def test_shape_cnn_forward_output_shape(self) -> None:
        net = ShapeCNN(num_classes=len(SHAPE_CLASSES))
        x = torch.zeros(2, 1, 32, 32)
        out = net(x)
        self.assertEqual(tuple(out.shape), (2, len(SHAPE_CLASSES)))

    def test_trained_artifacts_and_benchmark_exist(self) -> None:
        self.assertTrue((ARTIFACTS_DIR / "shape_cnn_fp32.pth").exists())
        self.assertTrue((ARTIFACTS_DIR / "shape_cnn_int8_static.pt").exists())
        bench_file = ARTIFACTS_DIR / "benchmark_results.json"
        self.assertTrue(bench_file.exists())
        data = json.loads(bench_file.read_text(encoding="utf-8"))
        self.assertEqual(len(data["results"]), 4)
        for row in data["results"]:
            self.assertGreaterEqual(row["accuracy_pct"], 90.0)

    def test_recognizer_predicts_all_shape_classes(self) -> None:
        rec = ShapeRecognizer(use_quantized=True)
        rng = random.Random(999)
        for cls_name in SHAPE_CLASSES:
            img = synthesize_shape_image(cls_name, rng, canvas_size=160)
            out = rec.predict_canvas(img)
            self.assertIsNotNone(out)
            assert out is not None
            self.assertEqual(out.label, cls_name)
            self.assertGreater(out.confidence, 0.70)

    def test_recognizer_returns_none_on_blank_canvas(self) -> None:
        rec = ShapeRecognizer(use_quantized=True)
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertIsNone(rec.predict_canvas(blank))

    @staticmethod
    def _draw_webcam_scale_shape(shape_name: str, bgr_color: tuple[int, int, int]) -> np.ndarray:
        canvas = np.zeros((320, 320, 3), dtype=np.uint8)
        thickness = 6
        if shape_name == "circle":
            cv2.circle(canvas, (160, 160), 85, bgr_color, thickness, cv2.LINE_AA)
        elif shape_name == "square":
            pts = np.array([[75, 75], [245, 75], [245, 245], [75, 245]], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], True, bgr_color, thickness, cv2.LINE_AA)
        elif shape_name == "triangle":
            pts = np.array([[160, 65], [255, 245], [65, 245]], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], True, bgr_color, thickness, cv2.LINE_AA)
        elif shape_name == "heart":
            t = np.linspace(0, 2 * np.pi, 160, endpoint=False)
            x = 16 * (np.sin(t) ** 3)
            y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
            pts = np.column_stack([160 + x * 5.8, 160 + y * 5.8]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], True, bgr_color, thickness, cv2.LINE_AA)
        else:
            raise ValueError(f"Unknown shape: {shape_name}")
        return canvas

    def test_friend_cnn_predictor_uses_cv_preprocessing_on_all_classes(self) -> None:
        predictor = VisionDrawPredictor(model_path=LEGACY_MODEL_PATH)
        palette = [(0, 0, 255), (255, 100, 0)]  # RED and BLUE BGR strokes
        for shape_name in ("heart", "circle", "square", "triangle"):
            for color in palette:
                img = self._draw_webcam_scale_shape(shape_name, color)
                label, conf, cv_result = predictor.predict_with_details(img)
                self.assertIsNotNone(cv_result.bbox)
                self.assertEqual(cv_result.roi_tensor.shape, (28, 28))
                self.assertGreater(cv_result.edge_density, 0.0)
                self.assertGreater(cv_result.fill_ratio, 0.0)
                self.assertEqual(label, shape_name)
                self.assertGreaterEqual(conf, 0.80)

    def test_friend_cnn_predictor_blank_and_noise_speck(self) -> None:
        predictor = VisionDrawPredictor(model_path=LEGACY_MODEL_PATH)
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        label, conf = predictor.predict(blank)
        self.assertIsNone(label)
        self.assertEqual(conf, 0.0)

        speck = np.zeros((240, 320, 3), dtype=np.uint8)
        speck[100:102, 100:102] = (255, 255, 255)
        tensor_speck, cv_result = predictor.preprocess_with_details(speck, min_area=40)
        self.assertIsNone(tensor_speck)
        self.assertIsNone(cv_result.bbox)

        # Dim background noise far from a bright stroke should be suppressed by Otsu
        noisy_circle = self._draw_webcam_scale_shape("circle", (0, 0, 255))
        noisy_circle[10:15, 10:15] = (30, 30, 30)
        lbl, conf, cv_noisy = predictor.predict_with_details(noisy_circle)
        self.assertEqual(lbl, "circle")
        self.assertGreaterEqual(conf, 0.80)
        self.assertIsNotNone(cv_noisy.bbox)
        assert cv_noisy.bbox is not None
        self.assertGreater(cv_noisy.bbox[0], 40)

    def test_visiondraw_ai_syntax_and_no_legacy_mediapipe(self) -> None:
        ai_path = REPO_DIR / "visiondraw_ai.py"
        py_compile.compile(str(ai_path), doraise=True)
        source = ai_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_modules = set()
        imported_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported_modules.add(node.module)
                for alias in node.names:
                    imported_names.add(alias.name)
        self.assertIn("hand_tracker", imported_modules)
        self.assertIn("predictor", imported_modules)
        self.assertIn("HandTracker", imported_names)
        self.assertIn("VisionDrawPredictor", imported_names)
        self.assertNotIn("mp.solutions", source)

    @staticmethod
    def _human_v_heart_points(
        tilt: float = 0.0, gap: float = 0.0, w: float = 180.0, h: float = 190.0
    ) -> np.ndarray:
        rng = np.random.default_rng(42)
        dip = 0.22
        pts = []
        for s in np.linspace(0.0, 1.0, 25):
            p0 = np.array([0.0, -h * 0.5 + h * dip])
            p1 = np.array([-w * 0.22, -h * 0.62])
            p2 = np.array([-w * 0.55, -h * 0.35])
            p3 = np.array([-w * 0.48, -h * 0.02])
            pts.append((1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s**2 * p2 + s**3 * p3)
        for s in np.linspace(0.0, 1.0, 20):
            p0 = np.array([-w * 0.48, -h * 0.02])
            p1 = np.array([-w * 0.35, h * 0.25])
            p2 = np.array([-w * 0.08, h * 0.42])
            p3 = np.array([0.0, h * 0.5])
            pts.append((1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s**2 * p2 + s**3 * p3)
        for s in np.linspace(0.0, 1.0, 20):
            p0 = np.array([0.0, h * 0.5])
            p1 = np.array([w * 0.08, h * 0.42])
            p2 = np.array([w * 0.35, h * 0.25])
            p3 = np.array([w * 0.48, -h * 0.02])
            pts.append((1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s**2 * p2 + s**3 * p3)
        for s in np.linspace(0.0, 1.0 - gap, 25):
            p0 = np.array([w * 0.48, -h * 0.02])
            p1 = np.array([w * 0.55, -h * 0.35])
            p2 = np.array([w * 0.22, -h * 0.62])
            p3 = np.array([0.0, -h * 0.5 + h * dip])
            pts.append((1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s**2 * p2 + s**3 * p3)
        arr = np.asarray(pts, dtype=np.float32)
        rad = np.deg2rad(tilt)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype=np.float32)
        return arr @ rot.T + np.array([320.0, 240.0], dtype=np.float32) + rng.normal(0.0, 3.0, arr.shape).astype(np.float32)

    @staticmethod
    def _pointy_heart_points() -> np.ndarray:
        w, h = 170.0, 190.0
        pts = []
        for a in np.linspace(0.0, np.pi, 22):
            pts.append([-w * 0.25 + w * 0.25 * np.cos(a), -h * 0.25 - h * 0.25 * np.sin(a)])
        for s in np.linspace(0.0, 1.0, 18):
            pts.append([-w * 0.5 * (1.0 - s), -h * 0.25 * (1.0 - s) + h * 0.5 * s])
        for s in np.linspace(0.0, 1.0, 18):
            pts.append([w * 0.5 * s, h * 0.5 * (1.0 - s) - h * 0.25 * s])
        for a in np.linspace(0.0, np.pi, 22):
            pts.append([w * 0.25 + w * 0.25 * np.cos(a), -h * 0.25 - h * 0.25 * np.sin(a)])
        return np.asarray(pts, dtype=np.float32) + np.array([320.0, 240.0], dtype=np.float32)

    def test_heart_preset_recognizes_tilted_gapped_and_pointy_hearts(self) -> None:
        predictor = VisionDrawPredictor(model_path=LEGACY_MODEL_PATH)
        heart_variants = {
            "standard": self._human_v_heart_points(),
            "pointy": self._pointy_heart_points(),
            "tilt_pos20": self._human_v_heart_points(tilt=20.0),
            "tilt_neg20": self._human_v_heart_points(tilt=-20.0),
            "gap_25pct": self._human_v_heart_points(gap=0.25),
        }
        for name, pts in heart_variants.items():
            canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.polylines(canvas, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 255), 6, cv2.LINE_AA)
            label, conf, _ = predictor.predict_stroke(canvas, stroke_points=pts)
            self.assertEqual(label, "heart", msg=f"Heart variant '{name}' got '{label}' ({conf:.2f})")

        # Standard circle/square/triangle still work via predict_stroke
        for cls_name in ("circle", "square", "triangle"):
            img = self._draw_webcam_scale_shape(cls_name, (0, 0, 255))
            label, conf, _ = predictor.predict_stroke(img)
            self.assertEqual(label, cls_name)
            self.assertGreaterEqual(conf, 0.80)

        # Flat-top wide trapezium must not pass has_heart_cleft
        trap = np.zeros((480, 640, 3), dtype=np.uint8)
        trap_pts = np.array([[270, 160], [370, 160], [470, 300], [170, 300]], dtype=np.int32)
        cv2.polylines(trap, [trap_pts.reshape(-1, 1, 2)], True, (0, 0, 255), 6, cv2.LINE_AA)
        _, _, trap_res = predictor.predict_with_details(trap)
        self.assertFalse(has_heart_cleft(trap_res.stages["morph"]))

    def test_iot_bridge_disabled_is_noop(self) -> None:
        bridge = IoTBridge(enabled=False)
        self.assertFalse(
            bridge.publish_event("HEART", 0.95, 0.12, 0.16, 12.3, "fp32")
        )
        self.assertFalse(bridge.publish_telemetry(30.0, True, "fp32"))
        self.assertEqual(bridge.poll_commands(), [])
        bridge.close()

    def test_iot_bridge_payloads_and_offline_soft_fail(self) -> None:
        published = []

        class MockClient:
            def __init__(self) -> None:
                self.on_connect = None
                self.on_disconnect = None
                self.on_message = None

            def connect_async(self, host, port, keepalive=30) -> None:
                pass

            def loop_start(self) -> None:
                pass

            def loop_stop(self) -> None:
                pass

            def disconnect(self) -> None:
                pass

            def subscribe(self, topic, qos=0) -> None:
                pass

            def publish(self, topic, payload, qos=0) -> None:
                published.append((topic, json.loads(payload)))

        bridge = IoTBridge(device_id="edge_test", enabled=True, client_factory=MockClient)
        try:
            self.assertTrue(
                bridge.publish_event("HEART", 0.9412, 0.1234, 0.1654, 14.12, "int8")
            )
            self.assertTrue(bridge.publish_telemetry(29.8, True, "int8"))
            self.assertEqual(len(published), 2)
            evt_topic, evt = published[0]
            tel_topic, tel = published[1]
            self.assertEqual(evt_topic, "visiondraw/edge_test/events")
            self.assertEqual(evt["shape"], "HEART")
            self.assertEqual(evt["backend"], "int8")
            self.assertIn("inference_ms", evt)
            self.assertEqual(tel_topic, "visiondraw/edge_test/telemetry")
            self.assertIn("fps", tel)
            self.assertIn("cpu_pct", tel)
            self.assertIn("ram_mb", tel)
        finally:
            bridge.close()

        def failing_factory():
            raise OSError("network unreachable")

        offline = IoTBridge(enabled=True, client_factory=failing_factory)
        self.assertFalse(offline.publish_event("CIRCLE", 0.9, 0.1, 0.1, 10.0, "fp32"))
        offline.close()

    def test_iot_bridge_command_queue(self) -> None:
        class MockClient:
            def __init__(self) -> None:
                self.on_connect = None
                self.on_disconnect = None
                self.on_message = None

            def connect_async(self, host, port, keepalive=30) -> None:
                pass

            def loop_start(self) -> None:
                pass

            def loop_stop(self) -> None:
                pass

            def disconnect(self) -> None:
                pass

            def subscribe(self, topic, qos=0) -> None:
                pass

            def publish(self, topic, payload, qos=0) -> None:
                pass

        bridge = IoTBridge(enabled=True, client_factory=MockClient)
        try:
            bridge._on_message(None, None, SimpleNamespace(payload=b'{"action":"clear_canvas"}'))
            bridge._on_message(None, None, SimpleNamespace(payload=b'not-json'))
            bridge._on_message(None, None, SimpleNamespace(payload=b'{"action":"unknown_cmd"}'))
            bridge._on_message(None, None, SimpleNamespace(payload=b'{"action":"toggle_smart_shapes"}'))
            cmds = bridge.poll_commands()
            self.assertEqual([c["action"] for c in cmds], ["clear_canvas", "toggle_smart_shapes"])
            self.assertEqual(bridge.poll_commands(), [])
        finally:
            bridge.close()

    def test_predictor_fp32_and_int8_parity(self) -> None:
        fp32_pred = VisionDrawPredictor(model_path=LEGACY_MODEL_PATH, backend="fp32")
        int8_pred = VisionDrawPredictor(model_path=LEGACY_MODEL_PATH, backend="int8")
        self.assertEqual(fp32_pred.backend, "fp32")
        self.assertEqual(int8_pred.backend, "int8")
        for cls_name in ("heart", "circle", "square", "triangle"):
            img = self._draw_webcam_scale_shape(cls_name, (0, 0, 255))
            lbl_fp32, _ = fp32_pred.predict(img)
            lbl_int8, _ = int8_pred.predict(img)
            self.assertEqual(lbl_fp32, cls_name)
            self.assertEqual(lbl_int8, cls_name)

    def test_visiondraw_ai_cli_help_does_not_open_camera(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_DIR / "visiondraw_ai.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--iot", proc.stdout)
        self.assertIn("--backend", proc.stdout)
        self.assertIn("--edge-profile", proc.stdout)

    def test_heart_preset_handles_ema_rounded_and_small_hearts_without_breaking_circles(self) -> None:
        def apply_ema(pts: np.ndarray, alpha: float = 0.35) -> np.ndarray:
            out = [pts[0].copy()]
            s = pts[0].astype(np.float32).copy()
            for p in pts[1:]:
                s = alpha * p + (1.0 - alpha) * s
                out.append(s.copy())
            return np.asarray(out, dtype=np.float32)

        t_fast = np.linspace(0, 2 * np.pi, 35, endpoint=False)
        hx_f = 16.0 * (np.sin(t_fast) ** 3) * 5.5
        hy_f = -(13.0 * np.cos(t_fast) - 5.0 * np.cos(2 * t_fast) - 2.0 * np.cos(3 * t_fast) - np.cos(4 * t_fast)) * 5.5
        fast_ema_heart = apply_ema(np.column_stack([320.0 + hx_f, 240.0 + hy_f]).astype(np.float32))

        t_sm = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        hx_s = 16.0 * (np.sin(t_sm) ** 3) * 3.0
        hy_s = -(13.0 * np.cos(t_sm) - 5.0 * np.cos(2 * t_sm) - 2.0 * np.cos(3 * t_sm) - np.cos(4 * t_sm)) * 3.0
        small_heart = np.column_stack([320.0 + hx_s, 240.0 + hy_s]).astype(np.float32)

        t_sh = np.linspace(0, 2 * np.pi, 50, endpoint=False)
        hx_sh = 16.0 * (np.sin(t_sh) ** 3) * 5.5
        hy_sh = -(13.0 * np.cos(t_sh) - 5.0 * np.cos(2 * t_sh) - 2.0 * np.cos(3 * t_sh) - np.cos(4 * t_sh)) * 5.5
        hy_sh = np.where((np.abs(hx_sh) < 35.0) & (hy_sh < 0.0), hy_sh - 22.0, hy_sh)
        shallow_ema_heart = apply_ema(np.column_stack([320.0 + hx_sh, 240.0 + hy_sh]).astype(np.float32))

        rng = np.random.default_rng(7)
        t_c = np.linspace(0, 2 * np.pi, 45, endpoint=False)
        clean_circle = np.column_stack([320.0 + 85.0 * np.cos(t_c), 240.0 + 85.0 * np.sin(t_c)]).astype(np.float32)
        messy_ema_circle = apply_ema(
            np.column_stack([
                320.0 + 85.0 * np.cos(t_c) + rng.normal(0.0, 5.0, len(t_c)),
                240.0 + 85.0 * np.sin(t_c) + rng.normal(0.0, 5.0, len(t_c)),
            ]).astype(np.float32)
        )
        dented_circle = np.column_stack([
            320.0 + 85.0 * np.cos(t_c),
            240.0 + 85.0 * np.sin(t_c) + np.where((np.abs(np.cos(t_c)) < 0.25) & (np.sin(t_c) < -0.7), 15.0, 0.0),
        ]).astype(np.float32)

        for backend in ("fp32", "int8"):
            pred = VisionDrawPredictor(model_path=LEGACY_MODEL_PATH, backend=backend)
            for name, pts in (
                ("fast_ema_heart", fast_ema_heart),
                ("small_heart", small_heart),
                ("shallow_ema_heart", shallow_ema_heart),
            ):
                canvas = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.polylines(canvas, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 255), 6, cv2.LINE_AA)
                lbl, cf, _ = pred.predict_stroke(canvas, stroke_points=pts)
                self.assertEqual(lbl, "heart", msg=f"[{backend}] {name} got {lbl} ({cf:.2f})")

            for name, pts in (
                ("clean_circle", clean_circle),
                ("messy_ema_circle", messy_ema_circle),
                ("dented_circle", dented_circle),
            ):
                canvas = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.polylines(canvas, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 255), 6, cv2.LINE_AA)
                lbl, cf, _ = pred.predict_stroke(canvas, stroke_points=pts)
                self.assertEqual(lbl, "circle", msg=f"[{backend}] {name} got {lbl} ({cf:.2f})")

    def test_hand_tracker_multi_hand_and_presence_confidence(self) -> None:
        tracker = HandTracker(
            max_num_hands=2,
            min_detection_confidence=0.45,
            min_tracking_confidence=0.45,
            min_presence_confidence=0.45,
        )
        try:
            self.assertEqual(tracker.max_num_hands, 2)
            self.assertAlmostEqual(tracker.min_presence_confidence, 0.45)
            bgr = np.zeros((120, 160, 3), dtype=np.uint8)
            rgb = np.zeros((120, 160, 3), dtype=np.uint8)
            self.assertEqual(tracker.detect_hands_and_draw(bgr, rgb), [])
            self.assertIsNone(tracker.detect_and_draw(bgr, rgb))
        finally:
            tracker.close()

    @staticmethod
    def _make_pose_landmarks(
        index_angle_deg: float = -90.0,
        middle_extended: bool = False,
        index_extended: bool = True,
        forward_z: bool = False,
    ) -> list[SimpleNamespace]:
        lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
        rad = np.deg2rad(index_angle_deg)
        dx, dy = float(np.cos(rad)), float(np.sin(rad))

        if forward_z:
            # Pointing straight toward the camera (-z): 2D projection is foreshortened,
            # while 3D wrist distance clearly separates extended tip from PIP.
            lm[6] = SimpleNamespace(x=0.50, y=0.48, z=-0.09)
            lm[8] = SimpleNamespace(x=0.50, y=0.47, z=-0.16)
        elif index_extended:
            lm[6] = SimpleNamespace(x=0.5 + 0.10 * dx, y=0.5 + 0.10 * dy, z=0.0)
            lm[8] = SimpleNamespace(x=0.5 + 0.18 * dx, y=0.5 + 0.18 * dy, z=0.0)
        else:
            lm[6] = SimpleNamespace(x=0.5 + 0.10 * dx, y=0.5 + 0.10 * dy, z=0.0)
            lm[8] = SimpleNamespace(x=0.5 + 0.08 * dx, y=0.5 + 0.08 * dy, z=0.0)

        if middle_extended:
            lm[10] = SimpleNamespace(x=0.52 + 0.10 * dx, y=0.5 + 0.10 * dy, z=0.0)
            lm[12] = SimpleNamespace(x=0.52 + 0.18 * dx, y=0.5 + 0.18 * dy, z=0.0)
        else:
            # Curled/bent 90 degrees
            lm[10] = SimpleNamespace(x=0.52 + 0.10 * dx, y=0.5 + 0.10 * dy, z=0.0)
            lm[12] = SimpleNamespace(x=0.52 + 0.09 * dx, y=0.5 + 0.09 * dy, z=0.0)
        return lm

    def test_finger_extended_orientation_independent_and_forward_poses(self) -> None:
        # Upright (-90 deg), sideways (0 deg), 45 deg down (+45 deg), straight down (+90 deg)
        for angle in (-90.0, 0.0, 45.0, 90.0, 135.0):
            pose_draw = self._make_pose_landmarks(index_angle_deg=angle, middle_extended=False)
            self.assertTrue(visiondraw_ai.finger_extended(pose_draw, 8, 6))
            self.assertFalse(visiondraw_ai.finger_extended(pose_draw, 12, 10))
            self.assertEqual(visiondraw_ai.get_gesture(pose_draw), "DRAW")

            pose_pause = self._make_pose_landmarks(index_angle_deg=angle, middle_extended=True)
            self.assertEqual(visiondraw_ai.get_gesture(pose_pause), "PAUSE")

        # Pointing straight forward toward camera (-z)
        pose_fwd = self._make_pose_landmarks(forward_z=True, middle_extended=False)
        self.assertTrue(visiondraw_ai.finger_extended(pose_fwd, 8, 6))
        self.assertEqual(visiondraw_ai.get_gesture(pose_fwd), "DRAW")

        # Curled fist -> IDLE
        pose_idle = self._make_pose_landmarks(index_extended=False, middle_extended=False)
        self.assertEqual(visiondraw_ai.get_gesture(pose_idle), "IDLE")

    @staticmethod
    def _mock_detected_hand(wx: float, wy: float, handedness: str) -> DetectedHand:
        lm = [SimpleNamespace(x=wx, y=wy, z=0.0) for _ in range(21)]
        return DetectedHand(landmarks=lm, handedness=handedness, score=0.95)

    def test_match_hands_to_tracks_flips_duplicates_crossing_and_exit(self) -> None:
        active = {
            "Right": visiondraw_ai.HandDrawState(track_id="Right", handedness="Right", wrist=(0.25, 0.70)),
            "Left": visiondraw_ai.HandDrawState(track_id="Left", handedness="Left", wrist=(0.75, 0.70)),
        }

        # 1) Handedness flips on Right hand while moving slightly, plus duplicate "Left" labels
        dets_flip = [
            self._mock_detected_hand(0.27, 0.69, "Left"),
            self._mock_detected_hand(0.74, 0.71, "Left"),
        ]
        matched, disappeared = visiondraw_ai.match_hands_to_tracks(active, dets_flip)
        self.assertEqual(disappeared, [])
        by_tid = dict(matched)
        self.assertAlmostEqual(by_tid["Right"].landmarks[0].x, 0.27)
        self.assertAlmostEqual(by_tid["Left"].landmarks[0].x, 0.74)

        # 2) Two hands cross near each other -> handedness tie-breaker keeps identity
        active_cross = {
            "Right": visiondraw_ai.HandDrawState(track_id="Right", handedness="Right", wrist=(0.48, 0.60)),
            "Left": visiondraw_ai.HandDrawState(track_id="Left", handedness="Left", wrist=(0.52, 0.60)),
        }
        dets_cross = [
            self._mock_detected_hand(0.51, 0.60, "Right"),
            self._mock_detected_hand(0.49, 0.60, "Left"),
        ]
        matched_cross, disappeared_cross = visiondraw_ai.match_hands_to_tracks(active_cross, dets_cross)
        self.assertEqual(disappeared_cross, [])
        cross_map = dict(matched_cross)
        self.assertEqual(cross_map["Right"].handedness, "Right")
        self.assertEqual(cross_map["Left"].handedness, "Left")

        # 3) One hand leaves, and a new hand enters far away (> MAX_HAND_MATCH_DIST)
        dets_depart_and_new = [
            self._mock_detected_hand(0.26, 0.70, "Right"),
            self._mock_detected_hand(0.10, 0.20, "Left"),
        ]
        matched_dn, disappeared_dn = visiondraw_ai.match_hands_to_tracks(active, dets_depart_and_new)
        self.assertEqual(disappeared_dn, ["Left"])
        self.assertEqual({tid for tid, _ in matched_dn}, {"Right", "Left"})

        # 4) Duplicate labels from scratch get distinct track IDs
        fresh_dups, _ = visiondraw_ai.match_hands_to_tracks(
            {},
            [self._mock_detected_hand(0.2, 0.7, "Right"), self._mock_detected_hand(0.8, 0.7, "Right")],
        )
        self.assertEqual(len({tid for tid, _ in fresh_dups}), 2)

    def test_concurrent_two_hand_drawing_and_smart_shape_isolation(self) -> None:
        orig_canvas = visiondraw_ai.canvas
        orig_predictor = visiondraw_ai.cnn_predictor
        orig_shape_enabled = visiondraw_ai.state["shape_enabled"]
        orig_eraser = visiondraw_ai.state["eraser"]
        try:
            visiondraw_ai.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            visiondraw_ai.cnn_predictor = VisionDrawPredictor()
            visiondraw_ai.state["shape_enabled"] = True
            visiondraw_ai.state["eraser"] = False
            visiondraw_ai.is_eraser = False

            t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
            circle_pts = [(int(160 + 60 * np.cos(a)), int(240 + 60 * np.sin(a))) for a in t]
            layer_a = np.zeros_like(visiondraw_ai.canvas)
            cv2.polylines(
                layer_a,
                [np.asarray(circle_pts, dtype=np.int32).reshape(-1, 1, 2)],
                True,
                (0, 0, 255),
                6,
                cv2.LINE_AA,
            )
            hand_a = visiondraw_ai.HandDrawState(
                track_id="Right",
                handedness="Right",
                is_drawing=True,
                current_stroke=list(circle_pts),
                current_raw_stroke=list(circle_pts),
                stroke_layer=layer_a,
                stroke_color=(0, 0, 255),
                stroke_thickness=6,
            )

            line_pts = [(420 + i * 3, 180 + i * 3) for i in range(15)]
            layer_b = np.zeros_like(visiondraw_ai.canvas)
            cv2.polylines(
                layer_b,
                [np.asarray(line_pts, dtype=np.int32).reshape(-1, 1, 2)],
                False,
                (0, 200, 0),
                6,
                cv2.LINE_AA,
            )
            hand_b = visiondraw_ai.HandDrawState(
                track_id="Left",
                handedness="Left",
                is_drawing=True,
                current_stroke=list(line_pts),
                current_raw_stroke=list(line_pts),
                stroke_layer=layer_b,
                stroke_color=(0, 200, 0),
                stroke_thickness=6,
            )

            # Finish Hand A first: snaps circle onto canvas without touching Hand B's layer
            visiondraw_ai.finish_stroke(hand_a)
            self.assertFalse(hand_a.is_drawing)
            self.assertIsNone(hand_a.stroke_layer)
            self.assertEqual(visiondraw_ai.last_completed_shape, "CIRCLE")
            self.assertTrue(hand_b.is_drawing)
            self.assertGreater(int(hand_b.stroke_layer.max()), 0)

            # Finish Hand B: commits its green stroke onto canvas alongside Hand A's red circle
            visiondraw_ai.finish_stroke(hand_b)
            self.assertFalse(hand_b.is_drawing)
            self.assertIsNone(hand_b.stroke_layer)
            # Both red (Hand A) and green (Hand B) strokes exist on canvas
            self.assertGreater(int(visiondraw_ai.canvas[:, :320, 2].max()), 150)
            self.assertGreater(int(visiondraw_ai.canvas[:, 320:, 1].max()), 150)
            # No stray bridge connecting the two hands in the gap x=[280..360]
            self.assertEqual(int(visiondraw_ai.canvas[:, 280:360].max()), 0)
        finally:
            visiondraw_ai.canvas = orig_canvas
            visiondraw_ai.cnn_predictor = orig_predictor
            visiondraw_ai.state["shape_enabled"] = orig_shape_enabled
            visiondraw_ai.state["eraser"] = orig_eraser
            visiondraw_ai.is_eraser = orig_eraser

    def test_camera_open_failure_exits_cleanly_with_nonzero_code(self) -> None:
        class _UnopenedCap:
            def isOpened(self) -> bool:
                return False

            def release(self) -> None:
                pass

        with patch.object(visiondraw_ai.cv2, "VideoCapture", return_value=_UnopenedCap()):
            with self.assertRaises(SystemExit) as ctx:
                visiondraw_ai.main([])
        self.assertEqual(ctx.exception.code, 1)

    def test_50_shape_presets_match_checkpoint_and_gallery_renders(self) -> None:
        fp32 = VisionDrawPredictor(backend="fp32")
        self.assertEqual(len(ALL_PRESETS), 50)
        self.assertEqual(set(ALL_PRESETS), set(fp32.classes))
        for name in ALL_PRESETS:
            contours = get_shape_template(name)
            self.assertGreater(len(contours), 0)
            for c in contours:
                self.assertEqual(c.ndim, 2)
                self.assertEqual(c.shape[1], 2)
                self.assertTrue(np.isfinite(c).all())
            kind, rendered = render_shape_in_bbox(name, 40, 60, 120, 100)
            self.assertEqual(kind, "MULTI")
            self.assertGreater(len(rendered), 0)

        gallery, tabs, tiles = render_presets_gallery("All", selected_shape="hexagram")
        self.assertEqual(gallery.ndim, 3)
        self.assertEqual(len(tabs), len(PRESET_CATEGORIES) + 1)
        self.assertEqual(len(tiles), 50)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        guided = draw_trace_guide(frame, "5_point_star", toolbar_height=85)
        self.assertEqual(guided.shape, frame.shape)
        self.assertGreater(int(guided.max()), 0)

    def test_50_class_fp32_and_int8_parity_and_top_k(self) -> None:
        fp32 = VisionDrawPredictor(backend="fp32")
        int8 = VisionDrawPredictor(backend="int8")
        self.assertEqual(fp32.backend, "fp32")
        self.assertEqual(int8.backend, "int8")
        self.assertEqual(len(fp32.classes), 50)
        self.assertEqual(len(int8.classes), 50)

        for shape_name in ("circle", "square", "triangle", "heart", "5_point_star", "hexagon"):
            canvas = np.zeros((320, 320, 3), dtype=np.uint8)
            _, contours = render_shape_in_bbox(shape_name, 70, 70, 180, 180)
            for c in contours:
                cv2.polylines(canvas, [c.reshape(-1, 1, 2)], True, (0, 0, 255), 6, cv2.LINE_AA)

            top_fp32, cv_res = fp32.predict_top_k(canvas, k=3)
            top_int8, _ = int8.predict_top_k(canvas, k=3)
            self.assertEqual(len(top_fp32), 3)
            self.assertEqual(len(top_int8), 3)
            self.assertEqual(cv_res.roi_tensor.shape, (64, 64))
            for stage in ("gray", "blurred", "binary", "morph", "edges", "roi"):
                self.assertIn(stage, cv_res.stages)
            self.assertEqual(top_fp32[0][0], shape_name)
            self.assertEqual(top_int8[0][0], shape_name)
            self.assertGreaterEqual(top_fp32[0][1], top_fp32[1][1])
            self.assertGreaterEqual(top_int8[0][1], top_int8[1][1])

    def test_full_stop_five_finger_gesture_and_multi_contour_commit(self) -> None:
        # 5 fingers extended -> FULL_STOP
        lm_palm = [SimpleNamespace(x=0.5, y=0.6, z=0.0) for _ in range(21)]
        for tip, pip, dx in [(8, 6, -0.06), (12, 10, -0.02), (16, 14, 0.02), (20, 18, 0.06)]:
            lm_palm[pip] = SimpleNamespace(x=0.5 + dx, y=0.45, z=0.0)
            lm_palm[tip] = SimpleNamespace(x=0.5 + dx, y=0.30, z=0.0)
        lm_palm[17] = SimpleNamespace(x=0.56, y=0.52, z=0.0)
        lm_palm[3] = SimpleNamespace(x=0.42, y=0.52, z=0.0)
        lm_palm[4] = SimpleNamespace(x=0.34, y=0.48, z=0.0)
        self.assertEqual(visiondraw_ai.get_gesture(lm_palm), "FULL_STOP")

        # Multi-contour shape (ring) buffered across PAUSE and committed once
        orig_canvas = visiondraw_ai.canvas
        orig_predictor = visiondraw_ai.cnn_predictor
        orig_shape_enabled = visiondraw_ai.state["shape_enabled"]
        orig_eraser = visiondraw_ai.state["eraser"]
        try:
            visiondraw_ai.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            visiondraw_ai.cnn_predictor = VisionDrawPredictor(backend="fp32")
            visiondraw_ai.state["shape_enabled"] = True
            visiondraw_ai.state["eraser"] = False
            visiondraw_ai.is_eraser = False

            _, ring_contours = render_shape_in_bbox("ring", 200, 130, 200, 200)
            outer_pts = [(int(p[0]), int(p[1])) for p in ring_contours[0]]
            inner_pts = [(int(p[0]), int(p[1])) for p in ring_contours[1]]
            layer = np.zeros_like(visiondraw_ai.canvas)
            for c in ring_contours:
                cv2.polylines(layer, [c.reshape(-1, 1, 2)], True, (0, 0, 255), 6, cv2.LINE_AA)

            hs = visiondraw_ai.HandDrawState(
                track_id="Right",
                handedness="Right",
                completed_strokes=[outer_pts],
                completed_raw_strokes=[outer_pts],
                current_stroke=inner_pts,
                current_raw_stroke=inner_pts,
                stroke_layer=layer,
                stroke_color=(0, 0, 255),
                stroke_thickness=6,
            )
            visiondraw_ai.finish_stroke(hs)
            self.assertEqual(visiondraw_ai.last_completed_shape, "RING")
            self.assertFalse(hs.has_buffered_strokes)
            self.assertTrue(visiondraw_ai.apply_suggestion_choice(1))
        finally:
            visiondraw_ai.canvas = orig_canvas
            visiondraw_ai.cnn_predictor = orig_predictor
            visiondraw_ai.state["shape_enabled"] = orig_shape_enabled
            visiondraw_ai.state["eraser"] = orig_eraser
            visiondraw_ai.is_eraser = orig_eraser

    def test_responsive_toolbar_and_dashboard_50_shapes(self) -> None:
        buttons = visiondraw_ai.compute_toolbar_buttons(640)
        self.assertEqual(buttons[-1]["label"], "PRESETS")
        self.assertLessEqual(buttons[-1]["x2"], 640)
        for a, b in zip(buttons, buttons[1:]):
            self.assertLess(a["x2"], b["x1"])

        dash_html = (REPO_DIR / "iot_dashboard" / "index.html").read_text(encoding="utf-8")
        self.assertIn("broker.hivemq.com", dash_html)
        for name in ALL_PRESETS:
            self.assertIn(f'"{name}"', dash_html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
