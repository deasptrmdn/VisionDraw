import argparse
from dataclasses import dataclass, field
import math
import cv2
import numpy as np
import time
import torch

from hand_tracker import DetectedHand, HandTracker
from iot_bridge import IoTBridge
from predictor import (
    CLASSES as CNN_CLASSES,
    DEFAULT_MODEL_PATH,
    VisionDrawPredictor,
)

# ============================================================
# VISIONDRAW SMART SHAPES
# Original drawing features + CV preprocessing + CNN correction
# ============================================================

MODEL_PATH = DEFAULT_MODEL_PATH
CNN_CONFIDENCE_THRESHOLD = 0.80
HEART_CONFIDENCE_THRESHOLD = 0.60


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="VisionDraw AI - CNN Smart Shapes")
    parser.add_argument("--iot", action="store_true", help="Enable non-blocking MQTT IoT bridge (LO4)")
    parser.add_argument("--broker", default="broker.hivemq.com", help="MQTT broker hostname")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker TCP port")
    parser.add_argument("--device-id", default="edge01", help="Edge device identifier for MQTT topics")
    parser.add_argument("--backend", choices=["fp32", "int8"], default="fp32", help="Model precision backend")
    parser.add_argument("--edge-profile", action="store_true", help="Limit PyTorch to 1 CPU thread to simulate constrained edge device")
    return parser.parse_args(argv)


hand_tracker = None
cnn_predictor = None
iot_bridge = None

# ---------- DRAWING STATE ----------
canvas = None
drawing_color = (0, 0, 255)  # BGR: merah
brush_thickness = 6
is_eraser = False

SMOOTHING_FACTOR = 0.35

# Multi-hand & orientation-independent pointer settings
MAX_NUM_HANDS = 2
MIN_HAND_DETECTION_CONFIDENCE = 0.45
MIN_HAND_PRESENCE_CONFIDENCE = 0.45
MIN_HAND_TRACKING_CONFIDENCE = 0.45
FINGER_EXTENDED_MARGIN = 1.1
MAX_HAND_MATCH_DIST = 0.25
HANDEDNESS_MISMATCH_PENALTY = 0.08

# Smart Shapes settings (trained CNN)
SHAPE_CORRECTION_ENABLED = True
MIN_STROKE_POINTS = 12
MIN_SHAPE_SIZE = 30

last_completed_shape = "None"
last_cv_result = None
show_cv_debug = False


@dataclass
class HandDrawState:
    track_id: str
    handedness: str
    wrist: tuple = (0.0, 0.0)
    previous_point: object = None
    smoothed_point: object = None
    is_drawing: bool = False
    current_stroke: list = field(default_factory=list)
    current_raw_stroke: list = field(default_factory=list)
    stroke_layer: object = None
    stroke_color: tuple = (0, 0, 255)
    stroke_thickness: int = 6
    gesture: str = "IDLE"


def _allocate_track_id(handedness, used_ids):
    if handedness not in used_ids:
        return handedness
    suffix = 2
    while f"{handedness}_{suffix}" in used_ids:
        suffix += 1
    return f"{handedness}_{suffix}"


def match_hands_to_tracks(
    active_tracks,
    detected_hands,
    max_dist=MAX_HAND_MATCH_DIST,
    handedness_penalty=HANDEDNESS_MISMATCH_PENALTY,
):
    """
    Match current frame detections to active hand tracks using wrist proximity
    (landmark 0) with a handedness-consistency tie-breaker.
    Prevents state teleportation if handedness flips or duplicates occur.
    """
    track_ids = list(active_tracks.keys())
    num_tracks = len(track_ids)
    num_dets = len(detected_hands)

    if num_tracks == 0:
        used = set()
        matched = []
        for det in detected_hands:
            tid = _allocate_track_id(det.handedness, used)
            used.add(tid)
            matched.append((tid, det))
        return matched, []

    if num_dets == 0:
        return [], track_ids

    # Exact optimal 1-to-1 assignment (num_tracks, num_dets <= MAX_NUM_HANDS)
    best_score = None  # (-matched_count, total_cost)
    best_assign = {}

    def _search(t_idx, used_dets, current_assign, matched_count, total_cost):
        nonlocal best_score, best_assign
        if t_idx == num_tracks:
            score = (-matched_count, total_cost)
            if best_score is None or score < best_score:
                best_score = score
                best_assign = dict(current_assign)
            return

        tid = track_ids[t_idx]
        hs = active_tracks[tid]

        # Option 1: pair track t_idx with an eligible detection
        for d_idx, det in enumerate(detected_hands):
            if d_idx in used_dets:
                continue
            wx, wy = det.landmarks[0].x, det.landmarks[0].y
            dist = math.hypot(wx - hs.wrist[0], wy - hs.wrist[1])
            if dist <= max_dist:
                penalty = 0.0 if det.handedness == hs.handedness else handedness_penalty
                used_dets.add(d_idx)
                current_assign[tid] = d_idx
                _search(
                    t_idx + 1,
                    used_dets,
                    current_assign,
                    matched_count + 1,
                    total_cost + dist + penalty,
                )
                del current_assign[tid]
                used_dets.remove(d_idx)

        # Option 2: leave track t_idx unmatched (hand exited frame)
        _search(t_idx + 1, used_dets, current_assign, matched_count, total_cost)

    _search(0, set(), {}, 0, 0.0)

    matched_det_indices = set(best_assign.values())
    disappeared_ids = [tid for tid in track_ids if tid not in best_assign]
    surviving_ids = set(best_assign.keys())

    matched_pairs = [(tid, detected_hands[d_idx]) for tid, d_idx in best_assign.items()]
    for d_idx, det in enumerate(detected_hands):
        if d_idx not in matched_det_indices:
            new_tid = _allocate_track_id(det.handedness, surviving_ids)
            surviving_ids.add(new_tid)
            matched_pairs.append((new_tid, det))

    return matched_pairs, disappeared_ids


def merge_stroke_layer(target_canvas, layer):
    if layer is None or target_canvas is None:
        return
    mask = np.any(layer > 0, axis=2)
    target_canvas[mask] = layer[mask]


def build_display_canvas(base_canvas, active_tracks):
    layers = [
        hs.stroke_layer
        for hs in active_tracks.values()
        if hs.stroke_layer is not None
    ]
    if not layers:
        return base_canvas
    combined = base_canvas.copy()
    for layer in layers:
        merge_stroke_layer(combined, layer)
    return combined

# ---------- COLOR PALETTE ----------
COLORS = {
    "RED": (0, 0, 255),
    "GREEN": (0, 200, 0),
    "BLUE": (255, 100, 0),
    "YELLOW": (0, 220, 255),
    "WHITE": (255, 255, 255),
    "BLACK": (0, 0, 0),
}

# ---------- TOOLBAR LAYOUT ----------
TOOLBAR_HEIGHT = 85
BUTTONS = [
    {"label": "RED", "x1": 10, "x2": 75, "color": COLORS["RED"]},
    {"label": "GREEN", "x1": 80, "x2": 145, "color": COLORS["GREEN"]},
    {"label": "BLUE", "x1": 150, "x2": 215, "color": COLORS["BLUE"]},
    {"label": "YELLOW", "x1": 220, "x2": 285, "color": COLORS["YELLOW"]},
    {"label": "WHITE", "x1": 290, "x2": 355, "color": COLORS["WHITE"]},
    {"label": "ERASE", "x1": 365, "x2": 445, "color": (80, 80, 80)},
    {"label": "CLEAR", "x1": 455, "x2": 535, "color": (80, 80, 80)},
    {"label": "-", "x1": 545, "x2": 585, "color": (80, 80, 80)},
    {"label": "+", "x1": 590, "x2": 630, "color": (80, 80, 80)},
    {"label": "SHAPE ON", "x1": 640, "x2": 735, "color": (40, 110, 40)},
]

state = {
    "color": drawing_color,
    "thickness": brush_thickness,
    "eraser": is_eraser,
    "clear": False,
    "shape_enabled": True,
}


# ---------- SHAPE TEMPLATE GENERATION ----------
def make_template_points(shape_name, size=200):
    """Create ideal outline points used to compare a user's sketch."""
    center = size // 2
    points = []

    if shape_name == "CIRCLE":
        for angle in np.linspace(0, 2 * np.pi, 120, endpoint=False):
            x = center + int(75 * np.cos(angle))
            y = center + int(75 * np.sin(angle))
            points.append([x, y])

    elif shape_name == "RECTANGLE":
        points = [
            [55, 55], [145, 55], [145, 145], [55, 145], [55, 55]
        ]

    elif shape_name == "TRIANGLE":
        points = [
            [100, 35], [165, 155], [35, 155], [100, 35]
        ]

    elif shape_name == "HEART":
        for t in np.linspace(0, 2 * np.pi, 160, endpoint=False):
            x = 16 * (np.sin(t) ** 3)
            y = (
                13 * np.cos(t)
                - 5 * np.cos(2 * t)
                - 2 * np.cos(3 * t)
                - np.cos(4 * t)
            )
            points.append([100 + int(x * 4.2), 100 - int(y * 4.2)])

    return np.array(points, dtype=np.int32).reshape((-1, 1, 2))


SHAPE_TEMPLATES = {
    name: make_template_points(name)
    for name in ("HEART", "CIRCLE", "RECTANGLE", "TRIANGLE")
}


def recognize_shape(stroke_points, color=None, thickness=None):
    """
    Classify one completed stroke using traditional CV preprocessing + SketchCNN.
    Returns (shape_name, confidence, cv_result).
    """
    if len(stroke_points) < MIN_STROKE_POINTS:
        return None, 0.0, None

    points = np.asarray(stroke_points, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(points)
    if w < MIN_SHAPE_SIZE or h < MIN_SHAPE_SIZE:
        return None, 0.0, None

    stroke_color = drawing_color if color is None else color
    stroke_thickness = brush_thickness if thickness is None else thickness

    # Build an isolated image containing only the current stroke.
    # This prevents earlier drawings on the canvas affecting prediction.
    stroke_image = np.zeros_like(canvas)
    cv2.polylines(
        stroke_image,
        [points.reshape(-1, 1, 2)],
        False,
        stroke_color,
        stroke_thickness,
        cv2.LINE_AA
    )

    predicted_class, confidence, cv_result = cnn_predictor.predict_stroke(
        stroke_image,
        stroke_points=points,
        confidence_threshold=CNN_CONFIDENCE_THRESHOLD,
        heart_threshold=HEART_CONFIDENCE_THRESHOLD,
    )
    if predicted_class is None:
        return None, confidence, cv_result

    # The renderer uses RECTANGLE for the square outline.
    shape_name = "RECTANGLE" if predicted_class == "square" else predicted_class.upper()
    return shape_name, confidence, cv_result


def render_cv_debug_panel(cv_result, tile_w=180, tile_h=135):
    """Tile the 6 CV preprocessing stages into a labeled BGR preview grid."""
    stage_order = [
        ("gray", "1. Grayscale"),
        ("blurred", "2. Gaussian Blur"),
        ("binary", "3. Otsu Binary"),
        ("morph", "4. Morph + Filter"),
        ("edges", "5. Sobel Edges"),
        ("roi", "6. 28x28 ROI"),
    ]
    tiles = []
    for key, title in stage_order:
        stage = cv_result.stages.get(key)
        if stage is None:
            tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            interp = cv2.INTER_NEAREST if key == "roi" else cv2.INTER_AREA
            resized = cv2.resize(stage, (tile_w, tile_h), interpolation=interp)
            tile = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(tile, (0, 0), (tile_w, 22), (25, 25, 25), -1)
        cv2.putText(
            tile, title, (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(tile)

    top_row = np.hstack(tiles[:3])
    bottom_row = np.hstack(tiles[3:])
    return np.vstack([top_row, bottom_row])


def get_shape_render_points(shape_name, stroke_points):
    """Create a clean version of the recognized shape in the user's area."""
    pts = np.array(stroke_points, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(pts)

    # Keep the shape inside the drawing area.
    if shape_name == "CIRCLE":
        side = min(w, h)
        cx = x + w // 2
        cy = y + h // 2
        radius = max(1, side // 2)
        return ("CIRCLE", (cx, cy), radius)

    if shape_name == "RECTANGLE":
        return ("POLYGON", np.array([
            [x, y], [x + w, y], [x + w, y + h], [x, y + h]
        ], dtype=np.int32))

    if shape_name == "TRIANGLE":
        return ("POLYGON", np.array([
            [x + w // 2, y],
            [x + w, y + h],
            [x, y + h]
        ], dtype=np.int32))

    if shape_name == "HEART":
        template = SHAPE_TEMPLATES["HEART"].reshape(-1, 2).astype(np.float32)
        tx_min, ty_min = template[:, 0].min(), template[:, 1].min()
        tx_span = max(float(template[:, 0].max() - tx_min), 1e-6)
        ty_span = max(float(template[:, 1].max() - ty_min), 1e-6)
        template[:, 0] = (template[:, 0] - tx_min) / tx_span * w + x
        template[:, 1] = (template[:, 1] - ty_min) / ty_span * h + y
        return ("POLYGON", np.round(template).astype(np.int32))

    return None


def finish_stroke(hand_state):
    """Commit a hand's finished stroke, or replace a recognized rough shape with a clean outline."""
    global last_completed_shape, canvas, last_cv_result

    if not hand_state.current_stroke:
        merge_stroke_layer(canvas, hand_state.stroke_layer)
        hand_state.stroke_layer = None
        hand_state.current_raw_stroke = []
        hand_state.is_drawing = False
        return

    if is_eraser or not state["shape_enabled"]:
        merge_stroke_layer(canvas, hand_state.stroke_layer)
        hand_state.current_stroke = []
        hand_state.current_raw_stroke = []
        hand_state.stroke_layer = None
        hand_state.is_drawing = False
        return

    t0 = time.perf_counter()
    recognition_points = (
        hand_state.current_raw_stroke
        if len(hand_state.current_raw_stroke) >= MIN_STROKE_POINTS
        else hand_state.current_stroke
    )
    shape_name, confidence, cv_result = recognize_shape(
        recognition_points,
        color=hand_state.stroke_color,
        thickness=hand_state.stroke_thickness,
    )
    inference_ms = (time.perf_counter() - t0) * 1000.0
    if cv_result is not None:
        last_cv_result = cv_result

    if shape_name is None:
        last_completed_shape = "Not recognized"
        if cv_result is not None:
            print(
                f"[CNN+CV] No correction (conf: {confidence:.1%}; "
                f"threshold: {CNN_CONFIDENCE_THRESHOLD:.0%}; "
                f"edge_density: {cv_result.edge_density:.3f}, "
                f"fill: {cv_result.fill_ratio:.3f})"
            )
        else:
            print(
                f"[CNN] No correction (confidence: {confidence:.1%}; "
                f"threshold: {CNN_CONFIDENCE_THRESHOLD:.0%})"
            )
        merge_stroke_layer(canvas, hand_state.stroke_layer)
        hand_state.current_stroke = []
        hand_state.current_raw_stroke = []
        hand_state.stroke_layer = None
        hand_state.is_drawing = False
        return

    # Discard rough outline layer and draw clean shape onto committed canvas.
    last_completed_shape = shape_name
    rendered = get_shape_render_points(shape_name, hand_state.current_stroke)
    if rendered is not None:
        kind = rendered[0]
        if kind == "CIRCLE":
            _, center, radius = rendered
            cv2.circle(
                canvas, center, radius, hand_state.stroke_color,
                hand_state.stroke_thickness, cv2.LINE_AA
            )
        elif kind == "POLYGON":
            polygon = rendered[1].reshape(-1, 1, 2)
            cv2.polylines(
                canvas, [polygon], True, hand_state.stroke_color,
                hand_state.stroke_thickness, cv2.LINE_AA
            )

    if cv_result is not None:
        print(
            f"[CNN+CV] {shape_name} detected (conf: {confidence:.1%}, "
            f"edge_density: {cv_result.edge_density:.3f}, "
            f"fill: {cv_result.fill_ratio:.3f})"
        )
    else:
        print(f"[CNN] {shape_name} detected (confidence: {confidence:.1%})")

    if iot_bridge is not None and iot_bridge.enabled:
        iot_bridge.publish_event(
            shape=shape_name,
            confidence=confidence,
            edge_density=cv_result.edge_density if cv_result is not None else 0.0,
            fill_ratio=cv_result.fill_ratio if cv_result is not None else 0.0,
            inference_ms=inference_ms,
            backend=cnn_predictor.backend if cnn_predictor is not None else "fp32",
        )
    hand_state.current_stroke = []
    hand_state.current_raw_stroke = []
    hand_state.stroke_layer = None
    hand_state.is_drawing = False


# ---------- TOOLBAR CALLBACK ----------
def handle_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN or y >= TOOLBAR_HEIGHT:
        return

    for button in BUTTONS:
        if button["x1"] <= x <= button["x2"]:
            label = button["label"]

            if label in COLORS:
                state["color"] = COLORS[label]
                state["eraser"] = False
            elif label == "ERASE":
                state["eraser"] = True
            elif label == "CLEAR":
                state["clear"] = True
            elif label == "+":
                state["thickness"] = min(state["thickness"] + 2, 40)
            elif label == "-":
                state["thickness"] = max(state["thickness"] - 2, 2)
            elif label == "SHAPE ON":
                state["shape_enabled"] = not state["shape_enabled"]
            break


# ---------- FINGER GESTURES ----------
def finger_extended(landmarks, tip_id, pip_id, margin=FINGER_EXTENDED_MARGIN):
    """Orientation-independent finger extension check based on distance from wrist (landmark 0)."""
    wrist = landmarks[0]
    tip = landmarks[tip_id]
    pip = landmarks[pip_id]
    wx, wy, wz = wrist.x, wrist.y, getattr(wrist, "z", 0.0)
    tx, ty, tz = tip.x, tip.y, getattr(tip, "z", 0.0)
    px, py, pz = pip.x, pip.y, getattr(pip, "z", 0.0)
    d_tip = math.hypot(tx - wx, ty - wy, tz - wz)
    d_pip = math.hypot(px - wx, py - wy, pz - wz)
    return d_tip > d_pip * margin


def finger_is_up(landmarks, tip_id, pip_id, margin=FINGER_EXTENDED_MARGIN):
    return finger_extended(landmarks, tip_id, pip_id, margin=margin)


def get_gesture(landmarks):
    index_up = finger_extended(landmarks, 8, 6)
    middle_up = finger_extended(landmarks, 12, 10)

    if index_up and not middle_up:
        return "DRAW"
    if index_up and middle_up:
        return "PAUSE"
    return "IDLE"


def main(argv=None):
    global hand_tracker, cnn_predictor, iot_bridge
    global canvas, drawing_color, brush_thickness, is_eraser
    global last_completed_shape, last_cv_result, show_cv_debug

    args = parse_args(argv)

    if args.edge_profile:
        torch.set_num_threads(1)
        print("[EDGE] Single-thread CPU profile enabled (torch threads = 1)")

    # ---------- HAND TRACKER SETUP ----------
    hand_tracker = HandTracker(
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_HAND_TRACKING_CONFIDENCE,
        min_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
    )
    print(f"[HAND] Backend: {hand_tracker.backend} (max_hands={MAX_NUM_HANDS})")

    # ---------- CNN MODEL SETUP ----------
    try:
        cnn_predictor = VisionDrawPredictor(model_path=None, backend=args.backend)
        print(f"[CNN] Model loaded: {cnn_predictor.model_path} (backend={cnn_predictor.backend})")
        print(f"[CNN] Device: {cnn_predictor.device}")
        print(f"[CNN] Classes: {cnn_predictor.classes}")
    except Exception as exc:
        print(f"ERROR: CNN model could not be loaded: {exc}")
        hand_tracker.close()
        raise SystemExit(1)

    # ---------- IOT BRIDGE SETUP (OPT-IN) ----------
    iot_bridge = IoTBridge(
        broker=args.broker,
        port=args.port,
        device_id=args.device_id,
        enabled=args.iot,
    )

    # ---------- CAMERA SETUP ----------
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not open webcam (camera index 0). Check camera connection and permissions.")
        iot_bridge.close()
        hand_tracker.close()
        raise SystemExit(1)

    # ---------- OPEN DRAWING WINDOW ----------
    WINDOW_NAME = "VisionDraw Smart Shapes"
    CV_DEBUG_WINDOW = "CV Preprocessing Stages"
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, handle_mouse)

    print("=" * 52)
    print("VISIONDRAW AI - CNN SMART SHAPES STARTED")
    print("Index only       : Draw")
    print("Index + middle   : Pause / finish stroke")
    print("C                : Clear canvas")
    print("E                : Toggle eraser")
    print("1-5              : Choose color")
    print("+ / -            : Brush thickness")
    print("S                : Save drawing")
    print("T                : Toggle CNN Smart Shapes")
    print("P                : Toggle CV preprocessing view")
    print("Q                : Quit")
    print("=" * 52)

    prev_loop_time = time.perf_counter()
    last_telemetry_time = prev_loop_time
    fps_estimate = 0.0
    hand_states = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Gagal membaca frame kamera.")
                break

            now_loop = time.perf_counter()
            loop_dt = now_loop - prev_loop_time
            prev_loop_time = now_loop
            if loop_dt > 0:
                inst_fps = 1.0 / loop_dt
                fps_estimate = inst_fps if fps_estimate == 0.0 else (0.15 * inst_fps + 0.85 * fps_estimate)

            # Poll remote MQTT commands (non-blocking)
            for cmd in iot_bridge.poll_commands():
                action = cmd.get("action")
                if action == "clear_canvas":
                    state["clear"] = True
                elif action == "toggle_smart_shapes":
                    state["shape_enabled"] = not state["shape_enabled"]
                    print("[IoT] Remote toggle Smart Shapes:", state["shape_enabled"])

            if iot_bridge.enabled and (now_loop - last_telemetry_time) >= 2.5:
                iot_bridge.publish_telemetry(
                    fps=fps_estimate,
                    smart_shapes=state["shape_enabled"],
                    backend=cnn_predictor.backend,
                )
                last_telemetry_time = now_loop

            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape

            if canvas is None:
                canvas = np.zeros_like(frame)

            drawing_color = state["color"]
            brush_thickness = state["thickness"]
            is_eraser = state["eraser"]

            if state["clear"]:
                canvas[:] = 0
                hand_states.clear()
                last_completed_shape = "None"
                last_cv_result = None
                state["clear"] = False
                print("Canvas cleared.")

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detected_hands = hand_tracker.detect_hands_and_draw(frame, rgb_frame)
            matched_pairs, disappeared_ids = match_hands_to_tracks(hand_states, detected_hands)

            for tid in disappeared_ids:
                hs = hand_states.pop(tid)
                if hs.is_drawing:
                    hs.is_drawing = False
                    finish_stroke(hs)

            for tid, det in matched_pairs:
                hs = hand_states.get(tid)
                if hs is None:
                    hs = HandDrawState(track_id=tid, handedness=det.handedness)
                    hand_states[tid] = hs

                lm = det.landmarks
                hs.handedness = det.handedness
                hs.wrist = (lm[0].x, lm[0].y)
                hs.gesture = get_gesture(lm)

                x = max(0, min(width - 1, int(lm[8].x * width)))
                y = max(TOOLBAR_HEIGHT + 1, min(height - 1, int(lm[8].y * height)))
                raw_point = np.array([x, y], dtype=np.float32)

                if hs.smoothed_point is None:
                    hs.smoothed_point = raw_point
                else:
                    hs.smoothed_point = (
                        SMOOTHING_FACTOR * raw_point
                        + (1 - SMOOTHING_FACTOR) * hs.smoothed_point
                    )

                sx, sy = hs.smoothed_point.astype(int)
                current_point = (sx, sy)

                pointer_color = (255, 255, 0) if hs.handedness == "Left" else (0, 255, 255)
                cv2.circle(
                    frame, current_point, max(5, brush_thickness),
                    pointer_color, -1
                )

                if hs.gesture == "DRAW":
                    if is_eraser:
                        if hs.is_drawing and hs.current_stroke:
                            hs.is_drawing = False
                            finish_stroke(hs)
                        hs.is_drawing = True
                        if hs.previous_point is not None:
                            cv2.line(
                                canvas, hs.previous_point, current_point,
                                (0, 0, 0), brush_thickness * 3
                            )
                    else:
                        if not hs.is_drawing or hs.stroke_layer is None:
                            hs.is_drawing = True
                            hs.current_stroke = [current_point]
                            hs.current_raw_stroke = [(x, y)]
                            hs.stroke_layer = np.zeros_like(canvas)
                            hs.stroke_color = drawing_color
                            hs.stroke_thickness = brush_thickness
                        elif hs.previous_point is not None:
                            cv2.line(
                                hs.stroke_layer, hs.previous_point, current_point,
                                hs.stroke_color, hs.stroke_thickness, cv2.LINE_AA
                            )
                            hs.current_stroke.append(current_point)
                            hs.current_raw_stroke.append((x, y))

                    hs.previous_point = current_point

                else:
                    if hs.is_drawing:
                        hs.is_drawing = False
                        finish_stroke(hs)
                    hs.previous_point = None

            if not hand_states:
                gesture = "NO HAND"
            elif len(hand_states) == 1:
                gesture = next(iter(hand_states.values())).gesture
            else:
                gesture = " ".join(
                    f"{hs.handedness[:1]}:{hs.gesture}" for hs in hand_states.values()
                )

            display_canvas = build_display_canvas(canvas, hand_states)
            output = cv2.add(frame, display_canvas)

            # ---------- TOOLBAR ----------
            cv2.rectangle(
                output, (0, 0), (width, TOOLBAR_HEIGHT), (35, 35, 35), -1
            )

            for button in BUTTONS:
                x1, x2 = button["x1"], button["x2"]
                color, label = button["color"], button["label"]

                if label == "SHAPE ON" and not state["shape_enabled"]:
                    color = (70, 70, 70)

                cv2.rectangle(output, (x1, 10), (x2, 48), color, -1)

                text_color = (0, 0, 0) if label in (
                    "YELLOW", "WHITE", "GREEN"
                ) else (255, 255, 255)

                cv2.putText(
                    output, label, (x1 + 4, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    text_color, 1, cv2.LINE_AA
                )

            tool_name = "ERASER" if is_eraser else "BRUSH"
            shape_status = "ON" if state["shape_enabled"] else "OFF"

            status = (
                f"Gesture: {gesture} | Tool: {tool_name} | "
                f"Size: {brush_thickness} | Smart Shapes: {shape_status}"
            )
            cv2.putText(
                output, status, (12, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                (255, 255, 255), 1, cv2.LINE_AA
            )

            cv2.putText(
                output, f"Last shape: {last_completed_shape}",
                (width - 230, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (0, 255, 255), 1, cv2.LINE_AA
            )

            cv2.imshow(WINDOW_NAME, output)
            if show_cv_debug and last_cv_result is not None:
                cv2.imshow(CV_DEBUG_WINDOW, render_cv_debug_panel(last_cv_result))

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("c"):
                canvas[:] = 0
                hand_states.clear()
                last_completed_shape = "None"
                last_cv_result = None
                print("Canvas cleared.")
            elif key == ord("e"):
                state["eraser"] = not state["eraser"]
                print("Eraser:", state["eraser"])
            elif key == ord("1"):
                state["color"] = COLORS["RED"]
                state["eraser"] = False
            elif key == ord("2"):
                state["color"] = COLORS["GREEN"]
                state["eraser"] = False
            elif key == ord("3"):
                state["color"] = COLORS["BLUE"]
                state["eraser"] = False
            elif key == ord("4"):
                state["color"] = COLORS["YELLOW"]
                state["eraser"] = False
            elif key == ord("5"):
                state["color"] = COLORS["WHITE"]
                state["eraser"] = False
            elif key in (ord("+"), ord("=")):
                state["thickness"] = min(state["thickness"] + 2, 40)
            elif key in (ord("-"), ord("_")):
                state["thickness"] = max(state["thickness"] - 2, 2)
            elif key == ord("s"):
                filename = time.strftime("visiondraw_%Y%m%d_%H%M%S.png")
                if cv2.imwrite(filename, display_canvas):
                    print(f"Drawing saved: {filename}")
                else:
                    print("Gagal menyimpan gambar.")
            elif key == ord("t"):
                state["shape_enabled"] = not state["shape_enabled"]
                print("Smart Shapes:", state["shape_enabled"])
            elif key == ord("p"):
                show_cv_debug = not show_cv_debug
                if not show_cv_debug:
                    try:
                        cv2.destroyWindow(CV_DEBUG_WINDOW)
                    except cv2.error:
                        pass
                print("CV preprocessing view:", show_cv_debug)

    finally:
        cap.release()
        iot_bridge.close()
        hand_tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
