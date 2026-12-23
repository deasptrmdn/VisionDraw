import argparse
from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from hand_tracker import DetectedHand, HandTracker
from iot_bridge import IoTBridge
from predictor import DEFAULT_MODEL_PATH, VisionDrawPredictor
from shape_presets import (
    ALL_PRESETS,
    PRESET_CATEGORIES,
    draw_trace_guide,
    format_shape_label,
    get_shape_template as _shape_template,
    render_presets_gallery,
    render_shape_in_bbox,
)

# ============================================================
# VISIONDRAW SMART SHAPES
# Dual-hand drawing + 3-gesture flow + 50-class CNN + Presets
# ============================================================

MODEL_PATH = DEFAULT_MODEL_PATH
CNN_CONFIDENCE_THRESHOLD = 0.65
HEART_CONFIDENCE_THRESHOLD = 0.60


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="VisionDraw AI - CNN Smart Shapes")
    parser.add_argument(
        "--iot", action="store_true", help="Enable non-blocking MQTT IoT bridge (LO4)"
    )
    parser.add_argument(
        "--broker", default="broker.hivemq.com", help="MQTT broker hostname"
    )
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker TCP port")
    parser.add_argument(
        "--device-id", default="edge01", help="Edge device identifier for MQTT topics"
    )
    parser.add_argument(
        "--backend",
        choices=["fp32", "int8"],
        default="fp32",
        help="Model precision backend",
    )
    parser.add_argument(
        "--edge-profile",
        action="store_true",
        help="Limit PyTorch to 1 CPU thread to simulate constrained edge device",
    )
    return parser.parse_args(argv)


hand_tracker = None
cnn_predictor = None
iot_bridge = None

# ---------- DRAWING STATE ----------
canvas = None
drawing_color = (0, 0, 255)  # BGR: red
brush_thickness = 6
is_eraser = False

SMOOTHING_FACTOR = 0.35

# Multi-hand & orientation-independent pointer settings
MAX_NUM_HANDS = 2
MIN_HAND_DETECTION_CONFIDENCE = 0.45
MIN_HAND_PRESENCE_CONFIDENCE = 0.45
MIN_HAND_TRACKING_CONFIDENCE = 0.45
FINGER_EXTENDED_MARGIN = 1.1
THUMB_EXTENDED_MARGIN = 1.08
FULL_STOP_CONFIRM_FRAMES = 3
MAX_HAND_MATCH_DIST = 0.25
HANDEDNESS_MISMATCH_PENALTY = 0.08

# Smart Shapes settings (trained CNN)
SHAPE_CORRECTION_ENABLED = True
MIN_STROKE_POINTS = 12
MIN_SHAPE_SIZE = 30

last_completed_shape = "None"
last_cv_result = None
show_cv_debug = False
show_presets_window = False
active_preset_category = "All"
active_trace_guide = None
last_suggestion_context = None
_suggestion_rects: List[Dict] = []
_preset_tab_rects: List[Dict] = []
_preset_tile_rects: List[Dict] = []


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
    completed_strokes: list = field(default_factory=list)
    completed_raw_strokes: list = field(default_factory=list)
    stroke_layer: object = None
    stroke_color: tuple = (0, 0, 255)
    stroke_thickness: int = 6
    gesture: str = "IDLE"
    full_stop_frames: int = 0
    committed_on_stop: bool = False

    @property
    def has_buffered_strokes(self) -> bool:
        return bool(self.current_stroke or self.completed_strokes)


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

    best_score = None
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

# ---------- RESPONSIVE TOOLBAR LAYOUT ----------
TOOLBAR_HEIGHT = 85
TOOLBAR_BUTTON_SPECS = [
    ("RED", COLORS["RED"], 1.0),
    ("GRN", COLORS["GREEN"], 1.0),
    ("BLU", COLORS["BLUE"], 1.0),
    ("YEL", COLORS["YELLOW"], 1.0),
    ("WHT", COLORS["WHITE"], 1.0),
    ("ERASE", (80, 80, 80), 1.25),
    ("CLEAR", (80, 80, 80), 1.25),
    ("-", (80, 80, 80), 0.7),
    ("+", (80, 80, 80), 0.7),
    ("SHAPE", (40, 110, 40), 1.35),
    ("PRESETS", (140, 100, 30), 1.55),
]
TOOLBAR_LABEL_TO_COLOR = {
    "RED": COLORS["RED"],
    "GRN": COLORS["GREEN"],
    "GREEN": COLORS["GREEN"],
    "BLU": COLORS["BLUE"],
    "BLUE": COLORS["BLUE"],
    "YEL": COLORS["YELLOW"],
    "YELLOW": COLORS["YELLOW"],
    "WHT": COLORS["WHITE"],
    "WHITE": COLORS["WHITE"],
}


def compute_toolbar_buttons(width: int) -> List[Dict]:
    """Compute non-overlapping toolbar button rectangles scaled to any frame width."""
    margin_x = 8
    gap = 4
    total_weight = sum(spec[2] for spec in TOOLBAR_BUTTON_SPECS)
    usable_w = max(200, int(width) - 2 * margin_x - gap * (len(TOOLBAR_BUTTON_SPECS) - 1))

    buttons: List[Dict] = []
    cursor = float(margin_x)
    for label, color, weight in TOOLBAR_BUTTON_SPECS:
        bw = (weight / total_weight) * usable_w
        x1 = int(round(cursor))
        x2 = int(round(cursor + bw))
        buttons.append({"label": label, "x1": x1, "x2": min(int(width) - margin_x, x2), "color": color})
        cursor += bw + gap
    if buttons:
        buttons[-1]["x2"] = min(int(width) - margin_x, max(buttons[-1]["x2"], buttons[-1]["x1"] + 30))
    return buttons


BUTTONS = compute_toolbar_buttons(640)

state = {
    "color": drawing_color,
    "thickness": brush_thickness,
    "eraser": is_eraser,
    "clear": False,
    "shape_enabled": True,
}


def _normalize_stroke_groups(stroke_points) -> List[np.ndarray]:
    """Normalize either a single stroke [(x, y), ...] or a list of sub-strokes."""
    if not stroke_points:
        return []
    first = stroke_points[0]
    if isinstance(first, (list, tuple, np.ndarray)) and len(first) > 0 and isinstance(
        first[0], (list, tuple, np.ndarray)
    ):
        groups = []
        for s in stroke_points:
            arr = np.asarray(s, dtype=np.int32)
            if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 2:
                groups.append(arr)
        return groups
    arr = np.asarray(stroke_points, dtype=np.int32)
    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 2:
        return [arr]
    return []


def get_shape_render_points(shape_name, stroke_points):
    """Create a clean version of the recognized shape fitted to the user's drawn area."""
    groups = _normalize_stroke_groups(stroke_points)
    if not groups:
        return None
    pts = np.vstack(groups)
    x, y, w, h = cv2.boundingRect(pts)
    if w < 2 or h < 2:
        return None
    return render_shape_in_bbox(shape_name, x, y, w, h)


def render_cv_debug_panel(cv_result, tile_w=180, tile_h=135):
    """Tile the 6 CV preprocessing stages into a labeled BGR preview grid."""
    stages = cv_result if isinstance(cv_result, dict) else getattr(cv_result, "stages", {})
    stage_order = [
        ("gray", "1. Grayscale"),
        ("blurred", "2. Gaussian Blur"),
        ("binary", "3. Binary Mask"),
        ("morph", "4. Cleaned"),
        ("edges", "5. Sobel Edges"),
        ("roi", "6. Model ROI"),
    ]
    tiles = []
    for key, title in stage_order:
        im = stages.get(key)
        if im is None:
            tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            interp = cv2.INTER_NEAREST if key == "roi" else cv2.INTER_AREA
            resized = cv2.resize(im, (tile_w, tile_h), interpolation=interp)
            tile = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR) if resized.ndim == 2 else resized.copy()
        cv2.rectangle(tile, (0, 0), (tile_w, 22), (25, 25, 25), -1)
        cv2.putText(
            tile, title, (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(tile)

    top_row = np.hstack(tiles[:3])
    bottom_row = np.hstack(tiles[3:])
    return np.vstack([top_row, bottom_row])


# ---------- CNN SHAPE RECOGNITION ----------
def recognize_shape(stroke_points, color=None, thickness=None, return_top_k: bool = False):
    """Convert completed stroke(s) to a mask and classify with the CNN."""
    if cnn_predictor is None:
        raise RuntimeError("CNN predictor has not been initialized.")
    if canvas is None:
        raise RuntimeError("Drawing canvas is not initialized.")

    groups = _normalize_stroke_groups(stroke_points)
    total_points = sum(len(g) for g in groups)
    if not groups or total_points < MIN_STROKE_POINTS:
        return (None, 0.0, None, []) if return_top_k else (None, 0.0, None)

    all_pts = np.vstack(groups)
    _, _, w, h = cv2.boundingRect(all_pts)
    if max(w, h) < MIN_SHAPE_SIZE or min(w, h) < 12:
        return (None, 0.0, None, []) if return_top_k else (None, 0.0, None)

    height, width = canvas.shape[:2]
    stroke_mask = np.zeros((height, width), dtype=np.uint8)
    line_width = max(5, int(thickness or brush_thickness))
    for group in groups:
        pts_poly = group.reshape(-1, 1, 2)
        cv2.polylines(stroke_mask, [pts_poly], False, 255, line_width, cv2.LINE_AA)
        for point in group:
            cv2.circle(
                stroke_mask,
                (int(point[0]), int(point[1])),
                max(2, line_width // 2),
                255,
                -1,
                cv2.LINE_AA,
            )

    predicted_class, confidence, cv_result, top_k = cnn_predictor.predict_stroke_top_k(
        stroke_mask,
        stroke_points=all_pts,
        confidence_threshold=CNN_CONFIDENCE_THRESHOLD,
        heart_threshold=HEART_CONFIDENCE_THRESHOLD,
        k=3,
    )

    if predicted_class is None:
        return (None, confidence, cv_result, top_k) if return_top_k else (None, confidence, cv_result)

    if getattr(cnn_predictor, "is_geometric", False):
        shape_name = predicted_class
    else:
        shape_name = "RECTANGLE" if predicted_class == "square" else predicted_class.upper()

    if return_top_k:
        return shape_name, confidence, cv_result, top_k
    return shape_name, confidence, cv_result


def _draw_rendered_shape(target_canvas, rendered, color, thickness):
    if rendered is None:
        return
    kind = rendered[0]
    if kind == "CIRCLE":
        _, center, radius = rendered
        cv2.circle(target_canvas, center, radius, color, thickness, cv2.LINE_AA)
    elif kind == "POLYGON":
        polygon = rendered[1].reshape(-1, 1, 2)
        cv2.polylines(target_canvas, [polygon], True, color, thickness, cv2.LINE_AA)
    elif kind == "MULTI":
        for contour in rendered[1]:
            cv2.polylines(
                target_canvas,
                [contour.reshape(-1, 1, 2)],
                True,
                color,
                thickness,
                cv2.LINE_AA,
            )


def apply_suggestion_choice(choice_idx: int) -> bool:
    """Swap the last committed stroke/shape with one of the Top-3 CNN suggestions."""
    global canvas, last_completed_shape, last_suggestion_context

    if canvas is None or last_suggestion_context is None:
        return False
    top_k = last_suggestion_context.get("top_k") or []
    if choice_idx < 0 or choice_idx >= len(top_k):
        return False

    chosen_name, chosen_conf = top_k[choice_idx]
    canvas = last_suggestion_context["canvas_before"].copy()
    rendered = get_shape_render_points(chosen_name, last_suggestion_context["strokes"])
    if rendered is None:
        return False

    _draw_rendered_shape(
        canvas,
        rendered,
        last_suggestion_context["color"],
        last_suggestion_context["thickness"],
    )
    last_suggestion_context["selected"] = chosen_name
    last_completed_shape = chosen_name.upper()
    print(f"[PRESET SWAP] Applied suggestion: {chosen_name} ({chosen_conf:.1%})")

    if iot_bridge is not None and iot_bridge.enabled:
        cv_res = last_cv_result
        edge_d = cv_res.get("edge_density", 0.0) if isinstance(cv_res, dict) else (cv_res.edge_density if cv_res is not None else 0.0)
        fill_r = cv_res.get("fill_ratio", 0.0) if isinstance(cv_res, dict) else (cv_res.fill_ratio if cv_res is not None else 0.0)
        iot_bridge.publish_event(
            shape=chosen_name.upper(),
            confidence=chosen_conf,
            edge_density=edge_d,
            fill_ratio=fill_r,
            inference_ms=0.0,
            backend=cnn_predictor.backend if cnn_predictor is not None else "fp32",
        )
    return True


def _clear_hand_buffers(hand_state: HandDrawState) -> None:
    hand_state.current_stroke = []
    hand_state.current_raw_stroke = []
    hand_state.completed_strokes = []
    hand_state.completed_raw_strokes = []
    hand_state.stroke_layer = None
    hand_state.is_drawing = False
    hand_state.previous_point = None


def finish_stroke(hand_state):
    """Commit a hand's buffered strokes, or replace a recognized shape with its clean preset."""
    global last_completed_shape, canvas, last_cv_result, last_suggestion_context

    all_strokes = list(hand_state.completed_strokes)
    if hand_state.current_stroke:
        all_strokes.append(list(hand_state.current_stroke))

    all_raw_strokes = list(hand_state.completed_raw_strokes)
    if hand_state.current_raw_stroke:
        all_raw_strokes.append(list(hand_state.current_raw_stroke))

    if not all_strokes:
        merge_stroke_layer(canvas, hand_state.stroke_layer)
        _clear_hand_buffers(hand_state)
        return

    if is_eraser or not state["shape_enabled"]:
        merge_stroke_layer(canvas, hand_state.stroke_layer)
        _clear_hand_buffers(hand_state)
        return

    t0 = time.perf_counter()
    raw_count = sum(len(s) for s in all_raw_strokes)
    recognition_input = all_raw_strokes if raw_count >= MIN_STROKE_POINTS else all_strokes
    shape_name, confidence, cv_result, top_k = recognize_shape(
        recognition_input,
        color=hand_state.stroke_color,
        thickness=hand_state.stroke_thickness,
        return_top_k=True,
    )
    inference_ms = (time.perf_counter() - t0) * 1000.0
    if cv_result is not None:
        last_cv_result = cv_result

    canvas_before = canvas.copy()

    if shape_name is None:
        last_completed_shape = "Not recognized"
        if top_k and top_k[0][1] >= 0.20:
            last_suggestion_context = {
                "canvas_before": canvas_before,
                "strokes": all_strokes,
                "color": hand_state.stroke_color,
                "thickness": hand_state.stroke_thickness,
                "top_k": top_k,
                "selected": None,
            }
        if cv_result is not None:
            edge_d = cv_result.get("edge_density", 0.0) if isinstance(cv_result, dict) else cv_result.edge_density
            fill_r = cv_result.get("fill_ratio", 0.0) if isinstance(cv_result, dict) else cv_result.fill_ratio
            print(
                f"[CNN+CV] No correction (conf: {confidence:.1%}; "
                f"threshold: {CNN_CONFIDENCE_THRESHOLD:.0%}; "
                f"edge_density: {edge_d:.3f}, fill: {fill_r:.3f})"
            )
        else:
            print(
                f"[CNN] No correction (confidence: {confidence:.1%}; "
                f"threshold: {CNN_CONFIDENCE_THRESHOLD:.0%})"
            )
        merge_stroke_layer(canvas, hand_state.stroke_layer)
        _clear_hand_buffers(hand_state)
        return

    last_completed_shape = shape_name.upper()
    rendered = get_shape_render_points(shape_name, all_strokes)
    _draw_rendered_shape(
        canvas, rendered, hand_state.stroke_color, hand_state.stroke_thickness
    )

    last_suggestion_context = {
        "canvas_before": canvas_before,
        "strokes": all_strokes,
        "color": hand_state.stroke_color,
        "thickness": hand_state.stroke_thickness,
        "top_k": top_k,
        "selected": shape_name,
    }

    if cv_result is not None:
        edge_d = cv_result.get("edge_density", 0.0) if isinstance(cv_result, dict) else cv_result.edge_density
        fill_r = cv_result.get("fill_ratio", 0.0) if isinstance(cv_result, dict) else cv_result.fill_ratio
        print(
            f"[CNN+CV] {shape_name} detected (conf: {confidence:.1%}, "
            f"edge_density: {edge_d:.3f}, fill: {fill_r:.3f})"
        )
    else:
        print(f"[CNN] {shape_name} detected (confidence: {confidence:.1%})")

    if iot_bridge is not None and iot_bridge.enabled:
        edge_d = cv_result.get("edge_density", 0.0) if isinstance(cv_result, dict) else (cv_result.edge_density if cv_result is not None else 0.0)
        fill_r = cv_result.get("fill_ratio", 0.0) if isinstance(cv_result, dict) else (cv_result.fill_ratio if cv_result is not None else 0.0)
        iot_bridge.publish_event(
            shape=shape_name.upper(),
            confidence=confidence,
            edge_density=edge_d,
            fill_ratio=fill_r,
            inference_ms=inference_ms,
            backend=cnn_predictor.backend if cnn_predictor is not None else "fp32",
        )
    _clear_hand_buffers(hand_state)


# ---------- TOOLBAR & SUGGESTION MOUSE CALLBACKS ----------
def handle_mouse(event, x, y, flags, param):
    global show_presets_window

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if y < TOOLBAR_HEIGHT:
        for button in BUTTONS:
            if button["x1"] <= x <= button["x2"]:
                label = button["label"]

                if label in TOOLBAR_LABEL_TO_COLOR:
                    state["color"] = TOOLBAR_LABEL_TO_COLOR[label]
                    state["eraser"] = False
                elif label == "ERASE":
                    state["eraser"] = True
                elif label == "CLEAR":
                    state["clear"] = True
                elif label == "+":
                    state["thickness"] = min(state["thickness"] + 2, 40)
                elif label == "-":
                    state["thickness"] = max(state["thickness"] - 2, 2)
                elif label in ("SHAPE", "SHAPE ON"):
                    state["shape_enabled"] = not state["shape_enabled"]
                elif label == "PRESETS":
                    show_presets_window = not show_presets_window
                break
        return

    for rect in _suggestion_rects:
        if rect["x1"] <= x <= rect["x2"] and rect["y1"] <= y <= rect["y2"]:
            apply_suggestion_choice(rect["idx"])
            break


def handle_presets_mouse(event, x, y, flags, param):
    global active_preset_category, active_trace_guide

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    for tab in _preset_tab_rects:
        if tab["x1"] <= x <= tab["x2"] and tab["y1"] <= y <= tab["y2"]:
            active_preset_category = tab["label"]
            return

    for tile in _preset_tile_rects:
        if tile["x1"] <= x <= tile["x2"] and tile["y1"] <= y <= tile["y2"]:
            chosen = tile["label"]
            active_trace_guide = None if active_trace_guide == chosen else chosen
            return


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


def thumb_extended(landmarks, margin=THUMB_EXTENDED_MARGIN):
    """Orientation-independent thumb extension check relative to pinky MCP (landmark 17)."""
    pinky_mcp = landmarks[17]
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    mx, my, mz = pinky_mcp.x, pinky_mcp.y, getattr(pinky_mcp, "z", 0.0)
    tx, ty, tz = thumb_tip.x, thumb_tip.y, getattr(thumb_tip, "z", 0.0)
    ix, iy, iz = thumb_ip.x, thumb_ip.y, getattr(thumb_ip, "z", 0.0)
    d_tip = math.hypot(tx - mx, ty - my, tz - mz)
    d_ip = math.hypot(ix - mx, iy - my, iz - mz)
    return d_tip > d_ip * margin


def get_gesture(landmarks):
    index_up = finger_extended(landmarks, 8, 6)
    middle_up = finger_extended(landmarks, 12, 10)
    ring_up = finger_extended(landmarks, 16, 14)
    pinky_up = finger_extended(landmarks, 20, 18)
    thumb_up = thumb_extended(landmarks)

    if index_up and middle_up and ring_up and pinky_up and thumb_up:
        return "FULL_STOP"
    if index_up and not middle_up:
        return "DRAW"
    if index_up and middle_up:
        return "PAUSE"
    return "IDLE"


def _draw_suggestion_strip(output, width: int, height: int) -> None:
    global _suggestion_rects
    _suggestion_rects = []
    if last_suggestion_context is None:
        return
    top_k = last_suggestion_context.get("top_k") or []
    if not top_k:
        return
    selected = last_suggestion_context.get("selected")

    cursor_x = 12
    y1 = height - 40
    y2 = height - 10
    for idx, (cls_name, conf) in enumerate(top_k[:3]):
        text = f"{idx + 1}. {format_shape_label(cls_name)} {conf * 100:.0f}%"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        pill_w = tw + 16
        if cursor_x + pill_w > width - 245:
            break
        is_sel = cls_name == selected
        bg = (45, 115, 55) if is_sel else (42, 48, 58)
        border = (120, 240, 140) if is_sel else (95, 110, 130)
        cv2.rectangle(output, (cursor_x, y1), (cursor_x + pill_w, y2), bg, -1)
        cv2.rectangle(output, (cursor_x, y1), (cursor_x + pill_w, y2), border, 1)
        cv2.putText(
            output,
            text,
            (cursor_x + 8, y2 - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (245, 250, 255),
            1,
            cv2.LINE_AA,
        )
        _suggestion_rects.append(
            {"idx": idx, "x1": cursor_x, "y1": y1, "x2": cursor_x + pill_w, "y2": y2}
        )
        cursor_x += pill_w + 6


def main(argv=None):
    global hand_tracker, cnn_predictor, iot_bridge
    global canvas, drawing_color, brush_thickness, is_eraser
    global last_completed_shape, last_cv_result, show_cv_debug
    global show_presets_window, active_trace_guide, last_suggestion_context
    global BUTTONS, _preset_tab_rects, _preset_tile_rects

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
        print(
            f"[CNN] Model loaded: {cnn_predictor.model_path} "
            f"(backend={cnn_predictor.backend}, classes={len(cnn_predictor.classes)})"
        )
        print(f"[CNN] Device: {cnn_predictor.device}")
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
        print(
            "ERROR: Could not open webcam (camera index 0). "
            "Check camera connection and permissions."
        )
        iot_bridge.close()
        hand_tracker.close()
        raise SystemExit(1)

    # ---------- OPEN DRAWING WINDOW ----------
    WINDOW_NAME = "VisionDraw Smart Shapes"
    CV_DEBUG_WINDOW = "CV Preprocessing Stages"
    PRESETS_WINDOW = "VisionDraw Shape Presets"
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, handle_mouse)

    print("=" * 56)
    print("VISIONDRAW AI - CNN SMART SHAPES (50 PRESETS) STARTED")
    print("1 Finger (Index) : Draw / accumulate stroke")
    print("2 Fingers        : Pause (lift pen, keep building shape)")
    print("5 Fingers (Palm) : Full Stop & Recognize / Snap")
    print("Space / Enter    : Commit buffered shape manually")
    print("G                : Toggle 50-Shape Presets Gallery")
    print("Esc              : Clear active Trace Guide")
    print("C / E / 1-5 / +- : Clear / Eraser / Color / Size")
    print("S / T / P / Q    : Save / Toggle Shapes / CV View / Quit")
    print("=" * 56)

    prev_loop_time = time.perf_counter()
    last_telemetry_time = prev_loop_time
    fps_estimate = 0.0
    hand_states = {}
    presets_window_open = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read camera frame.")
                break

            now_loop = time.perf_counter()
            loop_dt = now_loop - prev_loop_time
            prev_loop_time = now_loop
            if loop_dt > 0:
                inst_fps = 1.0 / loop_dt
                fps_estimate = (
                    inst_fps
                    if fps_estimate == 0.0
                    else (0.15 * inst_fps + 0.85 * fps_estimate)
                )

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
            BUTTONS = compute_toolbar_buttons(width)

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
                last_suggestion_context = None
                state["clear"] = False
                print("Canvas cleared.")

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detected_hands = hand_tracker.detect_hands_and_draw(frame, rgb_frame)
            matched_pairs, disappeared_ids = match_hands_to_tracks(
                hand_states, detected_hands
            )

            for tid in disappeared_ids:
                hs = hand_states.pop(tid)
                if hs.has_buffered_strokes or hs.is_drawing:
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
                    frame, current_point, max(5, brush_thickness), pointer_color, -1
                )

                if hs.gesture == "DRAW":
                    hs.full_stop_frames = 0
                    hs.committed_on_stop = False
                    if is_eraser:
                        if hs.has_buffered_strokes:
                            hs.is_drawing = False
                            finish_stroke(hs)
                        hs.is_drawing = True
                        if hs.previous_point is not None:
                            cv2.line(
                                canvas,
                                hs.previous_point,
                                current_point,
                                (0, 0, 0),
                                brush_thickness * 3,
                            )
                    else:
                        if hs.stroke_layer is None:
                            hs.stroke_layer = np.zeros_like(canvas)
                            hs.stroke_color = drawing_color
                            hs.stroke_thickness = brush_thickness
                        if not hs.is_drawing:
                            hs.is_drawing = True
                            hs.current_stroke = [current_point]
                            hs.current_raw_stroke = [(x, y)]
                        elif hs.previous_point is not None:
                            cv2.line(
                                hs.stroke_layer,
                                hs.previous_point,
                                current_point,
                                hs.stroke_color,
                                hs.stroke_thickness,
                                cv2.LINE_AA,
                            )
                            hs.current_stroke.append(current_point)
                            hs.current_raw_stroke.append((x, y))

                    hs.previous_point = current_point

                elif hs.gesture == "FULL_STOP":
                    if hs.is_drawing:
                        if not is_eraser and len(hs.current_stroke) >= 2:
                            hs.completed_strokes.append(list(hs.current_stroke))
                            hs.completed_raw_strokes.append(list(hs.current_raw_stroke))
                        hs.current_stroke = []
                        hs.current_raw_stroke = []
                        hs.is_drawing = False
                    hs.previous_point = None
                    hs.full_stop_frames += 1
                    if (
                        hs.full_stop_frames >= FULL_STOP_CONFIRM_FRAMES
                        and not hs.committed_on_stop
                        and hs.has_buffered_strokes
                    ):
                        finish_stroke(hs)
                        hs.committed_on_stop = True

                else:
                    # PAUSE or IDLE: lift pen without committing buffered strokes
                    hs.full_stop_frames = 0
                    hs.committed_on_stop = False
                    if hs.is_drawing:
                        if not is_eraser and len(hs.current_stroke) >= 2:
                            hs.completed_strokes.append(list(hs.current_stroke))
                            hs.completed_raw_strokes.append(list(hs.current_raw_stroke))
                        hs.current_stroke = []
                        hs.current_raw_stroke = []
                        hs.is_drawing = False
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

            if active_trace_guide:
                output = draw_trace_guide(output, active_trace_guide, TOOLBAR_HEIGHT)

            # ---------- TOOLBAR ----------
            cv2.rectangle(
                output, (0, 0), (width, TOOLBAR_HEIGHT), (35, 35, 35), -1
            )

            for button in BUTTONS:
                x1, x2 = button["x1"], button["x2"]
                color, label = button["color"], button["label"]

                if label == "SHAPE" and not state["shape_enabled"]:
                    color = (70, 70, 70)
                elif label == "PRESETS" and show_presets_window:
                    color = (195, 145, 35)

                cv2.rectangle(output, (x1, 10), (x2, 48), color, -1)

                text_color = (
                    (0, 0, 0)
                    if label in ("YEL", "WHT", "GRN")
                    or (label == "PRESETS" and show_presets_window)
                    else (255, 255, 255)
                )

                cv2.putText(
                    output,
                    label,
                    (x1 + 4, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.37,
                    text_color,
                    1,
                    cv2.LINE_AA,
                )

            tool_name = "ERASER" if is_eraser else "BRUSH"
            shape_status = f"ON ({len(cnn_predictor.classes)})" if state["shape_enabled"] else "OFF"
            buffered_count = sum(
                len(hs.completed_strokes) + (1 if hs.current_stroke else 0)
                for hs in hand_states.values()
            )
            buf_text = f" | Buf: {buffered_count}" if buffered_count > 0 else ""

            status = (
                f"Gesture: {gesture} | {tool_name}({brush_thickness}) | "
                f"Shapes: {shape_status}{buf_text}"
            )
            cv2.putText(
                output,
                status,
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            _draw_suggestion_strip(output, width, height)

            cv2.putText(
                output,
                f"Last shape: {last_completed_shape}",
                (max(10, width - 235), height - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_NAME, output)
            if show_cv_debug and last_cv_result is not None:
                cv2.imshow(CV_DEBUG_WINDOW, render_cv_debug_panel(last_cv_result))

            if show_presets_window:
                gallery_img, _preset_tab_rects, _preset_tile_rects = render_presets_gallery(
                    active_category=active_preset_category,
                    selected_shape=active_trace_guide,
                )
                if not presets_window_open:
                    cv2.namedWindow(PRESETS_WINDOW)
                    cv2.setMouseCallback(PRESETS_WINDOW, handle_presets_mouse)
                    presets_window_open = True
                cv2.imshow(PRESETS_WINDOW, gallery_img)
            elif presets_window_open:
                try:
                    cv2.destroyWindow(PRESETS_WINDOW)
                except cv2.error:
                    pass
                presets_window_open = False

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == 27:  # Esc
                active_trace_guide = None
            elif key in (32, 13):  # Space / Enter -> manual commit
                for hs in hand_states.values():
                    if hs.has_buffered_strokes:
                        hs.is_drawing = False
                        finish_stroke(hs)
            elif key == ord("g"):
                show_presets_window = not show_presets_window
            elif key == ord("c"):
                canvas[:] = 0
                hand_states.clear()
                last_completed_shape = "None"
                last_cv_result = None
                last_suggestion_context = None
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
                    print("Failed to save drawing.")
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
