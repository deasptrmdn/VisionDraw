import argparse
from dataclasses import dataclass, field
import math
import cv2
import numpy as np
import time
import torch

from hand_tracker import DetectedHand, HandTracker
from iot_bridge import IoTBridge
from predictor import DEFAULT_MODEL_PATH, VisionDrawPredictor

# ============================================================
# VISIONDRAW SMART SHAPES
# Original drawing features + CV preprocessing + CNN correction
# ============================================================

MODEL_PATH = DEFAULT_MODEL_PATH
CNN_CONFIDENCE_THRESHOLD = 0.65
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

def _shape_template(name):
    """Canonical closed contours in a 200x200 coordinate system."""
    cx = cy = 100
    def circle(rx=72, ry=None, offset=(0, 0)):
        ry = rx if ry is None else ry
        a = np.linspace(0, 2*np.pi, 100, endpoint=False)
        return np.column_stack((cx+offset[0]+rx*np.cos(a), cy+offset[1]+ry*np.sin(a))).astype(np.float32)
    def poly(p): return np.asarray(p, dtype=np.float32)
    def regular(n, rx=75, ry=75):
        a = np.linspace(-np.pi/2, 3*np.pi/2, n, endpoint=False)
        return np.column_stack((cx+rx*np.cos(a), cy+ry*np.sin(a))).astype(np.float32)
    def star(n, inner=.43):
        p=[]
        for i in range(2*n):
            r=78 if i%2==0 else 78*inner
            a=-np.pi/2+i*np.pi/n
            p.append([cx+r*np.cos(a),cy+r*np.sin(a)])
        return poly(p)
    if name in ("circle","ring"): return [circle(), circle(37)] if name=="ring" else [circle()]
    if name=="ellipse": return [circle(82,52)]
    if name=="semicircle": return [np.vstack((np.column_stack((100+72*np.cos(np.linspace(np.pi,2*np.pi,50)),100+72*np.sin(np.linspace(np.pi,2*np.pi,50)))),[[172,100],[28,100]]))]
    if name=="quarter_circle": return [np.vstack((np.column_stack((100+72*np.cos(np.linspace(-np.pi/2,0,40)),100+72*np.sin(np.linspace(-np.pi/2,0,40)))),[[100,100],[100,28]]))]
    if name=="triangle":
        # Generic scalene triangle: deliberately distinct from the named variants.
        return [poly([[100,22],[178,168],[28,145]])]
    if name=="equilateral_triangle":
        # Three equal sides, centered and symmetric.
        return [poly([[100,22],[177.9,157],[22.1,157]])]
    if name=="isosceles_triangle":
        # Two equal sides, with a taller profile than the equilateral variant.
        return [poly([[100,15],[168,178],[32,178]])]
    if name=="right_triangle": return [poly([[28,28],[28,172],[172,172]])]
    if name=="inverted_triangle": return [poly([[22,32],[178,32],[100,178]])]
    if name=="square": return [poly([[30,30],[170,30],[170,170],[30,170]])]
    if name=="rectangle": return [poly([[18,55],[182,55],[182,145],[18,145]])]
    if name=="rounded_rectangle":
        pts=[]
        for x,y,a0 in [(145,55,-90),(145,145,0),(55,145,90),(55,55,180)]:
            a=np.radians(np.linspace(a0,a0+90,15)); pts.extend([[x+20*np.cos(t),y+20*np.sin(t)] for t in a])
        return [poly(pts)]
    if name=="parallelogram": return [poly([[55,30],[180,30],[145,170],[20,170]])]
    if name=="rhombus": return [poly([[100,20],[180,100],[100,180],[20,100]])]
    if name=="trapezoid": return [poly([[55,30],[145,30],[180,170],[20,170]])]
    if name=="kite": return [poly([[100,20],[172,82],[100,180],[28,82]])]
    sides={"pentagon":5,"hexagon":6,"heptagon":7,"octagon":8,"nonagon":9,"decagon":10}
    if name in sides: return [regular(sides[name])]
    if name=="gear":
        p=[]
        for i in range(48):
            a=-np.pi/2+2*np.pi*i/48; r=77 if i%4<2 else 61
            p.append([100+r*np.cos(a),100+r*np.sin(a)])
        return [poly(p)]
    if name=="cube": return [poly([[45,65],[100,35],[160,65],[105,98],[45,65],[45,145],[105,178],[160,145],[160,65],[105,98],[105,178]])]
    if name=="cylinder": return [poly([[35,65],[35,140],[100,165],[165,140],[165,65],[100,40]]), circle(65,20,(0,-35))]
    if name=="cone": return [poly([[100,25],[25,165],[175,165]]), circle(75,18,(0,65))]
    if name=="pyramid": return [poly([[100,25],[25,165],[175,165],[100,25],[100,105],[25,165],[100,105],[175,165]])]
    if name=="hexagram":
        # Star of David: two separately closed, overlapping equilateral triangles.
        return [
            poly([[100,18],[178,153],[22,153]]),
            poly([[100,182],[22,47],[178,47]])
        ]
    if name=="bowtie": return [poly([[25,40],[100,100],[175,40],[175,160],[100,100],[25,160]])]
    if name=="hourglass": return [poly([[25,25],[175,25],[100,100],[175,175],[25,175],[100,100]])]
    if name=="teardrop":
        # Single pointed top and a broad, smoothly rounded bottom.
        def bezier(p0, p1, p2, p3, count=35):
            t=np.linspace(0.0,1.0,count,endpoint=False)
            omt=1.0-t
            return (
                (omt**3)[:,None]*np.asarray(p0)
                + (3*omt**2*t)[:,None]*np.asarray(p1)
                + (3*omt*t**2)[:,None]*np.asarray(p2)
                + (t**3)[:,None]*np.asarray(p3)
            )
        segments = [
            bezier((100,18),(150,38),(180,92),(165,125)),
            bezier((165,125),(150,165),(125,180),(100,180)),
            bezier((100,180),(75,180),(50,165),(35,125)),
            bezier((35,125),(20,92),(50,38),(100,18), count=36),
        ]
        return [poly(np.vstack(segments))]
    if name=="clover":
        a=np.linspace(0,2*np.pi,120); r=48+25*(1+np.cos(4*a))/2
        return [poly(np.column_stack((100+r*np.cos(a),100+r*np.sin(a))))]
    if name.endswith("_point_star"): return [star(int(name.split("_")[0]))]
    if name=="cross": return [poly([[75,20],[125,20],[125,75],[180,75],[180,125],[125,125],[125,180],[75,180],[75,125],[20,125],[20,75],[75,75]])]
    if name=="x_shape": return [poly([[30,20],[100,75],[170,20],[180,30],[115,100],[180,170],[170,180],[100,115],[30,180],[20,170],[85,100],[20,30]])]
    if name=="chevron": return [poly([[20,55],[100,105],[180,55],[180,95],[100,145],[20,95]])]
    if name.startswith("arrow_"):
        p=poly([[100,15],[175,90],[130,90],[130,180],[70,180],[70,90],[25,90]])
        d=name.split("_")[1]
        if d=="down": p[:,1]=200-p[:,1]
        elif d=="left": p=np.column_stack((p[:,1],200-p[:,0]))
        elif d=="right": p=np.column_stack((200-p[:,1],p[:,0]))
        return [p]
    if name=="double_arrow": return [poly([[100,15],[165,75],[130,75],[130,125],[165,125],[100,185],[35,125],[70,125],[70,75],[35,75]])]
    if name=="crescent":
        # Single closed crescent contour: outer arc followed by the inner return arc.
        outer_a=np.linspace(np.radians(55),np.radians(305),90)
        inner_a=np.linspace(np.radians(300),np.radians(60),90)
        outer=np.column_stack((100+76*np.cos(outer_a),100+80*np.sin(outer_a)))
        inner=np.column_stack((125+66*np.cos(inner_a),100+69*np.sin(inner_a)))
        return [poly(np.vstack((outer,inner)))]
    if name=="heart":
        t=np.linspace(0,2*np.pi,120); x=16*np.sin(t)**3; y=13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t)
        return [poly(np.column_stack((100+x*4.7,100-y*4.7)))]
    return [regular(6)]


def get_shape_render_points(shape_name, stroke_points):
    pts=np.asarray(stroke_points,dtype=np.int32)
    x,y,w,h=cv2.boundingRect(pts)
    if w<2 or h<2: return None
    contours=[]
    for template in _shape_template(shape_name.lower()):
        q=template.copy()
        q[:,0]=x+q[:,0]/200.0*w
        q[:,1]=y+q[:,1]/200.0*h
        contours.append(np.round(q).astype(np.int32))
    return ("MULTI",contours)


def render_cv_debug_panel(cv_result, tile_w=180, tile_h=135):
    stages=cv_result if isinstance(cv_result,dict) else getattr(cv_result,"stages",{})
    keys=[("gray","Grayscale"),("binary","Binary"),("morph","Cleaned"),("roi","64x64 ROI")]
    tiles=[]
    for key,title in keys:
        im=stages.get(key)
        if im is None: tile=np.zeros((tile_h,tile_w,3),np.uint8)
        else:
            im=cv2.resize(im,(tile_w,tile_h),interpolation=cv2.INTER_NEAREST if key=="roi" else cv2.INTER_AREA)
            tile=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR) if im.ndim==2 else im.copy()
        cv2.rectangle(tile,(0,0),(tile_w,22),(25,25,25),-1)
        cv2.putText(tile,title,(6,15),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,255,255),1,cv2.LINE_AA)
        tiles.append(tile)
    return np.vstack((np.hstack(tiles[:2]),np.hstack(tiles[2:])))


# ---------- CNN SHAPE RECOGNITION ----------
def recognize_shape(stroke_points, color=None, thickness=None):
    """Convert a completed stroke to a mask and classify it with the CNN."""
    if cnn_predictor is None:
        raise RuntimeError("CNN predictor has not been initialized.")
    if canvas is None:
        raise RuntimeError("Drawing canvas is not initialized.")
    if stroke_points is None or len(stroke_points) < 2:
        return None, 0.0, None

    height, width = canvas.shape[:2]
    stroke_mask = np.zeros((height, width), dtype=np.uint8)
    points = np.asarray(stroke_points, dtype=np.int32).reshape(-1, 1, 2)
    line_width = max(5, int(thickness or brush_thickness))
    cv2.polylines(stroke_mask, [points], False, 255, line_width, cv2.LINE_AA)
    for point in points.reshape(-1, 2):
        cv2.circle(
            stroke_mask, tuple(map(int, point)),
            max(2, line_width // 2), 255, -1, cv2.LINE_AA
        )

    return cnn_predictor.predict_stroke(
        stroke_mask,
        stroke_points=stroke_points,
        confidence_threshold=CNN_CONFIDENCE_THRESHOLD,
        heart_threshold=HEART_CONFIDENCE_THRESHOLD,
    )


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
                f"edge_density: {cv_result.get('edge_density', 0.0):.3f}, "
                f"fill: {cv_result.get('fill_ratio', 0.0):.3f})"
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
        elif kind == "MULTI":
            for contour in rendered[1]:
                cv2.polylines(
                    canvas, [contour.reshape(-1, 1, 2)], True,
                    hand_state.stroke_color, hand_state.stroke_thickness, cv2.LINE_AA
                )

    if cv_result is not None:
        print(
            f"[CNN+CV] {shape_name} detected (conf: {confidence:.1%}, "
            f"edge_density: {cv_result.get('edge_density', 0.0):.3f}, "
            f"fill: {cv_result.get('fill_ratio', 0.0):.3f})"
        )
    else:
        print(f"[CNN] {shape_name} detected (confidence: {confidence:.1%})")

    if iot_bridge is not None and iot_bridge.enabled:
        iot_bridge.publish_event(
            shape=shape_name,
            confidence=confidence,
            edge_density=cv_result.get("edge_density", 0.0) if isinstance(cv_result, dict) else (cv_result.edge_density if cv_result is not None else 0.0),
            fill_ratio=cv_result.get("fill_ratio", 0.0) if isinstance(cv_result, dict) else (cv_result.fill_ratio if cv_result is not None else 0.0),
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
