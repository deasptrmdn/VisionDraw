import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ============================================================
# VISIONDRAW SMART SHAPES
# Original drawing features + automatic shape correction
# ============================================================

# ---------- MEDIAPIPE SETUP ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------- CAMERA SETUP ----------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Kamera tidak dapat dibuka.")
    hands.close()
    raise SystemExit

# ---------- DRAWING STATE ----------
canvas = None
previous_point = None
smoothed_point = None
drawing_color = (0, 0, 255)  # BGR: merah
brush_thickness = 6
is_eraser = False
is_drawing = False

SMOOTHING_FACTOR = 0.35

# Smart Shapes settings
SHAPE_CORRECTION_ENABLED = True
MIN_STROKE_POINTS = 18
MIN_SHAPE_SIZE = 35
SHAPE_MATCH_THRESHOLD = 0.42

current_stroke = []
stroke_base_canvas = None
last_completed_shape = "None"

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


def normalize_contour(points, size=200):
    """Scale a stroke contour into a common square for shape comparison."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    span = max_xy - min_xy

    if min(span) < 1:
        return None

    scale = 150.0 / max(span)
    normalized = (pts - min_xy) * scale
    offset = (size - normalized.max(axis=0) - normalized.min(axis=0)) / 2
    normalized = normalized + offset
    return np.round(normalized).astype(np.int32).reshape((-1, 1, 2))


def recognize_shape(stroke_points):
    """
    Recognize a roughly closed hand-drawn outline.
    Uses OpenCV contour shape matching, not a trained ML model.
    """
    if len(stroke_points) < MIN_STROKE_POINTS:
        return None, None

    pts = np.array(stroke_points, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(pts)

    if w < MIN_SHAPE_SIZE or h < MIN_SHAPE_SIZE:
        return None, None

    # Reject very long, narrow strokes (for example, ordinary writing).
    aspect_ratio = min(w, h) / max(w, h)
    if aspect_ratio < 0.42:
        return None, None

    # Draw the path into a local mask and close the endpoints for comparison.
    pad = 15
    local = pts - np.array([x - pad, y - pad])
    mask = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    cv2.polylines(mask, [local.reshape(-1, 1, 2)], False, 255, 3)
    cv2.line(mask, tuple(local[0]), tuple(local[-1]), 255, 3)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None, None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 80:
        return None, None

    normalized = normalize_contour(contour)
    if normalized is None:
        return None, None

    best_name = None
    best_score = float("inf")

    for name, template in SHAPE_TEMPLATES.items():
        score = cv2.matchShapes(
            normalized, template, cv2.CONTOURS_MATCH_I1, 0.0
        )
        if score < best_score:
            best_name = name
            best_score = score

    # A conservative threshold reduces false corrections.
    if best_score <= SHAPE_MATCH_THRESHOLD:
        return best_name, best_score

    return None, best_score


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
        template[:, 0] = (template[:, 0] - 100) / 150.0 * w + x
        template[:, 1] = (template[:, 1] - 100) / 150.0 * h + y
        return ("POLYGON", np.round(template).astype(np.int32))

    return None


def finish_stroke():
    """Replace a recognized rough shape with a clean outline."""
    global current_stroke, last_completed_shape, canvas, stroke_base_canvas

    if not current_stroke or is_eraser or not state["shape_enabled"]:
        current_stroke = []
        return

    shape_name, score = recognize_shape(current_stroke)

    if shape_name is None:
        last_completed_shape = "Not recognized"
        current_stroke = []
        stroke_base_canvas = None
        return

    # Restore the canvas from before this stroke so the rough outline disappears.
    if stroke_base_canvas is not None:
        canvas[:] = stroke_base_canvas

    last_completed_shape = shape_name
    rendered = get_shape_render_points(shape_name, current_stroke)
    if rendered is not None:
        kind = rendered[0]
        if kind == "CIRCLE":
            _, center, radius = rendered
            cv2.circle(
                canvas, center, radius, drawing_color,
                brush_thickness, cv2.LINE_AA
            )
        elif kind == "POLYGON":
            polygon = rendered[1].reshape(-1, 1, 2)
            cv2.polylines(
                canvas, [polygon], True, drawing_color,
                brush_thickness, cv2.LINE_AA
            )

    print(f"Smart Shapes: {shape_name} detected (score: {score:.3f})")
    current_stroke = []
    stroke_base_canvas = None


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
def finger_is_up(landmarks, tip_id, pip_id):
    return landmarks[tip_id].y < landmarks[pip_id].y


def get_gesture(landmarks):
    index_up = finger_is_up(landmarks, 8, 6)
    middle_up = finger_is_up(landmarks, 12, 10)

    if index_up and not middle_up:
        return "DRAW"
    if index_up and middle_up:
        return "PAUSE"
    return "IDLE"


# ---------- OPEN DRAWING WINDOW ----------
WINDOW_NAME = "VisionDraw Smart Shapes"
cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, handle_mouse)

print("=" * 52)
print("VISIONDRAW SMART SHAPES STARTED")
print("Index only       : Draw")
print("Index + middle   : Pause / finish stroke")
print("C                : Clear canvas")
print("E                : Toggle eraser")
print("1-5              : Choose color")
print("+ / -            : Brush thickness")
print("S                : Save drawing")
print("T                : Toggle Smart Shapes")
print("Q                : Quit")
print("=" * 52)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Gagal membaca frame kamera.")
            break

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        if canvas is None:
            canvas = np.zeros_like(frame)

        drawing_color = state["color"]
        brush_thickness = state["thickness"]
        is_eraser = state["eraser"]

        if state["clear"]:
            canvas[:] = 0
            previous_point = None
            smoothed_point = None
            current_stroke = []
            last_completed_shape = "None"
            state["clear"] = False
            print("Canvas cleared.")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        gesture = "NO HAND"
        current_point = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            lm = hand_landmarks.landmark

            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            gesture = get_gesture(lm)

            x = max(0, min(width - 1, int(lm[8].x * width)))
            y = max(TOOLBAR_HEIGHT + 1, min(height - 1, int(lm[8].y * height)))
            raw_point = np.array([x, y], dtype=np.float32)

            if smoothed_point is None:
                smoothed_point = raw_point
            else:
                smoothed_point = (
                    SMOOTHING_FACTOR * raw_point
                    + (1 - SMOOTHING_FACTOR) * smoothed_point
                )

            sx, sy = smoothed_point.astype(int)
            current_point = (sx, sy)

            cv2.circle(
                frame, current_point, max(5, brush_thickness),
                (0, 255, 255), -1
            )

            if gesture == "DRAW":
                if not is_drawing:
                    current_stroke = []
                    stroke_base_canvas = canvas.copy()
                is_drawing = True

                if previous_point is not None:
                    if is_eraser:
                        cv2.line(
                            canvas, previous_point, current_point,
                            (0, 0, 0), brush_thickness * 3
                        )
                        current_stroke = []
                    else:
                        cv2.line(
                            canvas, previous_point, current_point,
                            drawing_color, brush_thickness, cv2.LINE_AA
                        )
                        current_stroke.append(current_point)

                previous_point = current_point

            else:
                if is_drawing:
                    is_drawing = False
                    finish_stroke()
                previous_point = None

        else:
            if is_drawing:
                is_drawing = False
                finish_stroke()

            previous_point = None
            smoothed_point = None

        output = cv2.add(frame, canvas)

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

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("c"):
            canvas[:] = 0
            previous_point = None
            smoothed_point = None
            current_stroke = []
            last_completed_shape = "None"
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
            if cv2.imwrite(filename, canvas):
                print(f"Drawing saved: {filename}")
            else:
                print("Gagal menyimpan gambar.")
        elif key == ord("t"):
            state["shape_enabled"] = not state["shape_enabled"]
            print("Smart Shapes:", state["shape_enabled"])

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
