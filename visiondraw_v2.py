
import cv2
import numpy as np
import math
import time

from hand_tracker import HandTracker

try:
    from shape_recognizer import ShapeRecognizer
except Exception:
    ShapeRecognizer = None

# ==================================================
# VISIONDRAW V2
# Gesture-Controlled Virtual Drawing
# ==================================================

# ---------- MEDIAPIPE SETUP ----------
hands = HandTracker(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
print(f"HandTracker backend: {hands.backend}")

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

drawing_color = (0, 0, 255)  # Merah, format BGR
brush_thickness = 6
is_eraser = False
is_drawing = False

# Smoothing: makin kecil, makin halus tetapi makin lambat
SMOOTHING_FACTOR = 0.35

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
]

# State yang dibaca oleh callback toolbar
state = {
    "color": drawing_color,
    "thickness": brush_thickness,
    "eraser": is_eraser,
    "clear": False,
}

def handle_mouse(event, x, y, flags, param):
    """Menangani klik pada tombol toolbar."""
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if y >= TOOLBAR_HEIGHT:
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
                state["thickness"] = min(
                    state["thickness"] + 2, 40
                )

            elif label == "-":
                state["thickness"] = max(
                    state["thickness"] - 2, 2
                )

            break

# ---------- HELPER: FINGER GESTURES ----------
def finger_is_up(landmarks, tip_id, pip_id):
    """
    Untuk telunjuk, tengah, manis, dan kelingking.
    Jari dianggap terangkat jika ujungnya lebih tinggi
    daripada sendi PIP pada gambar webcam.
    """
    return landmarks[tip_id].y < landmarks[pip_id].y

def get_gesture(landmarks):
    """
    Index saja terangkat       -> DRAW
    Index + middle terangkat   -> PAUSE
    Selain itu                 -> IDLE
    """
    index_up = finger_is_up(landmarks, 8, 6)
    middle_up = finger_is_up(landmarks, 12, 10)

    if index_up and not middle_up:
        return "DRAW"

    if index_up and middle_up:
        return "PAUSE"

    return "IDLE"

# ---------- SHAPE RECOGNIZER (OPTIONAL) ----------
recognizer = None
if ShapeRecognizer is not None:
    try:
        recognizer = ShapeRecognizer(use_quantized=True)
        print(f"ShapeRecognizer loaded ({recognizer.model_variant})")
    except Exception as exc:
        print(f"ShapeRecognizer disabled: {exc}")

last_recognition = None

# ---------- OPEN DRAWING WINDOW ----------
WINDOW_NAME = "VisionDraw V2"
cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, handle_mouse)

print("=" * 45)
print("VISIONDRAW V2 STARTED")
print("Index only       : Draw")
print("Index + middle   : Pause drawing")
print("C                : Clear canvas")
print("E                : Toggle eraser")
print("1-5              : Choose color")
print("+ / -            : Brush thickness")
print("R                : Recognize drawn shape")
print("S                : Save drawing")
print("Q                : Quit")
print("=" * 45)

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("ERROR: Gagal membaca frame kamera.")
            break

        # Mirror agar gerakan terasa natural
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        if canvas is None:
            canvas = np.zeros_like(frame)

        # Apply toolbar state
        drawing_color = state["color"]
        brush_thickness = state["thickness"]
        is_eraser = state["eraser"]

        if state["clear"]:
            canvas[:] = 0
            previous_point = None
            smoothed_point = None
            last_recognition = None
            state["clear"] = False
            print("Canvas cleared.")

        # ---------- HAND DETECTION ----------
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        lm = hands.detect_and_draw(frame, rgb_frame)

        gesture = "NO HAND"
        current_point = None

        if lm is not None:
            gesture = get_gesture(lm)

            # Koordinat ujung telunjuk, dibatasi ke frame
            x = max(0, min(width - 1, int(lm[8].x * width)))
            y = max(0, min(height - 1, int(lm[8].y * height)))

            raw_point = np.array([x, y], dtype=np.float32)

            # ---------- COORDINATE SMOOTHING ----------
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
                frame,
                current_point,
                max(5, brush_thickness),
                (0, 255, 255),
                -1
            )

            # ---------- DRAWING ----------
            if gesture == "DRAW":
                is_drawing = True

                if previous_point is not None:
                    if is_eraser:
                        # Eraser removes marks from the canvas
                        cv2.line(
                            canvas,
                            previous_point,
                            current_point,
                            (0, 0, 0),
                            brush_thickness * 3
                        )
                    else:
                        cv2.line(
                            canvas,
                            previous_point,
                            current_point,
                            drawing_color,
                            brush_thickness,
                            cv2.LINE_AA
                        )

                previous_point = current_point

            else:
                # Stop the stroke when gesture changes
                is_drawing = False
                previous_point = None

        else:
            # Do not connect strokes across missing detections
            previous_point = None
            smoothed_point = None
            is_drawing = False

        # ---------- COMBINE CANVAS + CAMERA ----------
        output = cv2.add(frame, canvas)

        # ---------- DRAW TOOLBAR ----------
        cv2.rectangle(
            output,
            (0, 0),
            (width, TOOLBAR_HEIGHT),
            (35, 35, 35),
            -1
        )

        for button in BUTTONS:
            x1 = button["x1"]
            x2 = button["x2"]
            color = button["color"]
            label = button["label"]

            cv2.rectangle(
                output,
                (x1, 10),
                (x2, 48),
                color,
                -1
            )

            # Dark text for light buttons
            text_color = (0, 0, 0) if label in (
                "YELLOW", "WHITE", "GREEN"
            ) else (255, 255, 255)

            if label in ("ERASE", "CLEAR", "+", "-"):
                text_color = (255, 255, 255)

            cv2.putText(
                output,
                label,
                (x1 + 5, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                text_color,
                1,
                cv2.LINE_AA
            )

        # ---------- STATUS ----------
        if is_eraser:
            tool_name = "ERASER"
        else:
            tool_name = "BRUSH"

        status = (
            f"Gesture: {gesture} | Tool: {tool_name} | "
            f"Size: {brush_thickness}"
        )
        if last_recognition is not None:
            status += (
                f" | Shape: {last_recognition.label.upper()} "
                f"({last_recognition.confidence * 100:.1f}%, "
                f"{last_recognition.latency_ms:.1f} ms)"
            )
            if last_recognition.bbox is not None:
                bx1, by1, bx2, by2 = last_recognition.bbox
                cv2.rectangle(output, (bx1, by1), (bx2, by2), (0, 255, 255), 2)

        cv2.putText(
            output,
            status,
            (12, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.imshow(WINDOW_NAME, output)

        # ---------- KEYBOARD CONTROLS ----------
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("c"):
            canvas[:] = 0
            previous_point = None
            smoothed_point = None
            last_recognition = None
            print("Canvas cleared.")

        elif key == ord("r"):
            if recognizer is None:
                print("ShapeRecognizer unavailable. Run train_shape_cnn.py first.")
            else:
                last_recognition = recognizer.predict_canvas(canvas)
                if last_recognition is None:
                    print("Canvas is empty - draw a shape first.")
                else:
                    print(
                        f"Recognized: {last_recognition.label} "
                        f"({last_recognition.confidence * 100:.2f}%) | "
                        f"Latency: {last_recognition.latency_ms:.2f} ms | "
                        f"EdgeDensity: {last_recognition.edge_density:.2f} | "
                        f"Model: {last_recognition.model_variant}"
                    )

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
            state["thickness"] = min(
                state["thickness"] + 2, 40
            )

        elif key in (ord("-"), ord("_")):
            state["thickness"] = max(
                state["thickness"] - 2, 2
            )

        elif key == ord("s"):
            filename = time.strftime(
                "visiondraw_%Y%m%d_%H%M%S.png"
            )
            if cv2.imwrite(filename, canvas):
                print(f"Drawing saved: {filename}")
            else:
                print("Gagal menyimpan gambar.")

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
