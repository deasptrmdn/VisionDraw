
import cv2
import mediapipe as mp
import numpy as np

# ==============================
# 1. SETUP MEDIAPIPE
# ==============================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==============================
# 2. BUKA WEBCAM
# ==============================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Gagal membuka kamera")
    hands.close()
    raise SystemExit

# ==============================
# 3. SIAPKAN KANVAS
# ==============================
canvas = None
previous_point = None

# Warna garis dalam format BGR (biru, hijau, merah)
drawing_color = (0, 0, 255)
brush_thickness = 5

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca frame kamera")
        break

    # Mirror kamera supaya gerakan terasa natural
    frame = cv2.flip(frame, 1)

    # Buat kanvas sesuai ukuran frame webcam
    if canvas is None:
        canvas = np.zeros_like(frame)

    # ==============================
    # 4. DETEKSI TANGAN
    # ==============================
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        # Tampilkan landmark tangan
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # Landmark 8 = ujung jari telunjuk
        fingertip = hand_landmarks.landmark[8]

        height, width, _ = frame.shape
        x = int(fingertip.x * width)
        y = int(fingertip.y * height)

        current_point = (x, y)

        # Tandai ujung telunjuk
        cv2.circle(
            frame,
            current_point,
            10,
            drawing_color,
            -1
        )

        # Hubungkan posisi sebelumnya dengan posisi sekarang
        if previous_point is not None:
            cv2.line(
                canvas,
                previous_point,
                current_point,
                drawing_color,
                brush_thickness
            )

        # Simpan posisi untuk frame berikutnya
        previous_point = current_point

    else:
        # Jangan hubungkan garis ketika tangan hilang
        previous_point = None

    # ==============================
    # 5. GABUNGKAN KANVAS DAN WEBCAM
    # ==============================
    frame = cv2.add(frame, canvas)

    # Petunjuk penggunaan
    cv2.putText(
        frame,
        "Move your index finger to draw",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Press C: Clear | Q: Quit",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Tampilkan hasil
    cv2.imshow("VisionDraw - Virtual Drawing", frame)

    # ==============================
    # 6. KONTROL KEYBOARD
    # ==============================
    key = cv2.waitKey(1) & 0xFF

    if key == ord("c"):
        canvas = np.zeros_like(frame)
        previous_point = None
        print("Kanvas dibersihkan")

    elif key == ord("q"):
        break

# ==============================
# 7. BERSIHKAN RESOURCE
# ==============================
cap.release()
hands.close()
cv2.destroyAllWindows()
