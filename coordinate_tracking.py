
import cv2
import mediapipe as mp
import math

# Setup MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Buka webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Gagal membuka kamera")
    hands.close()
    raise SystemExit

# Menyimpan posisi ujung jari sebelumnya
previous_point = None

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca frame kamera")
        break

    # Mirror kamera
    frame = cv2.flip(frame, 1)

    # Konversi BGR ke RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Deteksi tangan
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        # Gambar landmark tangan
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # Ambil koordinat ujung telunjuk (landmark 8)
        fingertip = hand_landmarks.landmark[8]
        height, width, _ = frame.shape

        x = int(fingertip.x * width)
        y = int(fingertip.y * height)

        current_point = (x, y)

        # Tandai ujung telunjuk
        cv2.circle(frame, current_point, 10, (0, 0, 255), -1)

        # Hitung perpindahan dari posisi sebelumnya
        if previous_point is not None:
            dx = x - previous_point[0]
            dy = y - previous_point[1]

            distance = math.sqrt(dx**2 + dy**2)

            cv2.putText(
                frame,
                f"Movement: {distance:.1f} px",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # Tampilkan koordinat saat ini
        cv2.putText(
            frame,
            f"Position: ({x}, {y})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Simpan posisi untuk frame berikutnya
        previous_point = current_point

    else:
        # Reset jika tangan tidak terdeteksi
        previous_point = None

    cv2.imshow("VisionDraw - Coordinate Tracking", frame)

    # Tekan Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
