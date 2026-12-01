
import cv2
import mediapipe as mp

# Setup MediaPipe Hands
mp_hands = mp.solutions.hands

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

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca frame kamera")
        break

    # Mirror agar gerakan terasa natural
    frame = cv2.flip(frame, 1)

    # OpenCV BGR -> RGB untuk MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Deteksi landmark tangan
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Landmark 8 = ujung jari telunjuk
            fingertip = hand_landmarks.landmark[8]

            height, width, _ = frame.shape
            x = int(fingertip.x * width)
            y = int(fingertip.y * height)

            # Tandai ujung telunjuk dengan lingkaran merah
            cv2.circle(frame, (x, y), 12, (0, 0, 255), -1)

            # Tampilkan koordinat
            cv2.putText(
                frame,
                f"Index Tip: ({x}, {y})",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    cv2.imshow("VisionDraw - Fingertip Detection", frame)

    # Tekan Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
