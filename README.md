# VisionDraw 

**Hand Gesture-Based Virtual Drawing System using Computer Vision**

VisionDraw is a virtual drawing application that allows users to draw on a digital canvas using hand gestures detected through a webcam. The system uses hand tracking to recognize finger movements and translate them into drawing interactions without requiring a mouse or touchscreen.

## Features

- **Gesture-Based Drawing** — Draw on the canvas using your index finger.
- **Pause Drawing** — Use the index and middle fingers to pause drawing.
- **Color Selection** — Choose between red, green, blue, yellow, and white.
- **Eraser** — Erase existing strokes.
- **Clear Canvas** — Clear the entire drawing canvas.
- **Brush Size Adjustment** — Increase or decrease brush thickness.
- **Save Drawing** — Export your canvas as a PNG image.
- **Movement Smoothing** — Uses exponential averaging to reduce jitter in drawing movements.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.9.6 | Main programming language |
| OpenCV | Webcam access and image processing |
| MediaPipe | Hand detection and hand landmark tracking |
| NumPy | Numerical operations and coordinate processing |

## How It Works

1. The webcam captures the user's hand movements.
2. MediaPipe detects the hand and identifies its landmarks.
3. The system tracks finger positions and recognizes gestures.
4. Python processes the coordinates and gesture input.
5. The detected movements are translated into drawing actions on the virtual canvas.

## Controls

| Action | Control |
|---|---|
| Draw | Index finger gesture |
| Pause | Index + middle finger gesture |
| Select color | Color toolbar |
| Toggle eraser | `E` |
| Clear canvas | `C` |
| Increase brush thickness | `+` |
| Decrease brush thickness | `-` |
| Save canvas | `S` |
| Exit application | `Q` |

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/deasptrmdn/VisionDraw.git
cd VisionDraw
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the virtual environment

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install opencv-contrib-python==4.11.0.86 mediapipe==0.10.21 numpy==1.26.4
```

### 5. Run the application

```bash
python visiondraw_v2.py
```

## Project Structure

```text
VisionDraw/
├── coordinate_tracking.py
├── fingertip_detection.py
├── hand_detection.py
├── hand_landmarker.task
├── virtual_drawing.py
├── visiondraw_v2.py
├── webcam_test.py
├── .gitignore
└── README.md
```

## Testing

The current implementation has undergone initial testing:

- Feature tests: 7/7 passed
- Edge-case tests: 5/5 passed
- Total: 12/12 test cases passed

## Project Status

<text>This project is currently in its core implementation stage. The main drawing functionalities have been implemented and initial testing has been completed successfully.</text>

## Author

Computer Science Student — BINUS University

---

*VisionDraw explores a hands-free digital drawing interaction using computer vision and hand gesture recognition.*
