"""
config.py — Central configuration for AI Eye Gesture Communication System.

All magic numbers, paths, colors, and tunables live here.
Changing a value here propagates to every module automatically.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "gesture_dataset.csv")
MODEL_PATH   = os.path.join(BASE_DIR, "gesture_model.pkl")

# ─── Camera / Frame ───────────────────────────────────────────────────────────
CAMERA_INDEX   = 0       # Default webcam
FRAME_WIDTH    = 640
FRAME_HEIGHT   = 480
TARGET_FPS     = 30      # Approximate capture rate

# ─── Sliding Window ───────────────────────────────────────────────────────────
# WHY 15 frames? At ~30 fps, 15 frames ≈ 0.5 s — enough to capture a double-blink
# time-series pattern (two EAR dips ~150 ms apart) vs a single blink (~200 ms).
WINDOW_SIZE   = 15       # Number of frames in one feature window
NUM_FEATURES  = 8        # Feature vector length per frame
FLAT_DIM      = WINDOW_SIZE * NUM_FEATURES  # 120 — input size for the SVM

# ─── Gesture Labels ───────────────────────────────────────────────────────────
GESTURE_LABELS = [
    "neutral",       # Eyes open, looking centre
    "single_blink",  # One normal blink (~200 ms EAR dip)
    "double_blink",  # Two quick blinks in the window (~0.5 s)
    "long_blink",    # Eyes closed > 1 s
    "gaze_left",     # Iris shifted left
    "gaze_right",    # Iris shifted right
    "gaze_center",   # Iris centred (after directional gaze gesture)
]

# ─── Inference ────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.70   # Below this → return ("uncertain", 0.0)
PREDICT_INTERVAL_S   = 0.20   # Run classifier every N seconds (reduces CPU load)

# ─── Data Collection ──────────────────────────────────────────────────────────
SAMPLES_PER_CLASS    = 30     # Target number of windows per gesture class
RECORD_DURATION_S    = 2.0    # Recording window per sample press (seconds)

# ─── UI — Window ──────────────────────────────────────────────────────────────
UI_WIDTH   = 1280
UI_HEIGHT  = 720
PANEL_LEFT_W  = 800   # Scanning keyboard panel
PANEL_RIGHT_W = 480   # Text box + history panel

# ─── UI — Timing ──────────────────────────────────────────────────────────────
SCAN_INTERVAL_S = 1.5   # Auto-advance row highlight every N seconds

# ─── UI — Colors (high-contrast for accessibility) ────────────────────────────
COLOR_BG           = (10,  10,  30)    # Dark navy background
COLOR_KEY_DEFAULT  = (30,  30,  70)    # Inactive key background
COLOR_KEY_ROW_HL   = (0,   100, 200)   # Active row highlight (blue)
COLOR_KEY_COL_HL   = (0,   200, 100)   # Active column highlight (green)
COLOR_KEY_TEXT     = (255, 255, 255)   # Key label text (white)
COLOR_SELECTED     = (255, 200,  0)    # Selected key flash (yellow)
COLOR_TEXT_BOX_BG  = (20,  20,  50)   # Right-panel text area background
COLOR_TEXT_BOX_FG  = (255, 255, 180)  # Composed text colour (cream)
COLOR_HISTORY_BG   = (15,  15,  40)
COLOR_HISTORY_FG   = (180, 180, 255)
COLOR_ALERT_BG     = (200,  0,   0)   # Emergency alert overlay (red)
COLOR_ALERT_TEXT   = (255, 255,  0)   # Alert text (yellow on red)
COLOR_DEBUG_FG     = (100, 255, 100)  # Debug overlay text (green)

# ─── UI — Fonts ───────────────────────────────────────────────────────────────
FONT_SIZE_KEY     = 32
FONT_SIZE_TEXT    = 36
FONT_SIZE_HISTORY = 22
FONT_SIZE_DEBUG   = 18
FONT_SIZE_ALERT   = 64

# ─── Keyboard Layout ──────────────────────────────────────────────────────────
KEYBOARD_ROWS = [
    ["A", "B", "C", "D", "E", "F", "G"],
    ["H", "I", "J", "K", "L", "M", "N"],
    ["O", "P", "Q", "R", "S", "T", "U"],
    ["V", "W", "X", "Y", "Z", "SPC", "DEL"],
    ["1", "2", "3", "4", "5", "6", "7"],
    ["SPEAK", "CLEAR", ".", ",", "?", "!", "YES"],
]

# ─── MediaPipe Landmark Indices ───────────────────────────────────────────────
# Standard EAR (Eye Aspect Ratio) 6-point subset per eye
# Right eye
R_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]
# Left eye
L_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]
# Iris centres (only available with refine_landmarks=True)
R_IRIS_CENTER = 468
L_IRIS_CENTER = 473
# Eye corners for gaze normalization
R_EYE_CORNERS = (33, 133)   # (inner, outer) right eye
L_EYE_CORNERS = (362, 263)  # (inner, outer) left eye

# ─── Calibration ──────────────────────────────────────────────────────────────
CALIB_COLLECT_FRAMES = 60    # Frames to sample per calibration step
CALIB_EAR_STD_FACTOR = 1.5  # EAR_threshold = mean − factor × std
