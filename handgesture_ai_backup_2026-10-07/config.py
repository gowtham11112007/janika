"""
GestureVoice — Configuration
Central configuration for all tunable parameters.
"""

# ─── Camera Settings ───────────────────────────────────────────────
CAMERA_INDEX = 0               # Default webcam
FRAME_WIDTH = 1280             # Display window width
FRAME_HEIGHT = 720             # Display window height

# ─── MediaPipe Settings ───────────────────────────────────────────
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5
MAX_NUM_HANDS = 2              # Track up to two hands


# ─── Gesture Recognition ──────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.75    # Minimum confidence to accept a gesture
COOLDOWN_SECONDS = 2.0         # Seconds before re-speaking the same gesture
STABILITY_FRAMES = 5           # Consecutive frames a gesture must be held

# ─── Gesture-to-Speech Mapping ─────────────────────────────────────
GESTURE_MAP = {
    "Hello":      "Hello",
    "Yes":        "Yes",
    "No":         "No",
    "Thank You":  "Thank You",
    "Help":       "Help",
    "Stop":       "Stop",
    "Peace":      "Peace",
    "OK":         "OK",
    "Call Me":    "Call Me",
    "Pointing":   "Pointing",
}

# ─── UI Colors (BGR format for OpenCV) ─────────────────────────────
COLOR_BACKGROUND = (40, 40, 40)         # Dark banner background
COLOR_TEXT_PRIMARY = (255, 255, 255)     # White text
COLOR_TEXT_SECONDARY = (180, 180, 180)   # Gray text
COLOR_ACCENT_GREEN = (0, 220, 100)      # Status: Listening
COLOR_ACCENT_BLUE = (255, 180, 0)       # Status: Gesture Detected
COLOR_ACCENT_RED = (0, 0, 255)          # Error / Stop
COLOR_LANDMARK_DOT = (255, 255, 0)      # Cyan dots on hand (BGR)
COLOR_LANDMARK_LINE = (255, 255, 255)   # White skeleton lines
COLOR_CONFIDENCE_BAR = (0, 220, 100)    # Green confidence bar
COLOR_CONFIDENCE_BG = (80, 80, 80)      # Gray confidence bar background

# ─── UI Layout ─────────────────────────────────────────────────────
BANNER_HEIGHT = 120             # Top banner height in pixels
FONT_SCALE_GESTURE = 1.8       # Font scale for gesture label
FONT_SCALE_STATUS = 0.7        # Font scale for status text
FONT_SCALE_FPS = 0.6           # Font scale for FPS counter
CONFIDENCE_BAR_WIDTH = 300     # Width of confidence bar
CONFIDENCE_BAR_HEIGHT = 16     # Height of confidence bar

# ─── TTS Settings ──────────────────────────────────────────────────
TTS_RATE = 160                 # Speech rate (words per minute)
TTS_VOLUME = 1.0               # Volume (0.0 to 1.0)
