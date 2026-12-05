import cv2
import os
import sys

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
from mediapipe import Image, ImageFormat

import config

# ═══════════════════════════════════════════════════════════════════
# Hand connection pairs for drawing the skeleton
# ═══════════════════════════════════════════════════════════════════
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),# Ring
    (0, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (5, 9), (9, 13), (13, 17),            # Palm connections
]

class HandTracker:
    """Detects and tracks hand landmarks using MediaPipe Tasks API."""

    def __init__(self):
        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "hand_landmarker.task"
        )

        if not os.path.exists(model_path):
            print(f"[ERROR] Model file not found: {model_path}")
            sys.exit(1)

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=model_path,
                delegate=BaseOptions.Delegate.CPU
            ),
            running_mode=RunningMode.VIDEO,
            num_hands=config.MAX_NUM_HANDS,
            min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )

        self.landmarker = HandLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0

    def process(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.process_rgb(rgb_frame, self._frame_timestamp_ms + 33)

    def process_rgb(self, rgb_frame, timestamp_ms: int):
        """Process a pre-converted RGB frame. Avoids double conversion when shared."""
        from mediapipe import Image, ImageFormat
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
        self._frame_timestamp_ms = timestamp_ms
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def draw_landmarks(self, frame, hand_landmarks):
        h, w, _ = frame.shape

        points = []
        for lm in hand_landmarks:
            px = int(lm.x * w)
            py = int(lm.y * h)
            points.append((px, py))

        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(points) and end_idx < len(points):
                cv2.line(frame, points[start_idx], points[end_idx],
                         config.COLOR_LANDMARK_LINE, 2, cv2.LINE_AA)

        for px, py in points:
            cv2.circle(frame, (px, py), 4,
                       config.COLOR_LANDMARK_DOT, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 4,
                       (0, 0, 0), 1, cv2.LINE_AA)

    def release(self):
        self.landmarker.close()

# ═══════════════════════════════════════════════════════════════════
# Face Tracker — Uses MediaPipe Tasks API
# ═══════════════════════════════════════════════════════════════════

FACE_KEY_LANDMARKS = [
    1,       # Nose tip (index 0 in our reduced list)
    0, 17,   # Upper lip, Lower lip
    61, 291, # Left mouth corner, Right mouth corner
    33, 133, 159, 145, # Left eye (outer, inner, top, bottom)
    362, 263, 386, 374 # Right eye (inner, outer, top, bottom)
]

class FaceTracker:
    """Detects face landmarks using MediaPipe Tasks API."""

    def __init__(self):
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import RunningMode
        
        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "face_landmarker.task"
        )
        
        if not os.path.exists(model_path):
            print(f"[ERROR] Face model not found: {model_path}")
            sys.exit(1)

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=model_path,
                delegate=BaseOptions.Delegate.CPU
            ),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.landmarker = FaceLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0

    def process(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.process_rgb(rgb_frame, self._frame_timestamp_ms + 33)

    def process_rgb(self, rgb_frame, timestamp_ms: int):
        """Process a pre-converted RGB frame. Avoids double conversion when shared."""
        from mediapipe import Image, ImageFormat
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
        self._frame_timestamp_ms = timestamp_ms
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def release(self):
        self.landmarker.close()

