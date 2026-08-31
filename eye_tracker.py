"""
eye_tracker.py — Feature Extraction + Sliding Window Buffer.

Design decisions (commented for viva / academic review):

WHY EAR (Eye Aspect Ratio)?
  EAR = (|p2-p6| + |p3-p5|) / (2 × |p1-p4|)
  This ratio is dimensionless — it stays consistent across different camera
  distances, face sizes, and subjects.  A fully open eye gives EAR ≈ 0.3;
  a closed eye gives EAR ≈ 0.0.  Raw pixel distances would change with zoom.

WHY normalised gaze (iris x/y)?
  The iris centre pixel varies with face-to-camera distance and head
  position.  Dividing by the eye-corner span maps any subject's gaze range
  to [0, 1], making the feature meaningful across sessions.

WHY a sliding window?
  A single frame cannot distinguish:
    • single blink  (one EAR dip, ~6–8 frames at 30 fps)
    • double blink  (two dips, total ~15 frames)
    • long blink    (dip held for >30 frames)
  The window captures the EAR *time-series* which encodes these dynamics.
  deque(maxlen=N) gives O(1) append and O(1) auto-eviction of the oldest frame.
"""

import collections
import math
import numpy as np
import cv2
import mediapipe as mp
import dlib
from imutils import face_utils
from dataclasses import dataclass, field
from typing import Optional, Tuple

import config


# ─── Calibration parameter container ─────────────────────────────────────────
@dataclass
class CalibrationParams:
    """Holds per-user normalisation ranges produced by calibration.py."""
    ear_baseline: float = 0.30      # Mean EAR when eyes naturally open
    ear_threshold: float = 0.18     # Below this → eye considered closed
    gaze_x_min: float  = 0.0       # Iris x when looking full-left (normalised)
    gaze_x_max: float  = 1.0       # Iris x when looking full-right
    gaze_y_min: float  = 0.0
    gaze_y_max: float  = 1.0
    calibrated: bool   = False      # Flag: False → no normalisation applied


# ─── Utility: EAR calculation ────────────────────────────────────────────────
def _ear(landmarks, indices, img_w: int, img_h: int) -> float:
    """
    Compute Eye Aspect Ratio from 6 landmark indices.
    Formula: (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)
    """
    pts = []
    for idx in indices:
        # Handling the dlib points
        pt = landmarks[idx]
        pts.append((pt[0], pt[1]))

    # Vertical distances
    A = math.dist(pts[1], pts[5])
    B = math.dist(pts[2], pts[4])
    # Horizontal distance (eye width)
    C = math.dist(pts[0], pts[3])
    if C < 1e-6:
        return 0.0
    return (A + B) / (2.0 * C)


# ─── Utility: normalised iris position ───────────────────────────────────────
def _iris_norm_dlib(landmarks, eye_indices) -> Tuple[float, float]:
    """
    Very crude iris approximation using the eye bounding box centre from dlib.
    This is a fallback since we can't run mediapipe easily.
    """
    pts = [landmarks[i] for i in eye_indices]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    
    # Just return 0.5 (center) for now as a crude fallback, to let the pipeline run
    # since dlib doesn't have an iris tracker out of the box like mediapipe
    return 0.5, 0.5


# ─── Main EyeTracker class ────────────────────────────────────────────────────
class EyeTracker:
    """
    Wraps dlib (fallback from MediaPipe), extracts per-frame features, 
    and maintains the sliding-window buffer.
    """

    def __init__(self, calib: Optional[CalibrationParams] = None):
        self.calib = calib or CalibrationParams()

        import urllib.request
        import bz2
        import os
        
        predictor_path = "shape_predictor_68_face_landmarks.dat"
        if not os.path.exists(predictor_path):
            print(f"[EyeTracker] Downloading dlib shape predictor (fallback for mediapipe)...")
            url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
            try:
                urllib.request.urlretrieve(url, predictor_path + ".bz2")
                with bz2.open(predictor_path + ".bz2", "rb") as f_in:
                    with open(predictor_path, "wb") as f_out:
                        f_out.write(f_in.read())
                os.remove(predictor_path + ".bz2")
            except Exception as e:
                print(f"Failed to download dlib predictor: {e}")

        self.detector = dlib.get_frontal_face_detector()
        try:
            self.predictor = dlib.shape_predictor(predictor_path)
        except Exception:
            self.predictor = None

        # dlib eye indices
        self.lStart, self.lEnd = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        self.rStart, self.rEnd = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

        # Sliding window: deque keeps the last N feature vectors in O(1)
        self._window: collections.deque = collections.deque(
            maxlen=config.WINDOW_SIZE
        )

        self.cap: Optional[cv2.VideoCapture] = None

    # ── Camera management ────────────────────────────────────────────────────
    def open_camera(self, index: int = config.CAMERA_INDEX) -> bool:
        """Open the camera.  Returns True on success."""
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        return self.cap.isOpened()

    def release(self):
        """Release camera and resources."""
        if self.cap:
            self.cap.release()

    # ── Core extraction ──────────────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray
                      ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """
        Process one BGR frame.

        Returns
        -------
        feature_vec : np.ndarray of shape (8,) or None if no face detected
        annotated_frame : BGR frame with landmarks drawn (for debug display)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.detector(gray, 0)
        annotated = frame.copy()

        if not rects or self.predictor is None:
            return None, annotated

        rect = rects[0]
        shape = self.predictor(gray, rect)
        face_lm = face_utils.shape_to_np(shape)
        h, w, _ = frame.shape

        # Draw visual feedback (green dots on eyes) so user knows detection is working
        for i in range(self.lStart, self.lEnd):
            cv2.circle(annotated, (int(face_lm[i][0]), int(face_lm[i][1])), 2, (0, 255, 0), -1)
        for i in range(self.rStart, self.rEnd):
            cv2.circle(annotated, (int(face_lm[i][0]), int(face_lm[i][1])), 2, (0, 255, 0), -1)

        # ── EAR ─────────────────────────────────────────────────────────────
        # Note: dlib returns left eye on the right of the screen (mirror)
        # So we swap left/right logically to match what we expect from camera
        ear_r = _ear(face_lm, list(range(self.lStart, self.lEnd)), w, h)
        ear_l = _ear(face_lm, list(range(self.rStart, self.rEnd)), w, h)
        ear_avg = (ear_r + ear_l) / 2.0
        ear_diff = ear_l - ear_r   # Asymmetry catches wink gestures

        # ── Head Pose (Yaw & Roll) to replace Gaze ──────────────────────────────
        # Calculate centroids of both eyes
        pt_l = np.mean([face_lm[i] for i in range(self.lStart, self.lEnd)], axis=0)
        pt_r = np.mean([face_lm[i] for i in range(self.rStart, self.rEnd)], axis=0)
        nose = face_lm[30] # Nose tip

        # 1. Head Roll (Tilt Left/Right)
        dy = pt_r[1] - pt_l[1]
        dx = pt_r[0] - pt_l[0]
        if dx == 0: dx = 1e-6
        head_roll = math.degrees(math.atan2(dy, dx)) # ~0 when straight

        # 2. Head Yaw (Turn Left/Right)
        # Ratio of distance from nose to left eye vs right eye
        dist_l = math.dist((nose[0], nose[1]), (pt_l[0], pt_l[1]))
        dist_r = math.dist((nose[0], nose[1]), (pt_r[0], pt_r[1]))
        head_yaw = dist_l / (dist_l + dist_r + 1e-6) # ~0.5 when straight

        # Draw Head Pose feedback
        cv2.line(annotated, (int(pt_l[0]), int(pt_l[1])), (int(pt_r[0]), int(pt_r[1])), (255, 255, 0), 1)
        cv2.line(annotated, (int(nose[0]), int(nose[1])), (int(pt_l[0]), int(pt_l[1])), (255, 0, 255), 1)
        cv2.line(annotated, (int(nose[0]), int(nose[1])), (int(pt_r[0]), int(pt_r[1])), (255, 0, 255), 1)

        # ── Assemble feature vector ──────────────────────────────────────────
        # feat: [ear_r, ear_l, ear_avg, head_yaw, head_roll, 0.0, 0.0, ear_diff]
        feat = np.array(
            [ear_r, ear_l, ear_avg, head_yaw, head_roll, 0.0, 0.0, ear_diff],
            dtype=np.float32,
        )

        # ── Optional per-user calibration normalisation ──────────────────────
        feat = self._normalise(feat)

        # ── Push to sliding window ───────────────────────────────────────────
        self._window.append(feat)

        return feat, annotated

    # ── Sliding window access ────────────────────────────────────────────────
    def window_ready(self) -> bool:
        """True when the deque has collected at least WINDOW_SIZE frames."""
        return len(self._window) == config.WINDOW_SIZE

    def get_window(self) -> np.ndarray:
        """
        Return the flattened sliding window as shape (FLAT_DIM,) = (120,).
        Call window_ready() before this; raises ValueError if not ready.
        """
        if not self.window_ready():
            raise ValueError(
                f"Window not full yet ({len(self._window)}/{config.WINDOW_SIZE})"
            )
        return np.array(self._window, dtype=np.float32).flatten()

    def reset_window(self):
        """Clear the sliding window buffer (e.g., after a gesture is consumed)."""
        self._window.clear()

    # ── Calibration normalisation ────────────────────────────────────────────
    def _normalise(self, feat: np.ndarray) -> np.ndarray:
        """
        Apply per-user min-max normalisation to the feature vector.
        Indices:
          0: EAR_right   1: EAR_left   2: EAR_avg
          3: iris_rx     4: iris_ry    5: iris_lx    6: iris_ly
          7: EAR_diff
        """
        if not self.calib.calibrated:
            return feat  # No calibration data — return raw features

        f = feat.copy()
        # Normalise EARs against [0, ear_baseline] range
        eb = max(self.calib.ear_baseline, 1e-6)
        f[0] = np.clip(f[0] / eb, 0.0, 2.0)
        f[1] = np.clip(f[1] / eb, 0.0, 2.0)
        f[2] = np.clip(f[2] / eb, 0.0, 2.0)

        # Normalise iris x to user's left-right gaze range
        gx_range = max(self.calib.gaze_x_max - self.calib.gaze_x_min, 1e-6)
        f[3] = np.clip((f[3] - self.calib.gaze_x_min) / gx_range, 0.0, 1.0)
        f[5] = np.clip((f[5] - self.calib.gaze_x_min) / gx_range, 0.0, 1.0)

        # Normalise iris y
        gy_range = max(self.calib.gaze_y_max - self.calib.gaze_y_min, 1e-6)
        f[4] = np.clip((f[4] - self.calib.gaze_y_min) / gy_range, 0.0, 1.0)
        f[6] = np.clip((f[6] - self.calib.gaze_y_min) / gy_range, 0.0, 1.0)

        return f

    def update_calibration(self, calib: CalibrationParams):
        """Hot-swap calibration params without restarting the tracker."""
        self.calib = calib
