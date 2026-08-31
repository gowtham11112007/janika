"""
calibration.py — Per-user EAR baseline and gaze range calibration.

WHY calibrate if we already have a trained model?
  Different users have naturally different EAR values (thick eyelids → lower
  baseline; thin eyelids → higher baseline).  Their gaze range also varies
  with face-to-camera distance.  Calibration maps each user's personal range
  to [0, 1] so the pre-trained SVM generalises without retraining.

The calibration runs as a guided OpenCV window before the main UI starts.
No pygame dependency here — keeps the module lightweight and testable.
"""

import time
import numpy as np
import cv2

import config
from eye_tracker import EyeTracker, CalibrationParams


# ─── Overlay helper ───────────────────────────────────────────────────────────
def _overlay_text(frame: np.ndarray, lines: list[str], y_start: int = 50,
                  color=(0, 255, 255)) -> np.ndarray:
    """Draw multi-line text centred horizontally on the frame."""
    img = frame.copy()
    font  = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.75
    thickness = 2
    h, w = img.shape[:2]
    for i, line in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(line, font, scale, thickness)
        x = max(0, (w - tw) // 2)
        y = y_start + i * (th + 12)
        # Shadow for readability
        cv2.putText(img, line, (x + 2, y + 2), font, scale, (0, 0, 0), thickness + 1)
        cv2.putText(img, line, (x, y), font, scale, color, thickness)
    return img


def _collect_stats(tracker: EyeTracker, cap: cv2.VideoCapture,
                   n_frames: int, prompt_lines: list[str]) -> list[np.ndarray]:
    """
    Show a live webcam window with prompt text and collect `n_frames` feature
    vectors. Returns list of feature arrays (each shape (8,)).
    """
    features = []
    countdown_done = False
    start_t = None

    while len(features) < n_frames:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)   # Mirror so it feels like a mirror
        feat, annotated = tracker.process_frame(frame)

        progress_line = f"Collecting: {len(features)}/{n_frames} frames"

        if feat is not None:
            if start_t is None:
                start_t = time.time()
            features.append(feat.copy())
        else:
            progress_line = "No face detected — please move closer"

        display = _overlay_text(
            annotated,
            prompt_lines + ["", progress_line],
            y_start=40,
        )
        cv2.imshow("Calibration", display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC → abort calibration
            break

    return features


# ─── Public calibration entry-point ──────────────────────────────────────────
def run_calibration(tracker: EyeTracker) -> CalibrationParams:
    """
    Interactive calibration wizard.

    Steps
    -----
    1. Blink naturally 5 times  → establish EAR baseline
    2. Look left                → iris x minimum
    3. Look right               → iris x maximum
    4. Look up                  → iris y minimum
    5. Look down                → iris y maximum

    Returns a CalibrationParams with calibrated=True.
    """
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    params = CalibrationParams()

    # ── Step 1: EAR baseline ─────────────────────────────────────────────────
    print("[CAL] Step 1/5: Blink normally 5 times when ready.  Press SPACE to start.")
    _wait_for_space(cap)
    feats = _collect_stats(
        tracker, cap, config.CALIB_COLLECT_FRAMES,
        ["Step 1/5: Blink naturally 5 times", "Keep your head still"],
    )
    if feats:
        ears = [f[2] for f in feats]   # index 2 = EAR_avg
        mean_ear = float(np.mean(ears))
        std_ear  = float(np.std(ears))
        params.ear_baseline  = mean_ear
        params.ear_threshold = mean_ear - config.CALIB_EAR_STD_FACTOR * std_ear
        print(f"[CAL] EAR baseline={mean_ear:.3f}  threshold={params.ear_threshold:.3f}")

    # ── Step 2: Look left ────────────────────────────────────────────────────
    print("[CAL] Step 2/5: Look LEFT.  Press SPACE when ready.")
    _wait_for_space(cap)
    feats = _collect_stats(
        tracker, cap, config.CALIB_COLLECT_FRAMES,
        ["Step 2/5: Look LEFT as far as comfortable"],
    )
    if feats:
        # index 3 = iris_rx  (right eye iris x), index 5 = iris_lx
        params.gaze_x_min = float(np.median([f[3] for f in feats]))
        print(f"[CAL] gaze_x_min={params.gaze_x_min:.3f}")

    # ── Step 3: Look right ───────────────────────────────────────────────────
    print("[CAL] Step 3/5: Look RIGHT.  Press SPACE when ready.")
    _wait_for_space(cap)
    feats = _collect_stats(
        tracker, cap, config.CALIB_COLLECT_FRAMES,
        ["Step 3/5: Look RIGHT as far as comfortable"],
    )
    if feats:
        params.gaze_x_max = float(np.median([f[3] for f in feats]))
        print(f"[CAL] gaze_x_max={params.gaze_x_max:.3f}")

    # ── Step 4: Look up ──────────────────────────────────────────────────────
    print("[CAL] Step 4/5: Look UP.  Press SPACE when ready.")
    _wait_for_space(cap)
    feats = _collect_stats(
        tracker, cap, config.CALIB_COLLECT_FRAMES,
        ["Step 4/5: Look UP"],
    )
    if feats:
        params.gaze_y_min = float(np.median([f[4] for f in feats]))

    # ── Step 5: Look down ────────────────────────────────────────────────────
    print("[CAL] Step 5/5: Look DOWN.  Press SPACE when ready.")
    _wait_for_space(cap)
    feats = _collect_stats(
        tracker, cap, config.CALIB_COLLECT_FRAMES,
        ["Step 5/5: Look DOWN"],
    )
    if feats:
        params.gaze_y_max = float(np.median([f[4] for f in feats]))

    cap.release()
    cv2.destroyAllWindows()

    # Guard against inverted or identical ranges
    if params.gaze_x_min >= params.gaze_x_max:
        params.gaze_x_min, params.gaze_x_max = 0.0, 1.0
    if params.gaze_y_min >= params.gaze_y_max:
        params.gaze_y_min, params.gaze_y_max = 0.0, 1.0

    params.calibrated = True
    print("[CAL] Calibration complete.")
    return params


# ─── Helper: wait for SPACE key ──────────────────────────────────────────────
def _wait_for_space(cap: cv2.VideoCapture):
    """Show live feed until SPACE is pressed."""
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, "Press SPACE to start", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Calibration", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            break
        if key == 27:
            break
