"""
main.py — Application orchestrator for the Eye Gesture Communication System.

Run order:
    1. python collect_data.py   ← gather training data
    2. python train_model.py    ← train and save the SVM
    3. python main.py           ← start the live system

Controls (keyboard shortcuts for testing):
    Q / Esc   → quit
    D         → toggle debug overlay
    Space     → simulate single-blink (keyboard testing without eye input)
    C         → re-run calibration
"""

import sys
import os
import time
import cv2
import numpy as np

import config
from eye_tracker import EyeTracker, CalibrationParams
from gesture_classifier import build_model
from calibration import run_calibration
from ui import UI
from speech import Speech


# ─── Startup check ────────────────────────────────────────────────────────────
def check_model_exists():
    if not os.path.exists(config.MODEL_PATH):
        print("=" * 60)
        print("[ERROR] Trained model not found!")
        print(f"        Expected: {config.MODEL_PATH}")
        print()
        print("  Step 1:  python collect_data.py   (record 7 gesture classes)")
        print("  Step 2:  python train_model.py    (train SVM — takes ~5s)")
        print("  Step 3:  python main.py            (start live system)")
        print("=" * 60)
        sys.exit(1)


# ─── Main application ─────────────────────────────────────────────────────────
def main():
    check_model_exists()

    # ── Initialise components ─────────────────────────────────────────────────
    print("[MAIN] Initialising TTS …")
    speech = Speech(rate=155)

    print("[MAIN] Loading gesture classifier …")
    classifier = build_model()

    print("[MAIN] Opening camera …")
    tracker = EyeTracker()
    if not tracker.open_camera(config.CAMERA_INDEX):
        print(f"[ERROR] Cannot open camera index {config.CAMERA_INDEX}.")
        sys.exit(1)

    # ── Calibration ───────────────────────────────────────────────────────────
    print("[MAIN] Starting calibration …")
    print("       (Press ESC in the calibration window to skip)")
    try:
        calib = run_calibration(tracker)
        tracker.update_calibration(calib)
    except Exception as exc:
        print(f"[WARN] Calibration failed: {exc}. Proceeding without calibration.")
        tracker.update_calibration(CalibrationParams(calibrated=False))

    # ── Launch UI ─────────────────────────────────────────────────────────────
    print("[MAIN] Launching UI …")
    ui = UI(speech)

    # ── Timing ────────────────────────────────────────────────────────────────
    clock_interval   = 1.0 / config.TARGET_FPS
    last_predict_t   = 0.0
    last_gesture     = "neutral"
    last_confidence  = 0.0

    print("[MAIN] Running.  Press Q or close the window to quit.")
    print("       Press D to toggle debug overlay.")

    # ── Main loop ─────────────────────────────────────────────────────────────
    frame_start = time.time()
    running = True

    while running:
        loop_start = time.time()

        # ── Camera frame ─────────────────────────────────────────────────────
        ret, frame = tracker.cap.read()
        if not ret:
            print("[WARN] Frame grab failed — retrying …")
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)

        # ── Feature extraction ───────────────────────────────────────────────
        try:
            feat, annotated_frame = tracker.process_frame(frame)
        except Exception as exc:
            print(f"[WARN] process_frame error: {exc}")
            feat, annotated_frame = None, frame

        face_detected = feat is not None

        # ── Gesture classification (throttled to PREDICT_INTERVAL_S) ─────────
        now = time.time()
        if face_detected and tracker.window_ready():
            if now - last_predict_t >= config.PREDICT_INTERVAL_S:
                last_predict_t = now
                try:
                    window_flat = tracker.get_window()
                    last_gesture, last_confidence = classifier.predict(window_flat)
                    if last_gesture not in ("neutral", "uncertain"):
                        ui.handle_gesture(last_gesture, last_confidence)
                except Exception as exc:
                    print(f"[WARN] Classification error: {exc}")

        # ── Debug info dict for UI overlay ───────────────────────────────────
        debug_info = {
            "gesture":    last_gesture,
            "confidence": last_confidence,
            "ear_r":      float(feat[0]) if feat is not None else 0.0,
            "ear_l":      float(feat[1]) if feat is not None else 0.0,
            "ear_avg":    float(feat[2]) if feat is not None else 0.0,
            "iris_rx":    float(feat[3]) if feat is not None else 0.0,
            "iris_lx":    float(feat[5]) if feat is not None else 0.0,
        }

        # ── UI update & draw ─────────────────────────────────────────────────
        ui.update(debug_info=debug_info)

        # ── No-face overlay on the webcam preview (optional secondary window) ─
        if not face_detected:
            cv2.putText(
                annotated_frame,
                "No face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
            )

        # Show small webcam preview (optional — comment out to hide)
        cv2.imshow("Webcam (Eye Tracker)", annotated_frame)

        # ── Event handling ───────────────────────────────────────────────────
        running = ui.process_events()

        # Also check OpenCV window key (for webcam preview window)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            running = False
        elif key in (ord("c"), ord("C")):
            # Re-calibrate on demand
            print("[MAIN] Re-calibrating …")
            try:
                calib = run_calibration(tracker)
                tracker.update_calibration(calib)
                print("[MAIN] Calibration updated.")
            except Exception as exc:
                print(f"[WARN] Recalibration failed: {exc}")

        # ── Frame-rate limiter ───────────────────────────────────────────────
        elapsed = time.time() - loop_start
        sleep_t = clock_interval - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)

    # ── Shutdown ──────────────────────────────────────────────────────────────
    print("[MAIN] Shutting down …")
    tracker.release()
    cv2.destroyAllWindows()
    speech.shutdown()
    ui.quit()
    print("[MAIN] Goodbye.")


if __name__ == "__main__":
    main()
