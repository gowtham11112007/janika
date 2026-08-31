"""
collect_data.py — Interactive gesture data collection tool.

Run this script FIRST before training.

Usage:
    python collect_data.py

Workflow:
  1. The script cycles through all 7 gesture classes.
  2. For each class, press SPACE to start a 2-second recording.
  3. The recorded feature windows are appended to gesture_dataset.csv.
  4. Target: SAMPLES_PER_CLASS (default 30) windows per class.
  5. Press 'Q' to quit at any time (partial data is saved).
  6. Press 'R' to re-record the current class from scratch.
  7. Press 'N' to skip to the next class.

CSV format:
    feat_0, feat_1, ..., feat_119, label
    (120 features = 8 features × 15 frames, then the gesture label string)
"""

import time
import os
import csv
import cv2
import numpy as np
from collections import Counter

import config
from eye_tracker import EyeTracker, CalibrationParams


# ─── Helpers ──────────────────────────────────────────────────────────────────
def _overlay(frame: np.ndarray, lines: list[str], y0: int = 30,
             color=(0, 255, 255)) -> np.ndarray:
    """Draw multi-line centred text onto frame copy."""
    img = frame.copy()
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    h, w = img.shape[:2]
    for i, line in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(line, font, scale, thick)
        x = max(0, (w - tw) // 2)
        y = y0 + i * (th + 14)
        cv2.putText(img, line, (x + 2, y + 2), font, scale, (0, 0, 0), thick + 1)
        cv2.putText(img, line, (x, y),          font, scale, color,     thick)
    return img


def _load_existing_counts() -> Counter:
    """Count how many samples per class already exist in the CSV."""
    counts: Counter = Counter()
    if not os.path.exists(config.DATASET_PATH):
        return counts
    with open(config.DATASET_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            counts[row.get("label", "")] += 1
    return counts


def _append_rows(rows: list[list]):
    """Append rows to the dataset CSV, creating headers if needed."""
    file_exists = os.path.exists(config.DATASET_PATH)
    with open(config.DATASET_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            headers = [f"feat_{i}" for i in range(config.FLAT_DIM)] + ["label"]
            writer.writerow(headers)
        writer.writerows(rows)


# ─── Main collection loop ─────────────────────────────────────────────────────
def main():
    tracker = EyeTracker(calib=CalibrationParams())   # No calibration for collection
    if not tracker.open_camera():
        print("[ERROR] Cannot open camera.  Check CAMERA_INDEX in config.py.")
        return

    counts = _load_existing_counts()
    print(f"\n[DATA] Existing samples: {dict(counts)}")
    print(f"[DATA] Target: {config.SAMPLES_PER_CLASS} per class")
    print(f"[DATA] Dataset: {config.DATASET_PATH}\n")

    for gesture_label in config.GESTURE_LABELS:
        existing = counts.get(gesture_label, 0)
        needed   = config.SAMPLES_PER_CLASS - existing
        if needed <= 0:
            print(f"[SKIP] '{gesture_label}' already has {existing} samples.")
            continue

        print(f"\n>>> Next gesture: [{gesture_label.upper()}]  "
              f"Have {existing}, need {needed} more.")
        print("    Press SPACE to record  |  N = skip class  |  R = re-record class  |  Q = quit")

        class_rows: list[list] = []
        recorded_this_class = 0

        while recorded_this_class < needed:
            # ── Wait for user command ─────────────────────────────────────────
            command = _wait_command(tracker)
            if command == "quit":
                print("\n[DATA] Quitting.  Saving partial data...")
                if class_rows:
                    _append_rows(class_rows)
                tracker.release()
                cv2.destroyAllWindows()
                return
            if command == "next":
                break
            if command == "re-record":
                class_rows.clear()
                recorded_this_class = 0
                print(f"[RE-RECORD] Starting {gesture_label} from 0.")
                continue

            # ── Record one sample ─────────────────────────────────────────────
            print(f"[REC] Recording '{gesture_label}'  "
                  f"({recorded_this_class + 1}/{needed})  — perform gesture now!")
            window_rows = _record_one_sample(tracker, gesture_label)
            if window_rows:
                class_rows.extend(window_rows)
                recorded_this_class += len(window_rows)
                print(f"      Captured {len(window_rows)} window(s).  "
                      f"Total this class: {recorded_this_class}/{needed}")

        if class_rows:
            _append_rows(class_rows)
            counts[gesture_label] = counts.get(gesture_label, 0) + recorded_this_class
            print(f"[SAVED] {recorded_this_class} samples for '{gesture_label}'.")

    tracker.release()
    cv2.destroyAllWindows()
    print("\n[DATA] Collection complete!")
    print(f"[DATA] Final counts: {dict(_load_existing_counts())}")
    print(f"[DATA] Saved to {config.DATASET_PATH}")
    print("\n→ Next step: python train_model.py")


# ─── Wait for key command ─────────────────────────────────────────────────────
def _wait_command(tracker: EyeTracker) -> str:
    """Show live feed and wait for SPACE / N / R / Q."""
    cap = tracker.cap
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        tracker.process_frame(frame)   # Keep window warm

        status = _overlay(
            frame,
            [
                "SPACE = record sample",
                "N = next class   R = re-record   Q = quit",
            ],
            y0=20, color=(0, 200, 255),
        )
        cv2.imshow("Data Collection", status)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            return "record"
        if key in (ord("n"), ord("N")):
            return "next"
        if key in (ord("r"), ord("R")):
            return "re-record"
        if key in (ord("q"), ord("Q"), 27):
            return "quit"


# ─── Record one sample ────────────────────────────────────────────────────────
def _record_one_sample(tracker: EyeTracker, label: str) -> list[list]:
    """
    Record for RECORD_DURATION_S seconds, collect complete windows,
    return list of CSV rows (each row = flattened window + label).
    """
    cap = tracker.cap
    tracker.reset_window()

    start  = time.time()
    rows: list[list] = []
    last_window_t = 0.0

    while time.time() - start < config.RECORD_DURATION_S:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        feat, annotated = tracker.process_frame(frame)

        elapsed   = time.time() - start
        remaining = config.RECORD_DURATION_S - elapsed

        display = _overlay(
            annotated,
            [
                f"RECORDING: [{label.upper()}]",
                f"Remaining: {remaining:.1f}s",
                f"Windows:   {len(rows)} captured",
            ],
            y0=20, color=(0, 255, 100),
        )
        cv2.imshow("Data Collection", display)
        cv2.waitKey(1)

        if tracker.window_ready():
            now = time.time()
            # Sample every 0.1s to avoid highly redundant consecutive windows
            if now - last_window_t >= 0.1:
                window_flat = tracker.get_window().tolist()
                rows.append(window_flat + [label])
                last_window_t = now

    return rows


if __name__ == "__main__":
    main()
