"""
GestureVoice v5 — Upgraded ML engine
Changes vs previous:
  - Richer features: per-finger curl angles + wrist velocity added alongside coordinates
  - Sequence length raised to 25 frames for better motion capture
  - Minimum 8 sequences per class before training (was 5)
  - Schema-aware auto-migration
"""

import os
import csv
import math
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError

_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_FILE = os.path.join(_DIR, "dynamic_gestures.csv")

SEQ_LENGTH = 25   # frames per sequence (~0.8s at 30fps)

# Per frame: 34 points × 2 coords = 68  +  5 finger angles + 2 wrist velocity = 75
FEATURES_PER_FRAME = 75
MIN_SEQS_PER_CLASS = 8


# ─── Finger angle helper ─────────────────────────────────────────────────────

# MediaPipe hand landmark indices for 5 fingers:
# Each tuple: (MCP base, PIP knuckle, TIP)
_FINGER_TRIPLETS = [
    (1, 2, 4),    # Thumb
    (5, 6, 8),    # Index
    (9, 10, 12),  # Middle
    (13, 14, 16), # Ring
    (17, 18, 20), # Pinky
]

def _angle(a, b, c) -> float:
    """Cosine angle at point b of triangle a-b-c, normalised 0-1."""
    ax, ay = a.x - b.x, a.y - b.y
    cx, cy = c.x - b.x, c.y - b.y
    dot  = ax * cx + ay * cy
    mag  = (math.hypot(ax, ay) * math.hypot(cx, cy)) + 1e-8
    return max(0.0, min(1.0, (dot / mag + 1.0) / 2.0))   # map [-1,1] → [0,1]


# ─── Feature extraction ──────────────────────────────────────────────────────

def extract_sequence_features(sequence_frames) -> list | None:
    """
    sequence_frames: list of SEQ_LENGTH frames.
    Each frame: list of 34 Point objects (21 hand + 13 face).
    Returns flat float list of length SEQ_LENGTH × FEATURES_PER_FRAME.
    """
    if len(sequence_frames) != SEQ_LENGTH:
        return None

    # Anchor: nose tip (idx 21) if present, else wrist (idx 0)
    first = sequence_frames[0]
    nose  = first[21]
    if nose.x != 0.0 or nose.y != 0.0:
        ax, ay = nose.x, nose.y
    else:
        ax, ay = first[0].x, first[0].y

    prev_wrist_x, prev_wrist_y = first[0].x, first[0].y
    feats: list[float] = []

    for frame in sequence_frames:
        # 1. Normalised XY coords for all 34 points (68 values)
        coords: list[float] = []
        for pt in frame:
            coords.append(pt.x - ax)
            coords.append(pt.y - ay)

        # 2. Finger curl angles (5 values)
        hand = frame[:21]
        angles = [_angle(hand[a], hand[b], hand[c]) for a, b, c in _FINGER_TRIPLETS]

        # 3. Wrist velocity: displacement from previous frame (2 values)
        wx, wy = frame[0].x, frame[0].y
        vel = [wx - prev_wrist_x, wy - prev_wrist_y]
        prev_wrist_x, prev_wrist_y = wx, wy

        feats.extend(coords)    # 68
        feats.extend(angles)    #  5
        feats.extend(vel)       #  2  → total 75 per frame

    arr = np.array(feats, dtype=np.float32)
    mx  = np.max(np.abs(arr))
    if mx > 1e-6:
        arr /= mx
    return arr.tolist()


# ─── Model ───────────────────────────────────────────────────────────────────

class DynamicGestureModel:
    def __init__(self):
        self.model      = RandomForestClassifier(
            n_estimators=200, max_depth=None,
            random_state=42, n_jobs=-1
        )
        self.is_trained = False
        self._check_schema()

    # ── Schema guard ──────────────────────────────────────────────────────

    def _check_schema(self):
        expected = 1 + SEQ_LENGTH * FEATURES_PER_FRAME
        if os.path.exists(DATASET_FILE):
            try:
                df = pd.read_csv(DATASET_FILE, nrows=1)
                if len(df.columns) != expected:
                    print(f"[ML] Schema mismatch ({len(df.columns)} vs {expected}) — wiping DB.")
                    os.remove(DATASET_FILE)
            except Exception:
                if os.path.exists(DATASET_FILE):
                    os.remove(DATASET_FILE)
        if not os.path.exists(DATASET_FILE):
            self._write_header()

    def _write_header(self):
        with open(DATASET_FILE, "w", newline="") as f:
            csv.writer(f).writerow(
                ["label"] + [f"f{i}" for i in range(SEQ_LENGTH * FEATURES_PER_FRAME)]
            )

    # ── Data ──────────────────────────────────────────────────────────────

    def save_sequence(self, frames: list, label: str) -> bool:
        feats = extract_sequence_features(frames)
        if feats is None:
            return False
        with open(DATASET_FILE, "a", newline="") as f:
            csv.writer(f).writerow([label] + feats)
        return True

    def get_dataset_stats(self) -> dict:
        if not os.path.exists(DATASET_FILE):
            return {}
        try:
            df = pd.read_csv(DATASET_FILE)
            return {} if df.empty else df["label"].value_counts().to_dict()
        except Exception:
            return {}

    # ── Training ──────────────────────────────────────────────────────────

    def train(self) -> tuple[bool, str]:
        if not os.path.exists(DATASET_FILE):
            self.is_trained = False
            return False, "No database found."
        try:
            df = pd.read_csv(DATASET_FILE)
            if df.empty:
                self.is_trained = False
                return False, "Database is empty."
            X = df.drop("label", axis=1).values.astype(np.float32)
            y = df["label"].values
            counts = pd.Series(y).value_counts()
            low = counts[counts < MIN_SEQS_PER_CLASS]
            if not low.empty:
                names = ", ".join(low.index[:3])
                self.is_trained = False
                return False, f"Need ≥{MIN_SEQS_PER_CLASS} seqs per action. Low: {names}"
            self.model.fit(X, y)
            self.is_trained = True
            acc = self._train_accuracy(X, y)
            return True, f"Trained — {len(y)} seqs, {len(counts)} actions, {acc:.0%} accuracy"
        except Exception as e:
            self.is_trained = False
            return False, f"Train error: {e}"

    def _train_accuracy(self, X, y) -> float:
        try:
            return float((self.model.predict(X) == y).mean())
        except Exception:
            return 0.0

    def accuracy_report(self) -> str:
        """Quick train-set accuracy report."""
        if not self.is_trained:
            return "Model not trained yet."
        try:
            df = pd.read_csv(DATASET_FILE)
            X = df.drop("label", axis=1).values.astype(np.float32)
            y = df["label"].values
            preds = self.model.predict(X)
            acc   = float((preds == y).mean())
            counts = pd.Series(y).value_counts()
            per_class = []
            for cls in counts.index:
                mask  = y == cls
                cacc  = float((preds[mask] == y[mask]).mean())
                color = "✅" if cacc >= 0.90 else "⚠️" if cacc >= 0.75 else "❌"
                per_class.append(f"  {color} {cls}: {cacc:.0%}")
            return f"Overall: {acc:.0%}\n" + "\n".join(per_class)
        except Exception as e:
            return f"Error: {e}"

    # ── Inference ──────────────────────────────────────────────────────────

    def predict(self, frames: list) -> tuple[str, float]:
        if not self.is_trained:
            return "Unknown", 0.0
        feats = extract_sequence_features(frames)
        if feats is None:
            return "Unknown", 0.0
        try:
            X    = np.array([feats], dtype=np.float32)
            lbl  = self.model.predict(X)[0]
            conf = float(np.max(self.model.predict_proba(X)[0]))
            return lbl, conf
        except (NotFittedError, Exception):
            return "Unknown", 0.0

    # ── Management ────────────────────────────────────────────────────────

    def delete_action(self, name: str):
        if not os.path.exists(DATASET_FILE):
            return
        df = pd.read_csv(DATASET_FILE)
        df[df["label"] != name].to_csv(DATASET_FILE, index=False)
        self.train()

    def clear_all(self):
        if os.path.exists(DATASET_FILE):
            os.remove(DATASET_FILE)
        self.is_trained = False
        self._write_header()
