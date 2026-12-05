"""
train_model.py — Train SVM gesture classifier and save the pipeline.

WHY SVM for this prototype?
  1. Trains in seconds on ~210 samples (7 classes × 30 samples) — no GPU needed.
  2. RBF kernel naturally handles non-linear decision boundaries in the
     120-dimensional feature space (EAR + gaze time-series).
  3. Works well in high-dimensional spaces where n_samples << n_features
     is not severe.
  4. SVC(probability=True) gives calibrated class probabilities for the
     confidence threshold used in gesture_classifier.py.

SWAP HOOK (for Keras / LSTM):
  Replace build_model() to return a different estimator.  The rest of the
  script (scaling, encoding, evaluation) stays unchanged.

Run this script after collecting training data:
    python train_model.py

Expected output:
    Accuracy: ≥ 0.80 on the held-out 20 % split (30 samples/class).
    Saved to: gesture_model.pkl
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import config


# ─── SWAP HOOK — replace this function to switch to a different backend ────────
def build_model() -> SVC:
    """
    Factory that creates the sklearn estimator.

    Current: SVC(kernel='rbf', C=10, gamma='scale', probability=True)

    To swap to LSTM:
      Return a sklearn-compatible wrapper (e.g., KerasClassifier) here and
      update the predict_proba() call in gesture_classifier.py accordingly.
    """
    return SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,   # Required for predict_proba in GestureClassifier
        random_state=42,
    )


# ─── Main training routine ────────────────────────────────────────────────────
def main():
    # ── Load dataset ─────────────────────────────────────────────────────────
    if not os.path.exists(config.DATASET_PATH):
        print(f"[ERROR] Dataset not found: {config.DATASET_PATH}")
        print("Run python collect_data.py first.")
        sys.exit(1)

    df = pd.read_csv(config.DATASET_PATH)
    print(f"\n[TRAIN] Loaded {len(df)} samples from {config.DATASET_PATH}")

    feature_cols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
    if len(feature_cols) != config.FLAT_DIM:
        print(f"[ERROR] Expected {config.FLAT_DIM} feature columns, got {len(feature_cols)}.")
        sys.exit(1)

    X = df[feature_cols].values.astype(np.float32)
    y_raw = df["label"].values

    # ── Class distribution ────────────────────────────────────────────────────
    print("\n[TRAIN] Class distribution:")
    unique, counts = np.unique(y_raw, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"         {cls:15s}  {cnt:4d} samples")

    min_count = counts.min()
    if min_count < 5:
        print(f"\n[WARN] Minimum class count is {min_count}. "
              "Consider collecting more data before training.")

    # ── Encode labels ─────────────────────────────────────────────────────────
    le = LabelEncoder()
    y  = le.fit_transform(y_raw)
    print(f"\n[TRAIN] Classes: {list(le.classes_)}")

    # ── Train / test split ────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    print(f"[TRAIN] Train: {len(X_train)}  Test: {len(X_test)}")

    # ── Scaling (fit on train only — critical to avoid data leakage) ──────────
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)   # Use train statistics

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\n[TRAIN] Training SVM (RBF kernel) …")
    clf = build_model()
    clf.fit(X_train_s, y_train)
    print("[TRAIN] Done.")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred = clf.predict(X_test_s)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n[EVAL] Accuracy: {acc:.4f}  ({acc:.1%})")

    if acc < 0.80:
        print("[WARN] Accuracy below 80 %. Consider collecting more samples.")
    else:
        print("[EVAL] ✓ Accuracy target met (≥ 80 %).")

    print("\n[EVAL] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("[EVAL] Confusion Matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y_test, y_pred)
    # Pretty-print with class labels
    header = "         " + "  ".join(f"{c[:6]:6s}" for c in le.classes_)
    print(header)
    for i, row in enumerate(cm):
        print(f"  {le.classes_[i][:8]:8s}  " + "  ".join(f"{v:6d}" for v in row))

    # ── Save pipeline ─────────────────────────────────────────────────────────
    bundle = {
        "scaler":  scaler,
        "encoder": le,
        "model":   clf,
    }
    joblib.dump(bundle, config.MODEL_PATH)
    print(f"\n[SAVE] Model pipeline saved to {config.MODEL_PATH}")
    print("\n→ Next step: python main.py")


if __name__ == "__main__":
    main()
