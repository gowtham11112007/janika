"""
gesture_classifier.py — SVM inference adapter.

Design decisions:
  • This module is a thin adapter between eye_tracker.py and sklearn.
    eye_tracker.py knows nothing about sklearn, and gesture_classifier.py
    knows nothing about MediaPipe.  Clean separation of concerns.

  • The model file contains a dict: {'scaler': StandardScaler,
    'encoder': LabelEncoder, 'model': SVC}.  Loading it with joblib is safe
    for same-version sklearn pickles.

  • Returns ("uncertain", 0.0) when max probability < CONFIDENCE_THRESHOLD
    to avoid acting on ambiguous classifications.

  • The build_model() factory function acts as a SWAP HOOK: if you later
    switch to a Keras LSTM, replace build_model() and the predict() call —
    everything downstream (gesture_classifier.predict → ui.handle_gesture)
    stays unchanged because the interface is (window: np.ndarray) → (str, float).
"""

from __future__ import annotations

import os
import numpy as np
import joblib

import config


class GestureClassifier:
    """
    Loads the trained SVM pipeline and classifies flattened gesture windows.

    Usage
    -----
    clf = GestureClassifier()
    gesture, confidence = clf.predict(window_array)
    """

    def __init__(self, model_path: str = config.MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"\n[ERROR] Model not found: {model_path}\n"
                "Please run:  python collect_data.py   (collect training samples)\n"
                "Then run:    python train_model.py    (train and save the model)\n"
            )
        bundle = joblib.load(model_path)
        self._scaler  = bundle["scaler"]
        self._encoder = bundle["encoder"]
        self._model   = bundle["model"]
        print(f"[CLF] Loaded model from {model_path}")
        print(f"[CLF] Classes: {list(self._encoder.classes_)}")

    # ── Public interface ──────────────────────────────────────────────────────
    def predict(self, window: np.ndarray) -> tuple[str, float]:
        """
        Classify one flattened feature window.

        Parameters
        ----------
        window : np.ndarray of shape (FLAT_DIM,) = (120,)
            The flattened sliding-window feature array from EyeTracker.get_window().

        Returns
        -------
        gesture    : str   — one of GESTURE_LABELS or "uncertain"
        confidence : float — max class probability in [0, 1]
        """
        if window.ndim == 1:
            X = window.reshape(1, -1)
        else:
            X = window

        # Apply the same StandardScaler used during training
        X_scaled = self._scaler.transform(X)

        # Get class probabilities from SVC (probability=True was set during training)
        proba = self._model.predict_proba(X_scaled)[0]   # shape: (n_classes,)
        max_prob = float(proba.max())
        pred_idx = int(proba.argmax())

        if max_prob < config.CONFIDENCE_THRESHOLD:
            return "uncertain", 0.0

        gesture = self._encoder.inverse_transform([pred_idx])[0]
        return str(gesture), max_prob

    def predict_raw(self, window: np.ndarray) -> dict[str, float]:
        """
        Return the full probability distribution over all gesture classes.
        Useful for the debug overlay in ui.py.
        """
        if window.ndim == 1:
            X = window.reshape(1, -1)
        else:
            X = window

        X_scaled = self._scaler.transform(X)
        proba = self._model.predict_proba(X_scaled)[0]
        return {
            str(self._encoder.classes_[i]): float(proba[i])
            for i in range(len(proba))
        }

    @property
    def classes(self) -> list[str]:
        """List of gesture class labels in encoder order."""
        return list(self._encoder.classes_)


# ─── SWAP HOOK — replace this to switch to Keras / LSTM ──────────────────────
def build_model(model_path: str = config.MODEL_PATH) -> GestureClassifier:
    """
    Factory that returns a GestureClassifier.

    To swap to a different backend (e.g., LSTM), replace this function's
    body.  The returned object must implement:
        .predict(window: np.ndarray) -> (gesture: str, confidence: float)
    """
    return GestureClassifier(model_path)
