"""
app.py — Enhanced Flask Web Application for AI Eye Gesture Communication System.

Architecture:
  • Flask serves the HTML/CSS/JS frontend.
  • MJPEG stream at /video_feed for the live camera feed.
  • Flask-SocketIO for real-time bidirectional events (gesture → UI updates).
  • Background thread runs the EyeTracker + GestureClassifier pipeline.
  • Browser's Web Speech API handles TTS (no pyttsx3 needed).
"""

import os
import sys
import time
import threading
import base64
import pickle
import csv

import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
from flask_socketio import SocketIO, emit

import config

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = "eyegesture-secret-2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading",
                    logger=False, engineio_logger=False)

# ── Global shared state ────────────────────────────────────────────────────────
state = {
    "composed_text": "",
    "current_row": 0,
    "current_col": -1,   # -1 = row scanning mode
    "last_gesture": "neutral",
    "confidence": 0.0,
    "scanning": True,
    "model_loaded": False,
    "camera_ok": False,
    "collecting": False,
    "collect_label": "",
    "collect_count": 0,
    "collect_target": config.SAMPLES_PER_CLASS,
    "frame_count": 0,
}

# Shared frame for MJPEG streaming
latest_frame = None
frame_lock = threading.Lock()

# Eye Tracker + Classifier (lazy-init in background thread)
tracker = None
classifier = None
model_loaded = False

# ── Load model if exists ───────────────────────────────────────────────────────
def _try_load_model():
    global classifier, model_loaded
    if os.path.exists(config.MODEL_PATH):
        try:
            from gesture_classifier import GestureClassifier
            classifier = GestureClassifier(config.MODEL_PATH)
            model_loaded = True
            state["model_loaded"] = True
            print("[OK] Model loaded:", config.MODEL_PATH)
        except Exception as e:
            print(f"[WARN] Model load failed: {e}")
    else:
        print("[INFO] No trained model yet — run collect + train first.")

_try_load_model()

# ── Scanning keyboard logic ────────────────────────────────────────────────────
KEYBOARD = config.KEYBOARD_ROWS

def _apply_gesture(gesture: str):
    """
    Translate a gesture into a keyboard scanning action.

      neutral       → do nothing
      single_blink  → confirm selection (row → col → key)
      double_blink  → go back / cancel column scan
      long_blink    → speak composed text
      gaze_left     → previous row/col
      gaze_right    → next row/col (also auto-scan does this)
    """
    row = state["current_row"]
    col = state["current_col"]

    if gesture == "single_blink":
        if col == -1:
            # Enter column scanning mode for this row
            state["current_col"] = 0
        else:
            # Select the key
            key = KEYBOARD[row][col]
            _press_key(key)
            state["current_col"] = -1   # return to row scanning

    elif gesture == "double_blink":
        # Cancel column scan → back to row scanning
        state["current_col"] = -1

    elif gesture == "long_blink":
        # Trigger TTS via SocketIO
        socketio.emit("speak", {"text": state["composed_text"]})

    elif gesture == "gaze_right":
        if col == -1:
            state["current_row"] = (row + 1) % len(KEYBOARD)
        else:
            state["current_col"] = (col + 1) % len(KEYBOARD[row])

    elif gesture == "gaze_left":
        if col == -1:
            state["current_row"] = (row - 1) % len(KEYBOARD)
        else:
            state["current_col"] = (col - 1) % len(KEYBOARD[row])


def _press_key(key: str):
    if key == "SPC":
        state["composed_text"] += " "
    elif key == "DEL":
        state["composed_text"] = state["composed_text"][:-1]
    elif key == "CLEAR":
        state["composed_text"] = ""
    elif key == "SPEAK":
        socketio.emit("speak", {"text": state["composed_text"]})
    else:
        state["composed_text"] += key
    socketio.emit("text_update", {"text": state["composed_text"]})


# ── Background camera + inference thread ──────────────────────────────────────
class CameraThread(threading.Thread):
    """
    Grabs frames from webcam, runs EyeTracker, classifies gestures,
    and emits SocketIO events. Stores frames for MJPEG stream.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self._stop_event = threading.Event()
        self._last_predict = 0.0
        self._last_scan_advance = time.time()
        self._collect_buffer = []   # for data collection mode

    def stop(self):
        self._stop_event.set()

    def run(self):
        global latest_frame, tracker

        # Initialise tracker
        try:
            from eye_tracker import EyeTracker, CalibrationParams
            tracker = EyeTracker(calib=CalibrationParams())
        except Exception as e:
            print(f"[ERROR] EyeTracker init failed: {e}")
            socketio.emit("status", {"camera_ok": False, "model_loaded": model_loaded})
            return

        # Open camera
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cap.isOpened():
            print("[ERROR] Cannot open camera.")
            state["camera_ok"] = False
            socketio.emit("status", {"camera_ok": False, "model_loaded": model_loaded})
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        state["camera_ok"] = True
        socketio.emit("status", {"camera_ok": True, "model_loaded": model_loaded})
        print("[OK] Camera opened.")

        while not self._stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            
            time.sleep(0.01)

            state["frame_count"] += 1
            feat, annotated = tracker.process_frame(frame)

            # ── Data collection mode ──────────────────────────────────────
            if state["collecting"] and feat is not None and tracker.window_ready():
                self._collect_buffer.append({
                    "label": state["collect_label"],
                    "features": tracker.get_window().tolist()
                })
                state["collect_count"] = len(self._collect_buffer)
                socketio.emit("collect_progress", {
                    "count": state["collect_count"],
                    "target": state["collect_target"],
                    "label": state["collect_label"]
                })
                if state["collect_count"] >= state["collect_target"]:
                    self._flush_collected()
                    state["collecting"] = False
                    socketio.emit("collect_done", {"label": state["collect_label"]})

            # ── Inference mode ────────────────────────────────────────────
            elif model_loaded and classifier and feat is not None:
                now = time.time()
                if now - self._last_predict >= config.PREDICT_INTERVAL_S and tracker.window_ready():
                    gesture, conf = classifier.predict(tracker.get_window())
                    state["last_gesture"] = gesture
                    state["confidence"] = round(conf, 3)

                    if gesture != "neutral" and conf >= config.CONFIDENCE_THRESHOLD:
                        _apply_gesture(gesture)
                        tracker.reset_window()

                    # Auto-scan row every SCAN_INTERVAL_S
                    if now - self._last_scan_advance >= config.SCAN_INTERVAL_S:
                        if state["current_col"] == -1:
                            state["current_row"] = (state["current_row"] + 1) % len(KEYBOARD)
                        else:
                            state["current_col"] = (state["current_col"] + 1) % len(KEYBOARD[state["current_row"]])
                        self._last_scan_advance = now

                    self._last_predict = now
                    socketio.emit("state_update", {
                        "gesture": gesture,
                        "confidence": conf,
                        "row": state["current_row"],
                        "col": state["current_col"],
                        "text": state["composed_text"],
                    })

            # ── Encode for MJPEG stream ───────────────────────────────────
            # Draw gesture overlay on frame
            self._draw_overlay(annotated)
            ret2, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ret2:
                with frame_lock:
                    latest_frame = buf.tobytes()

        cap.release()
        print("[INFO] Camera thread stopped.")

    def _draw_overlay(self, frame):
        h, w = frame.shape[:2]
        # Semi-transparent banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (10, 10, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        gesture = state["last_gesture"]
        conf = state["confidence"]
        color = (0, 255, 100) if conf >= config.CONFIDENCE_THRESHOLD else (255, 200, 0)
        cv2.putText(frame, f"Gesture: {gesture}  ({conf:.0%})",
                    (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        row = state["current_row"]
        col = state["current_col"]
        scan_info = f"Row {row+1}  Col {col+1 if col >= 0 else '-'}"
        cv2.putText(frame, scan_info, (w - 200, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 255), 2)

    def _flush_collected(self):
        """Write buffered samples to CSV dataset file."""
        file_exists = os.path.exists(config.DATASET_PATH)
        with open(config.DATASET_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                header = ["label"] + [f"f{i}" for i in range(config.FLAT_DIM)]
                writer.writerow(header)
            for sample in self._collect_buffer:
                writer.writerow([sample["label"]] + sample["features"])
        self._collect_buffer.clear()
        print(f"[OK] Saved {state['collect_count']} samples for '{state['collect_label']}'")


# ── Start background thread ────────────────────────────────────────────────────
cam_thread = CameraThread()
cam_thread.start()

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html",
                           keyboard=KEYBOARD,
                           gestures=config.GESTURE_LABELS,
                           samples_per_class=config.SAMPLES_PER_CLASS)

@app.route("/video_feed")
def video_feed():
    """MJPEG streaming endpoint for live camera feed."""
    def generate():
        last_yielded = None
        while True:
            with frame_lock:
                frame = latest_frame
            if frame and frame != last_yielded:
                last_yielded = frame
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.03)

    return Response(generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/status")
def api_status():
    return jsonify({
        "camera_ok": state["camera_ok"],
        "model_loaded": state["model_loaded"],
        "composed_text": state["composed_text"],
        "current_row": state["current_row"],
        "current_col": state["current_col"],
        "last_gesture": state["last_gesture"],
        "confidence": state["confidence"],
    })

@app.route("/api/collect/start", methods=["POST"])
def collect_start():
    data = request.json
    label = data.get("label", "")
    if label not in config.GESTURE_LABELS:
        return jsonify({"error": "Invalid label"}), 400
    state["collecting"] = True
    state["collect_label"] = label
    state["collect_count"] = 0
    return jsonify({"status": "collecting", "label": label})

@app.route("/api/collect/stop", methods=["POST"])
def collect_stop():
    state["collecting"] = False
    return jsonify({"status": "stopped"})

@app.route("/api/train", methods=["POST"])
def train():
    """Trigger model training in background thread."""
    def _train():
        try:
            import subprocess
            result = subprocess.run(
                [sys.executable, "train_model.py"],
                cwd=config.BASE_DIR,
                capture_output=True, text=True, timeout=120
            )
            if result.returncode == 0:
                _try_load_model()
                socketio.emit("train_done", {"success": True, "log": result.stdout})
            else:
                socketio.emit("train_done", {"success": False, "log": result.stderr})
        except Exception as e:
            socketio.emit("train_done", {"success": False, "log": str(e)})

    threading.Thread(target=_train, daemon=True).start()
    return jsonify({"status": "training_started"})

@app.route("/api/keyboard/select", methods=["POST"])
def keyboard_select():
    """Manual keyboard interaction from browser (mouse/touch fallback)."""
    data = request.json
    key = data.get("key", "")
    if key:
        _press_key(key)
    return jsonify({"text": state["composed_text"]})

# ── Predictive Text Dictionary ──────────────────────────────────────────────────
COMMON_WORDS = [
    "water", "food", "help", "pain", "bathroom", "sleep", "yes", "no", "hello",
    "thanks", "doctor", "medicine", "nurse", "family", "the", "be", "to", "of",
    "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with",
    "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they",
    "we", "say", "her", "she", "or", "an", "will", "my", "one", "all", "would",
    "there", "their", "what", "so", "up", "out", "if", "about", "who", "get",
    "which", "go", "me", "when", "make", "can", "like", "time", "just", "him",
    "know", "take", "people", "into", "year", "your", "good", "some", "could",
    "them", "see", "other", "than", "then", "now", "look", "only", "come", "its",
    "over", "think", "also", "back", "after", "use", "two", "how", "our", "work"
]

@app.route("/api/predict_words", methods=["GET"])
def predict_words():
    """Returns word suggestions based on the last typed word."""
    text = state["composed_text"].strip()
    if not text:
        # Return common emergency/assistive words if empty
        return jsonify({"predictions": ["help", "water", "pain", "bathroom"]})
    
    # Get the current word being typed
    words = state["composed_text"].split(" ")
    last_word = words[-1].lower()
    
    if not last_word:
        return jsonify({"predictions": ["help", "water", "food", "sleep"]})
        
    # Find matching words
    matches = [w for w in COMMON_WORDS if w.startswith(last_word) and w != last_word]
    # If no matches, just return default assistive words
    if not matches:
        matches = ["help", "water", "pain"]
        
    return jsonify({"predictions": matches[:4]})

@app.route("/api/text/append", methods=["POST"])
def text_append():
    """Appends a full predicted word to the text."""
    data = request.json
    word = data.get("word", "")
    if word:
        # Remove the currently typed partial word
        parts = state["composed_text"].split(" ")
        if len(parts) > 0:
            parts[-1] = word
        state["composed_text"] = " ".join(parts) + " "
        socketio.emit("text_update", {"text": state["composed_text"]})
    return jsonify({"status": "success", "text": state["composed_text"]})

@app.route("/api/text/clear", methods=["POST"])
def text_clear():
    state["composed_text"] = ""
    socketio.emit("text_update", {"text": ""})
    return jsonify({"status": "cleared"})

@app.route("/api/alert", methods=["POST"])
def trigger_alert():
    """Triggers a caregiver alert."""
    print("🚨 CAREGIVER ALERT TRIGGERED 🚨")
    socketio.emit("caregiver_alert", {"message": "Emergency Assistance Needed!"})
    return jsonify({"status": "alert_sent"})

# ── SocketIO events ────────────────────────────────────────────────────────────
@socketio.on("connect")
def on_connect():
    emit("status", {
        "camera_ok": state["camera_ok"],
        "model_loaded": state["model_loaded"],
    })
    emit("state_update", {
        "gesture": state["last_gesture"],
        "confidence": state["confidence"],
        "row": state["current_row"],
        "col": state["current_col"],
        "text": state["composed_text"],
    })

@socketio.on("manual_gesture")
def on_manual_gesture(data):
    gesture = data.get("gesture", "neutral")
    _apply_gesture(gesture)
    emit("state_update", {
        "gesture": gesture,
        "confidence": 1.0,
        "row": state["current_row"],
        "col": state["current_col"],
        "text": state["composed_text"],
    }, broadcast=True)

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  AI Eye Gesture Communication — Web App")
    print("  Open:  http://localhost:8080")
    print("=" * 60)
    socketio.run(app, host="0.0.0.0", port=8080, debug=False,
                 allow_unsafe_werkzeug=True)
