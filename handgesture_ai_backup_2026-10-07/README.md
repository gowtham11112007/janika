# 🤟 GestureVoice

**Real-Time Hand Gesture-to-Voice Translation System**

GestureVoice is an AI-powered assistive communication tool that watches your hand through a webcam, recognizes specific hand gestures in real time, and converts them into spoken words. You make a hand sign, and the laptop speaks it out loud.

---

## ✨ Features

- **Real-time hand tracking** using Google MediaPipe (21 landmark points)
- **10 pre-defined gestures** recognized with rule-based classification
- **Instant voice output** via text-to-speech engine
- **Clean UI overlay** with gesture label, confidence bar, FPS counter, and hand skeleton
- **Stability filtering** — only speaks when a gesture is held consistently
- **Cooldown system** — prevents repetitive speech output
- Runs on any laptop with a standard webcam — **no GPU or special hardware required**

---

## 🎯 Supported Gestures

| # | Gesture | Hand Sign | Spoken Word |
|---|---------|-----------|-------------|
| 1 | **Hello** | Open palm, fingers spread apart | "Hello" |
| 2 | **Yes** | Thumbs up 👍 | "Yes" |
| 3 | **No** | Closed fist ✊ | "No" |
| 4 | **Thank You** | Four fingers up, close together | "Thank You" |
| 5 | **Help** | All five fingers up | "Help" |
| 6 | **Stop** | Palm forward, fingers together ✋ | "Stop" |
| 7 | **Peace** | Index + middle finger up ✌️ | "Peace" |
| 8 | **OK** | Thumb-index circle, others extended 👌 | "OK" |
| 9 | **Call Me** | Thumb + pinky extended 🤙 | "Call Me" |
| 10 | **Pointing** | Only index finger extended ☝️ | "Pointing" |

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.9 or higher
- A working webcam
- macOS / Windows / Linux

### Install

```bash
# Navigate to the project directory
cd "handgesture ai"

# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate       # macOS/Linux
# venv\Scripts\activate        # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run

```bash
python gesture_voice.py
```

---

## 🎮 Controls

| Key | Action |
|-----|--------|
| `q` | Quit the application |
| `r` | Reset gesture history and cooldown timers |

---

## 🏗️ Project Structure

```
handgesture ai/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── config.py              # Configuration (thresholds, colors, settings)
├── gestures.py            # Gesture definitions and classification rules
└── gesture_voice.py       # Main application entry point
```

---

## ⚙️ Configuration

All tunable parameters are in [`config.py`](config.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CONFIDENCE_THRESHOLD` | 0.75 | Minimum confidence to accept a gesture |
| `COOLDOWN_SECONDS` | 2.0 | Seconds before re-speaking the same gesture |
| `STABILITY_FRAMES` | 5 | Consecutive frames required for stable detection |
| `TTS_RATE` | 160 | Speech speed (words per minute) |
| `MIN_DETECTION_CONFIDENCE` | 0.7 | MediaPipe hand detection threshold |

---

## 🧠 How It Works

1. **Capture** — OpenCV reads frames from the webcam
2. **Track** — MediaPipe Hands detects 21 3D landmarks on the hand
3. **Classify** — Rule-based logic analyzes finger states (up/down), spread angles, and distances to identify the gesture
4. **Speak** — pyttsx3 (or macOS `say`) converts the gesture name to speech in a background thread

The loop runs at ~30 FPS, making detection feel near-instant.

---

## 🔮 Future Scope

- Expand gesture vocabulary
- Train a custom ML model for more complex gestures
- Full sign language alphabet support
- Mobile app version
- Multi-language voice output

---

## 📝 License

This project is developed as a capstone project for educational purposes.

---

*Built with ❤️ using MediaPipe, OpenCV, and Python*
