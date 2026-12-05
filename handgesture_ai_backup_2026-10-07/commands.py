"""
GestureVoice — Command Framework
Each gesture can trigger: speech, a system command, or BOTH.
Commands are stored in a JSON file alongside the CSV database.
"""

import os
import json
import subprocess
import platform
import threading

_DIR = os.path.dirname(os.path.abspath(__file__))
COMMANDS_FILE = os.path.join(_DIR, "gesture_commands.json")

IS_MAC = platform.system() == "Darwin"

# ─── Built-in system command templates ──────────────────────────────────────

SYSTEM_COMMAND_PRESETS = {
    "None (Speech Only)":        None,
    "Volume Up":                  "vol_up",
    "Volume Down":                "vol_down",
    "Mute / Unmute":              "vol_mute",
    "Take Screenshot":            "screenshot",
    "Play / Pause Media":         "media_play",
    "Next Track":                 "media_next",
    "Previous Track":             "media_prev",
    "Scroll Up":                  "scroll_up",
    "Scroll Down":                "scroll_down",
    "Lock Screen":                "lock",
    "Open Browser":               "open_browser",
    "Custom Shell Command…":      "custom",
}

def run_command(cmd_key: str, custom_cmd: str = ""):
    """Execute a system command by key. Non-blocking."""
    threading.Thread(target=_exec, args=(cmd_key, custom_cmd), daemon=True).start()

def _exec(cmd_key: str, custom_cmd: str):
    try:
        if cmd_key is None or cmd_key == "None (Speech Only)":
            return
        if cmd_key == "vol_up":
            if IS_MAC:
                subprocess.call(["osascript", "-e",
                    "set volume output volume (output volume of (get volume settings) + 10)"])
        elif cmd_key == "vol_down":
            if IS_MAC:
                subprocess.call(["osascript", "-e",
                    "set volume output volume (output volume of (get volume settings) - 10)"])
        elif cmd_key == "vol_mute":
            if IS_MAC:
                subprocess.call(["osascript", "-e",
                    "set volume output muted (not (output muted of (get volume settings)))"])
        elif cmd_key == "screenshot":
            if IS_MAC:
                subprocess.Popen(["screencapture", "-i", "-x",
                    os.path.expanduser(f"~/Desktop/GV_{int(__import__('time').time())}.png")])
        elif cmd_key == "media_play":
            if IS_MAC:
                subprocess.call(["osascript", "-e",
                    'tell application "System Events" to key code 49'])
        elif cmd_key == "media_next":
            if IS_MAC:
                subprocess.call(["osascript", "-e",
                    'tell application "System Events" to key code 124'])
        elif cmd_key == "media_prev":
            if IS_MAC:
                subprocess.call(["osascript", "-e",
                    'tell application "System Events" to key code 123'])
        elif cmd_key == "scroll_up":
            if IS_MAC:
                subprocess.call(["osascript", "-e",
                    'tell application "System Events" to scroll up'])
        elif cmd_key == "scroll_down":
            if IS_MAC:
                subprocess.call(["osascript", "-e",
                    'tell application "System Events" to scroll down'])
        elif cmd_key == "lock":
            if IS_MAC:
                subprocess.call(["pmset", "displaysleepnow"])
        elif cmd_key == "open_browser":
            if IS_MAC:
                subprocess.Popen(["open", "-a", "Safari"])
        elif cmd_key == "custom" and custom_cmd:
            subprocess.Popen(custom_cmd, shell=True)
    except Exception as e:
        print(f"[CMD] Error running '{cmd_key}': {e}")


# ─── Gesture command store ───────────────────────────────────────────────────

class GestureCommandStore:
    """
    Persists {gesture_name: {speech_text, cmd_key, custom_cmd}} to JSON.
    """

    def __init__(self):
        self._data: dict = {}
        self._load()

    def _load(self):
        if os.path.exists(COMMANDS_FILE):
            try:
                with open(COMMANDS_FILE) as f:
                    self._data = json.load(f)
            except Exception:
                self._data = {}

    def _save(self):
        with open(COMMANDS_FILE, "w") as f:
            json.dump(self._data, f, indent=2)

    def set(self, gesture: str, speech_text: str, cmd_key: str, custom_cmd: str = ""):
        self._data[gesture] = {
            "speech_text": speech_text,
            "cmd_key": cmd_key,
            "custom_cmd": custom_cmd,
        }
        self._save()

    def get(self, gesture: str) -> dict:
        return self._data.get(gesture, {
            "speech_text": gesture,   # Default: speak the gesture name
            "cmd_key": None,
            "custom_cmd": "",
        })

    def remove(self, gesture: str):
        self._data.pop(gesture, None)
        self._save()

    def all(self) -> dict:
        return dict(self._data)
