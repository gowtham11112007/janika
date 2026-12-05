"""
GestureVoice — Phrase Store
Maps each trained gesture to a custom spoken phrase.
Simple JSON file: { "gesture_name": "I need water" }
"""

import os
import json

_DIR = os.path.dirname(os.path.abspath(__file__))
PHRASES_FILE = os.path.join(_DIR, "phrases.json")

# Pre-built common communication phrases grouped by category
COMMON_PHRASES = {
    "Greetings": [
        "Hello", "Good morning", "Good evening",
        "How are you?", "Nice to meet you", "Goodbye",
    ],
    "Basic Needs": [
        "I need water", "I am hungry", "I need to rest",
        "I need the bathroom", "I am tired", "I am in pain",
    ],
    "Yes / No": [
        "Yes", "No", "Maybe", "I don't know",
        "I agree", "I disagree",
    ],
    "Emergency": [
        "Help me please", "Call a doctor", "I need assistance",
        "Call my family", "Something is wrong",
    ],
    "Emotions": [
        "I am happy", "I am sad", "I am angry",
        "I am scared", "I feel okay", "Thank you",
    ],
    "Questions": [
        "What time is it?", "Where are we?",
        "Can you help me?", "Can you wait?",
        "Please repeat that", "I don't understand",
    ],
}


class PhraseStore:
    def __init__(self):
        self._data: dict = {}
        self._load()

    def _load(self):
        if os.path.exists(PHRASES_FILE):
            try:
                with open(PHRASES_FILE) as f:
                    self._data = json.load(f)
            except Exception:
                self._data = {}

    def _save(self):
        with open(PHRASES_FILE, "w") as f:
            json.dump(self._data, f, indent=2)

    def set(self, gesture: str, phrase: str):
        self._data[gesture] = phrase
        self._save()

    def get(self, gesture: str) -> str:
        """Return the phrase for a gesture, or the gesture name itself as fallback."""
        return self._data.get(gesture, gesture)

    def remove(self, gesture: str):
        self._data.pop(gesture, None)
        self._save()

    def all(self) -> dict:
        return dict(self._data)
