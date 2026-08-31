"""
speech.py — Non-blocking TTS wrapper around pyttsx3.

Notes (macOS specific):
  • pyttsx3 on macOS uses the built-in NSSpeechSynthesizer ('nsss' driver).
  • runAndWait() is synchronous and blocks the main thread, so we run
    speech in a daemon thread so the UI stays responsive.
  • pyttsx3 can sometimes crash its internal run-loop on macOS; the wrapper
    auto-reinitialises the engine if it raises an exception.

Usage:
    s = Speech()
    s.speak("Hello world")   # non-blocking
    s.stop()                 # interrupt current speech
    s.shutdown()             # clean up
"""

import threading
import queue
import time
import pyttsx3


class Speech:
    """
    Non-blocking TTS using a background daemon thread.

    A request queue serialises calls so back-to-back speak() calls don't
    overlap — the previous utterance is interrupted before the next starts.
    """

    def __init__(self, rate: int = 160, volume: float = 1.0):
        self._rate   = rate
        self._volume = volume
        self._q: queue.Queue[str | None] = queue.Queue()
        self._engine: pyttsx3.Engine | None = None
        self._lock   = threading.Lock()
        self._stop_flag = threading.Event()

        # Start the daemon worker thread
        self._thread = threading.Thread(
            target=self._worker, daemon=True, name="SpeechWorker"
        )
        self._thread.start()

    # ── Public API ────────────────────────────────────────────────────────────
    def speak(self, text: str):
        """Enqueue text for speech.  Returns immediately."""
        if not text.strip():
            return
        # Clear pending items so only the latest request is spoken
        self._drain_queue()
        self._q.put(text)

    def stop(self):
        """Interrupt the current utterance and clear the queue."""
        self._drain_queue()
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.stop()
                except Exception:
                    pass

    def shutdown(self):
        """Stop the worker thread gracefully."""
        self._stop_flag.set()
        self._q.put(None)   # Sentinel to unblock the worker
        self._thread.join(timeout=2.0)

    # ── Internal ──────────────────────────────────────────────────────────────
    def _drain_queue(self):
        """Empty the queue without processing any items."""
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _init_engine(self) -> pyttsx3.Engine:
        """Create (or reinitialise) the pyttsx3 engine."""
        engine = pyttsx3.init()
        engine.setProperty("rate",   self._rate)
        engine.setProperty("volume", self._volume)
        return engine

    def _worker(self):
        """Background thread: pull text from queue and speak it."""
        while not self._stop_flag.is_set():
            text = self._q.get()
            if text is None:
                break   # Sentinel — shut down

            # Reinit engine if needed (handles macOS crash recovery)
            with self._lock:
                if self._engine is None:
                    try:
                        self._engine = self._init_engine()
                    except Exception as exc:
                        print(f"[TTS] Engine init failed: {exc}")
                        continue

            try:
                with self._lock:
                    self._engine.say(text)
                    self._engine.runAndWait()
            except RuntimeError:
                # pyttsx3 runLoop crash — reinit on next call
                with self._lock:
                    self._engine = None
            except Exception as exc:
                print(f"[TTS] Unexpected error: {exc}")
                with self._lock:
                    self._engine = None
