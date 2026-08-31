"""
ui.py — Scanning keyboard + text display + emergency alert (pygame).

Layout (1280 × 720):
┌──────────────────────────────┬───────────────────┐
│   Left panel (800px)         │  Right panel      │
│   Scanning keyboard grid     │  (480px)          │
│   Row auto-highlights 1.5s   │  Live text box    │
│                              │  Phrase history   │
│                              │  Debug overlay    │
└──────────────────────────────┴───────────────────┘

Gesture → UI action mapping:
  neutral      → no action
  single_blink → select highlighted key / column
  double_blink → confirm "SPEAK" command
  long_blink   → emergency alert (red flash + beep)
  gaze_left    → pause row scan, move column cursor left
  gaze_right   → pause row scan, move column cursor right
  gaze_center  → resume row scan

Accessibility design choices:
  • High-contrast colors (yellow on black, white on dark blue)
  • Large fonts (32–48 px) — no fine motor input required
  • Emergency alert overrides all other UI state
"""

import time
import threading
import numpy as np
import pygame

import config
from speech import Speech


# ─── Emergency beep (440 Hz, 0.3s) ───────────────────────────────────────────
def _make_beep(frequency: int = 880, duration_ms: int = 400,
               volume: float = 0.9) -> pygame.mixer.Sound:
    sample_rate = 44100
    n_samples   = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n_samples, endpoint=False)
    wave = (volume * np.sin(2 * np.pi * frequency * t) * 32767).astype(np.int16)
    # pygame needs stereo
    stereo = np.column_stack([wave, wave])
    sound = pygame.sndarray.make_sound(stereo)
    return sound


# ─── Key button ───────────────────────────────────────────────────────────────
class KeyButton:
    """Represents one key cell in the scanning grid."""

    def __init__(self, label: str, rect: pygame.Rect):
        self.label = label
        self.rect  = rect
        self.state = "normal"   # "normal" | "row_hl" | "col_hl" | "selected"

    def draw(self, surface: pygame.Surface, font: pygame.font.Font):
        if self.state == "row_hl":
            bg = config.COLOR_KEY_ROW_HL
        elif self.state == "col_hl":
            bg = config.COLOR_KEY_COL_HL
        elif self.state == "selected":
            bg = config.COLOR_SELECTED
        else:
            bg = config.COLOR_KEY_DEFAULT

        pygame.draw.rect(surface, bg, self.rect, border_radius=6)
        pygame.draw.rect(surface, (80, 80, 120), self.rect, 1, border_radius=6)

        text_surf = font.render(self.label, True, config.COLOR_KEY_TEXT)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)


# ─── UI class ─────────────────────────────────────────────────────────────────
class UI:
    """
    Pygame-based scanning keyboard UI.

    Call update(gesture, confidence, debug_info) every frame.
    Call run_event_loop() to handle pygame events and redraw.
    """

    MAX_HISTORY = 5   # Number of past phrases to display

    def __init__(self, speech: Speech):
        pygame.init()
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)

        self.speech = speech
        self.screen = pygame.display.set_mode(
            (config.UI_WIDTH, config.UI_HEIGHT)
        )
        pygame.display.set_caption("Eye Gesture Communication System")

        # Fonts
        self._font_key     = pygame.font.SysFont("dejavusans", config.FONT_SIZE_KEY, bold=True)
        self._font_text    = pygame.font.SysFont("dejavusans", config.FONT_SIZE_TEXT)
        self._font_history = pygame.font.SysFont("dejavusans", config.FONT_SIZE_HISTORY)
        self._font_debug   = pygame.font.SysFont("dejavumono", config.FONT_SIZE_DEBUG)
        self._font_alert   = pygame.font.SysFont("dejavusans", config.FONT_SIZE_ALERT, bold=True)

        # Sound
        self._beep = _make_beep()

        # Keyboard grid
        self._buttons: list[list[KeyButton]] = self._build_keyboard()
        self._rows    = len(config.KEYBOARD_ROWS)
        self._cols    = len(config.KEYBOARD_ROWS[0])

        # Scanning state
        self._cur_row  = 0
        self._cur_col: int | None = None   # None = row-scanning mode
        self._scanning_rows   = True
        self._last_scan_t     = time.time()

        # Text state
        self._composed = ""
        self._history: list[str] = []

        # Alert state
        self._alert_active  = False
        self._alert_until_t = 0.0

        # Debug
        self._debug_on  = False
        self._last_gesture   = "—"
        self._last_confidence = 0.0
        self._debug_info: dict = {}

        # Flash effect for selected key
        self._flash_key: KeyButton | None = None
        self._flash_until_t = 0.0

        self._running = True

    # ── Build keyboard ────────────────────────────────────────────────────────
    def _build_keyboard(self) -> list[list[KeyButton]]:
        margin  = 10
        pad     = config.PANEL_LEFT_W
        rows    = config.KEYBOARD_ROWS
        n_rows  = len(rows)
        n_cols  = max(len(r) for r in rows)

        avail_w = pad - 2 * margin
        avail_h = config.UI_HEIGHT - 2 * margin
        kw = avail_w // n_cols - 4
        kh = avail_h // n_rows - 4

        buttons = []
        for r, row in enumerate(rows):
            row_btns = []
            for c, label in enumerate(row):
                x = margin + c * (kw + 4)
                y = margin + r * (kh + 4)
                rect = pygame.Rect(x, y, kw, kh)
                row_btns.append(KeyButton(label, rect))
            buttons.append(row_btns)
        return buttons

    # ── Gesture handler ───────────────────────────────────────────────────────
    def handle_gesture(self, gesture: str, confidence: float):
        """Called by main.py with the latest classified gesture."""
        self._last_gesture    = gesture
        self._last_confidence = confidence

        if gesture == "long_blink":
            self._trigger_alert()
            return

        if self._alert_active:
            return   # All input blocked during alert

        if gesture == "gaze_left":
            self._enter_column_mode()
            self._move_col(-1)
        elif gesture == "gaze_right":
            self._enter_column_mode()
            self._move_col(+1)
        elif gesture == "gaze_center":
            self._resume_row_scan()
        elif gesture == "single_blink":
            self._select_current()
        elif gesture == "double_blink":
            self._speak_text()

    # ── Selection logic ───────────────────────────────────────────────────────
    def _select_current(self):
        if self._cur_col is None:
            # Blink in row-scan mode: enter column selection for current row
            self._enter_column_mode()
            self._cur_col = 0
        else:
            # Blink in column-scan mode: activate the key
            label = config.KEYBOARD_ROWS[self._cur_row][self._cur_col]
            self._activate_key(label)

    def _activate_key(self, label: str):
        """Process a key activation."""
        btn = self._buttons[self._cur_row][self._cur_col]
        self._flash_key     = btn
        self._flash_until_t = time.time() + 0.3

        if label == "SPC":
            self._composed += " "
        elif label == "DEL":
            self._composed = self._composed[:-1]
        elif label == "SPEAK":
            self._speak_text()
        elif label == "CLEAR":
            self._composed = ""
        else:
            self._composed += label

        self._resume_row_scan()

    def _speak_text(self):
        if self._composed.strip():
            self.speech.speak(self._composed.strip())
            self._history.insert(0, self._composed.strip())
            if len(self._history) > self.MAX_HISTORY:
                self._history.pop()

    # ── Scanning control ──────────────────────────────────────────────────────
    def _enter_column_mode(self):
        self._scanning_rows = False
        if self._cur_col is None:
            self._cur_col = 0

    def _resume_row_scan(self):
        self._scanning_rows = True
        self._cur_col = None
        self._last_scan_t = time.time()

    def _move_col(self, delta: int):
        if self._cur_col is None:
            self._cur_col = 0
        n_cols = len(config.KEYBOARD_ROWS[self._cur_row])
        self._cur_col = (self._cur_col + delta) % n_cols

    def _advance_row(self):
        self._cur_row = (self._cur_row + 1) % self._rows

    # ── Alert ─────────────────────────────────────────────────────────────────
    def _trigger_alert(self):
        self._alert_active  = True
        self._alert_until_t = time.time() + 3.0   # Show for 3 seconds
        self.speech.speak("Emergency! Emergency!")
        try:
            self._beep.play()
        except Exception:
            pass

    # ── Update & draw ─────────────────────────────────────────────────────────
    def update(self, debug_info: dict | None = None):
        """
        Advance scanning timers and redraw the full frame.
        Call this once per main loop iteration (30 fps).
        """
        now = time.time()

        # Row auto-advance
        if self._scanning_rows and not self._alert_active:
            if now - self._last_scan_t >= config.SCAN_INTERVAL_S:
                self._advance_row()
                self._last_scan_t = now

        # Clear alert
        if self._alert_active and now > self._alert_until_t:
            self._alert_active = False

        # Clear flash
        if self._flash_key and now > self._flash_until_t:
            self._flash_key = None

        if debug_info:
            self._debug_info = debug_info

        self._draw()

    def _draw(self):
        self.screen.fill(config.COLOR_BG)

        if self._alert_active:
            self._draw_alert()
        else:
            self._update_button_states()
            self._draw_keyboard()
            self._draw_right_panel()

        if self._debug_on:
            self._draw_debug()

        pygame.display.flip()

    def _update_button_states(self):
        for r, row in enumerate(self._buttons):
            for c, btn in enumerate(row):
                if self._flash_key is btn:
                    btn.state = "selected"
                elif self._cur_col is None:
                    # Row-scanning mode
                    btn.state = "row_hl" if r == self._cur_row else "normal"
                else:
                    # Column-scanning mode
                    if r == self._cur_row and c == self._cur_col:
                        btn.state = "col_hl"
                    elif r == self._cur_row:
                        btn.state = "row_hl"
                    else:
                        btn.state = "normal"

    def _draw_keyboard(self):
        for row in self._buttons:
            for btn in row:
                btn.draw(self.screen, self._font_key)

    def _draw_right_panel(self):
        rx = config.PANEL_LEFT_W + 10
        ry = 10
        rw = config.PANEL_RIGHT_W - 20

        # ── Current gesture badge ──────────────────────────────────────────
        g_surf = self._font_debug.render(
            f"Gesture: {self._last_gesture}  ({self._last_confidence:.0%})",
            True, config.COLOR_DEBUG_FG,
        )
        self.screen.blit(g_surf, (rx, ry))
        ry += 28

        # ── Composed text box ──────────────────────────────────────────────
        text_rect = pygame.Rect(rx, ry, rw, 180)
        pygame.draw.rect(self.screen, config.COLOR_TEXT_BOX_BG, text_rect, border_radius=8)
        pygame.draw.rect(self.screen, (80, 80, 160), text_rect, 2, border_radius=8)

        # Word-wrap composed text
        words = self._composed.split(" ")
        lines = []
        current = ""
        for w in words:
            test = (current + " " + w).strip()
            tw, _ = self._font_text.size(test)
            if tw > rw - 16:
                if current:
                    lines.append(current)
                current = w
            else:
                current = test
        if current:
            lines.append(current)
        for i, line in enumerate(lines[-4:]):   # Show last 4 wrapped lines
            ts = self._font_text.render(line, True, config.COLOR_TEXT_BOX_FG)
            self.screen.blit(ts, (rx + 8, ry + 8 + i * (config.FONT_SIZE_TEXT + 4)))

        ry += 190

        # ── Phrase history ─────────────────────────────────────────────────
        hs = self._font_history.render("Recent phrases:", True, (160, 160, 200))
        self.screen.blit(hs, (rx, ry))
        ry += 24
        for phrase in self._history:
            ph_rect = pygame.Rect(rx, ry, rw, 30)
            pygame.draw.rect(self.screen, config.COLOR_HISTORY_BG, ph_rect, border_radius=4)
            ps = self._font_history.render(phrase[:40], True, config.COLOR_HISTORY_FG)
            self.screen.blit(ps, (rx + 6, ry + 5))
            ry += 34

        # ── Mode indicator ─────────────────────────────────────────────────
        mode = "COL-SELECT" if not self._scanning_rows else "ROW-SCAN"
        mode_color = (0, 220, 130) if not self._scanning_rows else (200, 200, 60)
        ms = self._font_debug.render(f"Mode: {mode}", True, mode_color)
        self.screen.blit(ms, (rx, config.UI_HEIGHT - 30))

    def _draw_alert(self):
        self.screen.fill(config.COLOR_ALERT_BG)
        msg1 = self._font_alert.render("⚠  EMERGENCY  ⚠", True, config.COLOR_ALERT_TEXT)
        msg2 = self._font_key.render("Long-blink triggered an emergency alert", True, (255, 255, 255))
        self.screen.blit(msg1, msg1.get_rect(center=(config.UI_WIDTH // 2, config.UI_HEIGHT // 2 - 40)))
        self.screen.blit(msg2, msg2.get_rect(center=(config.UI_WIDTH // 2, config.UI_HEIGHT // 2 + 40)))

    def _draw_debug(self):
        lines = [
            f"Gesture:    {self._debug_info.get('gesture', '—')}",
            f"Confidence: {self._debug_info.get('confidence', 0):.3f}",
            f"EAR_right:  {self._debug_info.get('ear_r', 0):.3f}",
            f"EAR_left:   {self._debug_info.get('ear_l', 0):.3f}",
            f"EAR_avg:    {self._debug_info.get('ear_avg', 0):.3f}",
            f"Iris_rx:    {self._debug_info.get('iris_rx', 0):.3f}",
            f"Iris_lx:    {self._debug_info.get('iris_lx', 0):.3f}",
            f"Row/Col:    {self._cur_row} / {self._cur_col}",
        ]
        overlay = pygame.Surface((280, len(lines) * 20 + 10), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.screen.blit(overlay, (config.PANEL_LEFT_W - 290, 10))
        for i, line in enumerate(lines):
            s = self._font_debug.render(line, True, config.COLOR_DEBUG_FG)
            self.screen.blit(s, (config.PANEL_LEFT_W - 286, 14 + i * 20))

    # ── Event handling ────────────────────────────────────────────────────────
    def process_events(self) -> bool:
        """
        Process pygame events.  Returns False if the app should quit.
        Keyboard shortcuts:
          Q / Esc → quit
          D       → toggle debug overlay
          Space   → simulate single blink (testing)
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    return False
                if event.key == pygame.K_d:
                    self._debug_on = not self._debug_on
                if event.key == pygame.K_SPACE:
                    # Manual single-blink simulation for testing
                    self.handle_gesture("single_blink", 1.0)
        return True

    def quit(self):
        """Tear down pygame."""
        pygame.quit()
