/**
 * EyeSpeak AI — app.js
 * Handles wizard, SocketIO, keyboard, TTS, gesture controls
 */

// ── Socket ────────────────────────────────────────────────────────────────────
const socket = io();
let row = 0, col = -1;
let gestureHistory = [];
let fpsCount = 0, lastFps = Date.now();
let toastTimer = null;

// ── Gesture metadata ──────────────────────────────────────────────────────────
const GESTURES = [
  { id: 'neutral',      emoji: '😐', title: 'Neutral — Eyes Open',    hint: 'Sit still, eyes open, look straight at the camera. Do NOT blink.' },
  { id: 'single_blink', emoji: '😉', title: 'Single Blink',           hint: 'Do ONE normal blink (like you normally would). Then open your eyes.' },
  { id: 'double_blink', emoji: '😄', title: 'Double Blink',           hint: 'Blink TWICE quickly — one after another — then open eyes.' },
  { id: 'long_blink',   emoji: '😴', title: 'Long Blink',             hint: 'Close your eyes and hold them closed for about 1 second, then open.' },
  { id: 'gaze_left',    emoji: '👈', title: 'Turn Head Left',              hint: 'Turn your head towards the LEFT side of the screen. Hold it for a moment.' },
  { id: 'gaze_right',   emoji: '👉', title: 'Turn Head Right',             hint: 'Turn your head towards the RIGHT side of the screen. Hold it for a moment.' },
  { id: 'gaze_center',  emoji: '🎯', title: 'Face Centre',            hint: 'Look back at the centre of the screen (at the camera). Hold still.' },
];

// ── Wizard state ──────────────────────────────────────────────────────────────
let wizStep = 0;
let trainingIdx = 0;
let trainingActive = false;
let trainProgressTimer = null;
const COLLECT_TARGET = 30;

// ════════════════════════════════════════════════════════════
// SOCKET EVENTS
// ════════════════════════════════════════════════════════════

socket.on('connect', () => {
  toast('🟢 Connected to EyeSpeak AI');
  updateCamCheck();
});

socket.on('status', data => {
  setBadge('camera-status', data.camera_ok);
  setBadge('model-status', data.model_loaded);
  updateCamCheck(data.camera_ok);
  if (data.model_loaded) {
    document.getElementById('wiz-1-btn')?.setAttribute('data-model', 'yes');
  }
});

socket.on('state_update', data => {
  updateKeyboard(data.row, data.col);
  setGestureBadge(data.gesture, data.confidence);
  if (data.text !== undefined) setTyped(data.text);
  addHistory(data.gesture, data.confidence);
  fpsCount++;
});

socket.on('text_update', data => setTyped(data.text));
socket.on('speak', data => speakBrowser(data.text));

socket.on('collect_done', data => {
  if (trainingActive) nextTrainingGesture();
});

socket.on('train_done', data => {
  clearInterval(trainProgressTimer);
  const bar = document.getElementById('train-bar');
  const status = document.getElementById('train-status');
  if (data.success) {
    if (bar) bar.style.width = '100%';
    if (status) status.textContent = '✅ Training complete!';
    setBadge('model-status', true);
    setTimeout(() => wizGoto(5), 1200);
  } else {
    if (status) status.textContent = '❌ Training failed. Try re-training.';
  }
});

// FPS counter
setInterval(() => {
  const now = Date.now();
  const fps = Math.round(fpsCount / ((now - lastFps) / 1000));
  const el = document.getElementById('fps');
  if (el) el.textContent = fps + ' fps';
  fpsCount = 0;
  lastFps = now;
}, 2000);

// ════════════════════════════════════════════════════════════
// WIZARD LOGIC
// ════════════════════════════════════════════════════════════

function wizNext() {
  wizGoto(wizStep + 1);
}

function wizGoto(n) {
  document.getElementById('wiz-' + wizStep)?.classList.remove('active');
  wizStep = n;
  document.getElementById('wiz-' + n)?.classList.add('active');
  // Update dots
  const dots = document.querySelectorAll('.wd');
  dots.forEach((d, i) => d.classList.toggle('active', i === n));
}

function updateCamCheck(ok) {
  const overlay = document.getElementById('cam-check-overlay');
  const okMsg = document.getElementById('cam-ok-msg');
  const failMsg = document.getElementById('cam-fail-msg');
  if (ok === true) {
    overlay?.classList.add('hidden');
    if (okMsg) okMsg.style.display = 'block';
    if (failMsg) failMsg.style.display = 'none';
    setBadge('camera-status', true);
  } else if (ok === false) {
    if (failMsg) failMsg.style.display = 'block';
    if (okMsg) okMsg.style.display = 'none';
  }
}

function camError() {
  updateCamCheck(false);
}

// ── Per-gesture recording wizard ──────────────────────────────────────────────

function startTrainingWizard() {
  trainingIdx = 0;
  trainingActive = true;
  wizGoto(3);
  // Build dots
  const dotsEl = document.getElementById('rec-dots');
  if (dotsEl) {
    dotsEl.innerHTML = GESTURES.map((_, i) =>
      `<div class="rs-dot" id="rs-${i}"></div>`
    ).join('');
  }
  runGestureStep(0);
}

function runGestureStep(idx) {
  const g = GESTURES[idx];
  const emojiEl = document.getElementById('rec-emoji');
  const titleEl = document.getElementById('rec-title');
  const hintEl  = document.getElementById('rec-hint');
  const msgEl   = document.getElementById('rec-msg');

  if (emojiEl) emojiEl.textContent = g.emoji;
  if (titleEl) titleEl.textContent = g.title;
  if (hintEl)  hintEl.textContent  = g.hint;
  if (msgEl)   msgEl.textContent   = '';

  // Highlight current dot
  document.querySelectorAll('.rs-dot').forEach((d, i) => {
    d.classList.remove('current', 'done');
    if (i < idx) d.classList.add('done');
    if (i === idx) d.classList.add('current');
  });

  setCircle(0);
  startCountdown(3, () => {
    // Start recording
    if (msgEl) msgEl.textContent = `Recording ${g.title}…`;
    fetch('/api/collect/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ label: g.id })
    });
    animateCircle(COLLECT_TARGET * 0.2 * 1000); // ~seconds
  });
}

function startCountdown(from, cb) {
  const el = document.getElementById('rec-countdown');
  const lbl = document.getElementById('rec-label');
  let n = from;
  if (lbl) lbl.textContent = 'Get ready…';
  if (el) el.textContent = n;
  const iv = setInterval(() => {
    n--;
    if (el) el.textContent = n > 0 ? n : '▶';
    if (n <= 0) {
      clearInterval(iv);
      if (lbl) lbl.textContent = 'Recording!';
      cb();
    }
  }, 1000);
}

function animateCircle(durationMs) {
  const circle = document.getElementById('rec-progress-circle');
  const circumference = 283;
  const start = Date.now();
  const iv = setInterval(() => {
    const elapsed = Date.now() - start;
    const pct = Math.min(elapsed / durationMs, 1);
    if (circle) {
      circle.style.strokeDashoffset = circumference * (1 - pct);
    }
    if (pct >= 1) clearInterval(iv);
  }, 50);
}

function setCircle(pct) {
  const circle = document.getElementById('rec-progress-circle');
  if (circle) circle.style.strokeDashoffset = 283 * (1 - pct);
}

function nextTrainingGesture() {
  // Mark current gesture done in list
  const g = GESTURES[trainingIdx];
  const tick = document.getElementById('tick-' + g.id);
  if (tick) { tick.textContent = '✅'; tick.classList.add('done'); }

  trainingIdx++;
  if (trainingIdx >= GESTURES.length) {
    // All done — start training
    trainingActive = false;
    wizGoto(4);
    startModelTraining();
  } else {
    runGestureStep(trainingIdx);
  }
}

function startModelTraining() {
  const bar = document.getElementById('train-bar');
  const status = document.getElementById('train-status');
  const msgs = [
    'Analysing your gesture patterns…',
    'Building feature vectors…',
    'Training SVM classifier…',
    'Calibrating thresholds…',
    'Almost done…',
  ];
  let pct = 5;
  let mi = 0;
  trainProgressTimer = setInterval(() => {
    pct = Math.min(pct + 4, 90);
    if (bar) bar.style.width = pct + '%';
    if (mi < msgs.length && pct > (mi + 1) * 15) {
      if (status) status.textContent = msgs[mi];
      mi++;
    }
  }, 600);

  fetch('/api/train', { method: 'POST' });
}

function closeWizard() {
  document.getElementById('wizard').style.display = 'none';
  document.getElementById('app-wrap').style.display = 'flex';
  toast('👁️ EyeSpeak AI ready! Blink to select keys.');
}

function openWizardRetrain() {
  document.getElementById('app-wrap').style.display = 'none';
  document.getElementById('wizard').style.display = 'flex';
  trainingIdx = 0;
  wizGoto(2);
  document.getElementById('wizard').style.display = 'flex';
}

// ════════════════════════════════════════════════════════════
// UI HELPERS
// ════════════════════════════════════════════════════════════

function setBadge(id, ok) {
  const el = document.getElementById(id);
  if (!el) return;
  el.classList.remove('ok', 'error');
  el.classList.add(ok ? 'ok' : 'error');
}

function setGestureBadge(gesture, conf) {
  const lbl = document.getElementById('gesture-label');
  const badge = document.getElementById('conf-badge');
  if (lbl) lbl.textContent = gesture.replace(/_/g, ' ');
  if (badge) badge.textContent = Math.round(conf * 100) + '%';
}

function setTyped(text) {
  const el = document.getElementById('typed');
  if (el) el.textContent = text || '';
}

function addHistory(gesture, conf) {
  if (gesture === 'neutral') return;
  if (gestureHistory[0]?.g === gesture) return;
  gestureHistory.unshift({ g: gesture, c: conf, t: new Date() });
  if (gestureHistory.length > 6) gestureHistory.pop();
  const list = document.getElementById('history-list');
  if (!list) return;
  list.innerHTML = gestureHistory.map(h => {
    const t = h.t.toLocaleTimeString('en', { hour12: false });
    return `<div class="h-item">
      <span class="h-gesture">${h.g.replace(/_/g,' ')}</span>
      <span>(${Math.round(h.c*100)}%)</span>
      <span class="h-time">${t}</span>
    </div>`;
  }).join('');
}

function updateKeyboard(newRow, newCol) {
  if (newRow === row && newCol === col) return;
  document.getElementById('row-' + row)?.classList.remove('row-on');
  if (col >= 0) document.getElementById('key-' + row + '-' + col)?.classList.remove('col-on');
  row = newRow; col = newCol;
  document.getElementById('row-' + row)?.classList.add('row-on');
  if (col >= 0) document.getElementById('key-' + row + '-' + col)?.classList.add('col-on');

  const rowNum = document.getElementById('row-num');
  const colNum = document.getElementById('col-num');
  if (rowNum) rowNum.textContent = row + 1;
  if (colNum) colNum.textContent = col >= 0 ? col + 1 : '—';
  buildMiniGrid(row);
}

function buildMiniGrid(activeRow) {
  const mini = document.getElementById('scan-mini');
  if (!mini) return;
  const nRows = document.querySelectorAll('.krow').length || 6;
  mini.innerHTML = Array.from({ length: nRows }, (_, i) =>
    `<div class="sm-block${i === activeRow ? ' on' : ''}"></div>`
  ).join('');
}

// ════════════════════════════════════════════════════════════
// GESTURE + KEY ACTIONS
// ════════════════════════════════════════════════════════════

function sendGesture(g) {
  socket.emit('manual_gesture', { gesture: g });
  toast('👁️ ' + g.replace(/_/g, ' '));
}

function pressKey(key) {
  fetch('/api/keyboard/select', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ key })
  }).then(r => r.json()).then(data => {
    setTyped(data.text);
    // Flash the pressed key
    document.querySelectorAll(`[onclick="pressKey('${key}')"]`).forEach(btn => {
      btn.classList.add('flash');
      setTimeout(() => btn.classList.remove('flash'), 450);
    });
  });
}

function clearText() {
  fetch('/api/text/clear', { method: 'POST' });
}

// ════════════════════════════════════════════════════════════
// TEXT TO SPEECH
// ════════════════════════════════════════════════════════════

function speakText() {
  const text = document.getElementById('typed')?.textContent?.trim();
  if (!text) { toast('Nothing to speak yet!'); return; }
  speakBrowser(text);
}

function speakBrowser(text) {
  if (!text?.trim()) return;
  window.speechSynthesis.cancel();
  const utt = new SpeechSynthesisUtterance(text);
  utt.rate  = parseFloat(document.getElementById('tts-rate')?.value  || '1');
  utt.pitch = parseFloat(document.getElementById('tts-pitch')?.value || '1');
  utt.lang = 'en-US';
  window.speechSynthesis.speak(utt);
  toast('🔊 Speaking…');
}

// ════════════════════════════════════════════════════════════
// HELP
// ════════════════════════════════════════════════════════════

function openHelp() {
  toast('💡 SPACE=blink · ←→=gaze · D=double · L=speak · S=speak text');
}

// ════════════════════════════════════════════════════════════
// TOAST
// ════════════════════════════════════════════════════════════

function toast(msg) {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 3000);
}

// ════════════════════════════════════════════════════════════
// KEYBOARD SHORTCUTS
// ════════════════════════════════════════════════════════════

document.addEventListener('keydown', e => {
  // Don't trigger when wizard is open
  if (document.getElementById('wizard').style.display !== 'none') return;
  switch (e.key) {
    case ' ':          e.preventDefault(); sendGesture('single_blink'); break;
    case 'ArrowLeft':  sendGesture('gaze_left'); break;
    case 'ArrowRight': sendGesture('gaze_right'); break;
    case 'd': case 'D': sendGesture('double_blink'); break;
    case 'l': case 'L': sendGesture('long_blink'); break;
    case 's': case 'S': speakText(); break;
    case 'Escape':     closeWizard(); break;
  }
});

// ════════════════════════════════════════════════════════════
// INIT
// ════════════════════════════════════════════════════════════

window.addEventListener('DOMContentLoaded', () => {
  buildMiniGrid(0);

  // Check if model already trained — if yes, skip wizard option
  fetch('/api/status').then(r => r.json()).then(data => {
    setBadge('camera-status', data.camera_ok);
    setBadge('model-status', data.model_loaded);
    if (data.model_loaded) {
      // Already trained — show a skip hint
      const skipBtn = document.querySelector('.skip-btn');
      if (skipBtn) skipBtn.textContent = '✅ Model already trained — skip to app';
    }
  });

  // Camera feed check — detect when image loads
  const wizCam = document.getElementById('wiz-cam-preview');
  if (wizCam) {
    wizCam.addEventListener('load', () => updateCamCheck(true));
    wizCam.addEventListener('error', () => updateCamCheck(false));
    // If MJPEG stream, it fires load when first frame arrives
    setTimeout(() => {
      if (wizCam.naturalWidth > 0) updateCamCheck(true);
    }, 2000);
  }
});

// ════════════════════════════════════════════════════════════
// PREDICTIVE TEXT & CAREGIVER ALERTS
// ════════════════════════════════════════════════════════════

function fetchPredictions() {
  fetch('/api/predict_words')
    .then(r => r.json())
    .then(data => {
      const bar = document.getElementById('predict-bar');
      if (!bar) return;
      bar.innerHTML = data.predictions.map(word => 
        `<button class="predict-btn" onclick="appendPredictedWord('${word}')">${word}</button>`
      ).join('');
    });
}

function appendPredictedWord(word) {
  fetch('/api/text/append', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ word: word })
  });
  // Flash the button
  event.target.style.background = 'var(--green)';
  setTimeout(() => event.target.style.background = '', 300);
}

// Hook text updates to fetch new predictions
let lastTypedText = null;
const originalSetTyped = setTyped;
setTyped = function(text) {
  originalSetTyped(text);
  if (text !== lastTypedText) {
    lastTypedText = text;
    fetchPredictions();
  }
};
// Fetch initial predictions
fetchPredictions();

function triggerAlert() {
  fetch('/api/alert', { method: 'POST' });
}

socket.on('caregiver_alert', data => {
  const overlay = document.getElementById('alert-overlay');
  if (overlay) overlay.style.display = 'flex';
  
  // Speak the alert
  window.speechSynthesis.cancel();
  const utt = new SpeechSynthesisUtterance("Emergency! Caregiver assistance needed immediately.");
  utt.rate = 1.2; utt.pitch = 1.5; utt.volume = 1.0;
  window.speechSynthesis.speak(utt);
});

function dismissAlert() {
  const overlay = document.getElementById('alert-overlay');
  if (overlay) overlay.style.display = 'none';
  window.speechSynthesis.cancel();
}
