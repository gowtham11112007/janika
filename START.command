#!/bin/bash
# ╔══════════════════════════════════════════════════════════╗
# ║        EyeSpeak AI — One-Click Launcher                 ║
# ║  Just double-click this file or run it in Terminal      ║
# ╚══════════════════════════════════════════════════════════╝

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# ── Activate virtual environment ──────────────────────────────
source .venv/bin/activate

# ── Kill any old running instance on port 8080 ────────────────
echo "🔄 Stopping any old server..."
lsof -ti :8080 | xargs kill -9 2>/dev/null || true
sleep 1

# ── Start the web server in background ────────────────────────
echo "🚀 Starting EyeSpeak AI web server..."
MPLCONFIGDIR=/tmp python app.py &
SERVER_PID=$!

# ── Wait for server to be ready ───────────────────────────────
echo "⏳ Waiting for server to start..."
for i in $(seq 1 10); do
  if curl -s http://localhost:8080/ > /dev/null 2>&1; then
    break
  fi
  sleep 1
done

# ── Open in browser ───────────────────────────────────────────
echo "🌐 Opening http://localhost:8080 in your browser..."
open "http://localhost:8080"

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║  ✅ EyeSpeak AI is running!                  ║"
echo "║  👉 http://localhost:8080                    ║"
echo "║                                              ║"
echo "║  Press CTRL+C here to stop the server        ║"
echo "╚══════════════════════════════════════════════╝"

# ── Keep running until user presses CTRL+C ────────────────────
wait $SERVER_PID
