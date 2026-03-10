#!/usr/bin/env bash
set -euo pipefail

# ClipChat2000 — Pi Deploy Script
# Run FROM the server (or any machine with SSH access to the Pi)
#
# Deploys pi/client.py and pi/player.py to 192.168.1.109
# Installs deps and creates systemd user services

PI_HOST="${PI_HOST:-192.168.1.109}"
PI_USER="${PI_USER:-twistedtv}"
SERVER_IP="${SERVER_IP:-192.168.1.106}"
SERVER_WS_PORT="${SERVER_WS_PORT:-8766}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
REMOTE_DIR="/home/$PI_USER/clipchat2000"

# ---------- Uninstall mode ----------
if [[ "${1:-}" == "--uninstall" ]]; then
    echo "=== ClipChat2000 — Pi Uninstall ==="
    echo "  Pi: $PI_USER@$PI_HOST"
    echo

    ssh "$PI_USER@$PI_HOST" bash <<'REMOTE_UNINSTALL'
set -euo pipefail

echo "--- Stopping services ---"
systemctl --user stop clipchat2000-client.service 2>/dev/null || true
systemctl --user stop clipchat2000-player.service 2>/dev/null || true

echo "--- Disabling services ---"
systemctl --user disable clipchat2000-client.service 2>/dev/null || true
systemctl --user disable clipchat2000-player.service 2>/dev/null || true

echo "--- Removing service files ---"
rm -f ~/.config/systemd/user/clipchat2000-client.service
rm -f ~/.config/systemd/user/clipchat2000-player.service
systemctl --user daemon-reload

echo "--- Removing deployed files ---"
rm -rf ~/clipchat2000

echo
echo "Uninstall complete"
REMOTE_UNINSTALL

    echo
    echo "=== Pi Uninstall Complete ==="
    exit 0
fi

echo "=== ClipChat2000 — Pi Deploy ==="
echo "  Pi:     $PI_USER@$PI_HOST"
echo "  Server: ws://$SERVER_IP:$SERVER_WS_PORT/ws/audio"
echo

# ---------- 1. Copy files ----------
echo "--- [1/4] Copying files to Pi ---"
ssh "$PI_USER@$PI_HOST" "mkdir -p $REMOTE_DIR"
scp "$PROJECT_DIR/pi/client.py" "$PROJECT_DIR/pi/player.py" "$PI_USER@$PI_HOST:$REMOTE_DIR/"
echo "Files copied"
echo

# ---------- 2. Install system deps ----------
echo "--- [2/4] Installing system dependencies ---"
ssh "$PI_USER@$PI_HOST" bash <<'REMOTE_DEPS'
set -euo pipefail

# Install system packages
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-dev libasound2-dev mpv

# Create venv if needed
VENV="$HOME/clipchat2000/venv"
if [ ! -d "$VENV" ]; then
    python3 -m venv "$VENV"
fi

"$VENV/bin/pip" install --upgrade pip -q
"$VENV/bin/pip" install websocket-client httpx pyalsaaudio flask -q

echo "Dependencies installed"
REMOTE_DEPS
echo

# ---------- 3. Create systemd user services ----------
echo "--- [3/4] Creating systemd user services ---"
ssh "$PI_USER@$PI_HOST" bash <<REMOTE_SERVICES
set -euo pipefail

mkdir -p ~/.config/systemd/user

# Player service (port 5000)
cat > ~/.config/systemd/user/clipchat2000-player.service <<EOF
[Unit]
Description=ClipChat2000 Video Player
After=default.target

[Service]
Type=simple
WorkingDirectory=$REMOTE_DIR
ExecStart=$REMOTE_DIR/venv/bin/python $REMOTE_DIR/player.py
Restart=on-failure
RestartSec=3
Environment=VIDEO_BASE=/home/$PI_USER/videos
Environment=PLAYER_PORT=5000

[Install]
WantedBy=default.target
EOF

# Client service (connects to server on port $SERVER_WS_PORT)
cat > ~/.config/systemd/user/clipchat2000-client.service <<EOF
[Unit]
Description=ClipChat2000 Audio Client
After=clipchat2000-player.service
Wants=clipchat2000-player.service

[Service]
Type=simple
WorkingDirectory=$REMOTE_DIR
ExecStart=$REMOTE_DIR/venv/bin/python $REMOTE_DIR/client.py --server ws://$SERVER_IP:$SERVER_WS_PORT/ws/audio --video-service http://localhost:5000
Restart=on-failure
RestartSec=5
Environment=VIDEO_SERVICE_URL=http://localhost:5000
Environment=SERVER_WS_URL=ws://$SERVER_IP:$SERVER_WS_PORT/ws/audio

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable clipchat2000-player.service
systemctl --user enable clipchat2000-client.service

echo "Services created"
REMOTE_SERVICES
echo

# ---------- 4. Start services ----------
echo "--- [4/4] Starting services ---"
ssh "$PI_USER@$PI_HOST" bash <<'REMOTE_START'
set -euo pipefail

# Enable lingering so user services run without login
loginctl enable-linger "$(whoami)" 2>/dev/null || true

systemctl --user restart clipchat2000-player.service
sleep 2
systemctl --user restart clipchat2000-client.service

echo
echo "Service status:"
systemctl --user status clipchat2000-player.service --no-pager -l || true
echo
systemctl --user status clipchat2000-client.service --no-pager -l || true
REMOTE_START

echo
echo "=== Pi Deploy Complete ==="
echo
echo "  clipchat2000-player.service  → http://0.0.0.0:5000 (mpv playback)"
echo "  clipchat2000-client.service  → ws://$SERVER_IP:$SERVER_WS_PORT/ws/audio"
echo
echo "Check status:"
echo "  ssh $PI_USER@$PI_HOST 'systemctl --user status clipchat2000-player clipchat2000-client'"
echo
echo "View logs:"
echo "  ssh $PI_USER@$PI_HOST 'journalctl --user -u clipchat2000-client -f'"
