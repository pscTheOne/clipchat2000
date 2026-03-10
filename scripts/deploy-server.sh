#!/usr/bin/env bash
set -euo pipefail

# ClipChat2000 — Server Deploy Script
# Deploys to 192.168.1.106 (the server)
#
# Installs/starts: Docker PostgreSQL (port 5433), llama.cpp model servers,
#                  whisper.cpp, Python venv, and the ClipChat2000 server
#                  (port 8766) + video file server (port 9001)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# ---------- Uninstall mode ----------
if [[ "${1:-}" == "--uninstall" ]]; then
    echo "=== ClipChat2000 — Server Uninstall ==="
    echo

    echo "--- Stopping services ---"
    sudo systemctl stop clipchat2000-server.service 2>/dev/null || true
    sudo systemctl stop clipchat2000-video-server.service 2>/dev/null || true

    echo "--- Disabling services ---"
    sudo systemctl disable clipchat2000-server.service 2>/dev/null || true
    sudo systemctl disable clipchat2000-video-server.service 2>/dev/null || true

    echo "--- Removing service files ---"
    sudo rm -f /etc/systemd/system/clipchat2000-server.service
    sudo rm -f /etc/systemd/system/clipchat2000-video-server.service
    sudo systemctl daemon-reload

    echo "--- Stopping Docker container ---"
    docker compose -f "$PROJECT_DIR/docker-compose.yml" down 2>/dev/null || true

    echo
    echo "=== Server Uninstall Complete ==="
    echo
    echo "Note: whisper.cpp and the Python venv were left in place."
    echo "Remove manually if desired:"
    echo "  rm -rf $PROJECT_DIR/venv"
    echo "  rm -rf ~/whisper.cpp"
    exit 0
fi

echo "=== ClipChat2000 — Server Deploy ==="
echo "  PostgreSQL:  port 5433"
echo "  Server WS:   port 8766"
echo "  Video files:  port 9001"
echo

# ---------- 1. Docker PostgreSQL + pgvector ----------
echo "--- [1/5] PostgreSQL (Docker, port 5433) ---"
if docker ps --format '{{.Names}}' | grep -q clipchat2000-postgres; then
    echo "clipchat2000-postgres already running"
else
    cd "$PROJECT_DIR"
    docker compose up -d
    echo "Waiting for PostgreSQL to be healthy..."
    for i in $(seq 1 30); do
        if docker exec clipchat2000-postgres pg_isready -U twistedtv -d twistedtv &>/dev/null; then
            echo "PostgreSQL ready"
            break
        fi
        sleep 1
    done
fi
echo

# ---------- 2. llama.cpp Model Servers (Docker) ----------
echo "--- [2/5] llama.cpp model servers ---"
echo "Model servers are started via docker compose (see step 1)."
echo "Ensure GGUF models are in ~/models/:"
echo "  ~/models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf"
echo "  ~/models/all-MiniLM-L6-v2-GGUF/all-MiniLM-L6-v2.F16.gguf"
echo "  ~/models/gte-Qwen2-1.5B-instruct-GGUF/gte-Qwen2-1.5B-instruct-Q8_0.gguf"
echo

# ---------- 3. whisper.cpp ----------
echo "--- [3/5] whisper.cpp (Vulkan) ---"
WHISPER_DIR="$HOME/whisper.cpp"

if [ -f "$WHISPER_DIR/build/bin/whisper-cli" ]; then
    echo "whisper.cpp already built"
else
    echo "Installing build deps..."
    sudo dnf install -y vulkan-headers vulkan-loader-devel glslc cmake gcc-c++ git

    [ -d "$WHISPER_DIR" ] || git clone https://github.com/ggerganov/whisper.cpp.git "$WHISPER_DIR"
    cd "$WHISPER_DIR"
    cmake -B build -DGGML_VULKAN=ON
    cmake --build build --config Release -j"$(nproc)"
    cd "$PROJECT_DIR"
fi

MODEL_PATH="$WHISPER_DIR/models/ggml-large-v3-turbo-q5_0.bin"
if [ ! -f "$MODEL_PATH" ]; then
    echo "Downloading whisper model..."
    cd "$WHISPER_DIR"
    bash models/download-ggml-model.sh large-v3-turbo-q5_0
    cd "$PROJECT_DIR"
fi
echo "whisper.cpp ready"
echo

# ---------- 4. Python venv ----------
echo "--- [4/5] Python venv ---"
VENV_DIR="$PROJECT_DIR/venv"
if [ ! -d "$VENV_DIR" ]; then
    python3.12 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install --upgrade pip -q
"$VENV_DIR/bin/pip" install -r "$PROJECT_DIR/requirements.txt" -q
echo "Python deps installed"
echo

# ---------- 5. Systemd services ----------
echo "--- [5/5] Systemd services ---"

# ClipChat2000 server (port 8766)
sudo tee /etc/systemd/system/clipchat2000-server.service > /dev/null <<EOF
[Unit]
Description=ClipChat2000 Server
After=network.target docker.service
Wants=docker.service

[Service]
Type=simple
User=$USER
WorkingDirectory=$PROJECT_DIR
ExecStart=/bin/bash -c '$VENV_DIR/bin/python $PROJECT_DIR/server.py'
Restart=on-failure
RestartSec=5
Environment=DB_PORT=5433
Environment=SERVER_PORT=8766
Environment=VIDEO_BASE_URL=http://192.168.1.106:9001

[Install]
WantedBy=multi-user.target
EOF

# Video file server (port 9001) — serves data/videos/ over HTTP
sudo tee /etc/systemd/system/clipchat2000-video-server.service > /dev/null <<EOF
[Unit]
Description=ClipChat2000 Video Server
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$PROJECT_DIR
ExecStart=/bin/bash -c '$VENV_DIR/bin/python -m http.server 9001 --directory $PROJECT_DIR/../data/videos'
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now clipchat2000-server.service
sudo systemctl enable --now clipchat2000-video-server.service

echo
echo "=== Server Deploy Complete ==="
echo
echo "  clipchat2000-server.service        → ws://0.0.0.0:8766/ws/audio"
echo "  clipchat2000-video-server.service  → http://0.0.0.0:9001 (video files)"
echo "  clipchat2000-postgres (Docker)     → localhost:5433"
echo "  llama-rocm (LLM)                → localhost:8070"
echo "  embed-rocm (embeddings)         → localhost:8071"
echo "  response-embed-rocm             → localhost:8072"
echo
echo "Check status:"
echo "  systemctl status clipchat2000-server clipchat2000-video-server"
echo "  docker ps -f name=clipchat2000-postgres"
echo
echo "Ingest movies:"
echo "  $VENV_DIR/bin/python $PROJECT_DIR/ingest.py $PROJECT_DIR/../data/videos/"
