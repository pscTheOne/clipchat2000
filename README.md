# ClipChat2000

A sentient TV art installation that speaks only through old movie clips.

You talk to it, it talks back — but every reply is a real line from a film, matched by meaning, mood, and humor. Three colored subtitles show the conversation flow: what you said, what the AI wanted to say, and what the movie character actually said.

**Pipeline:** Mic → whisper.cpp STT → llama.cpp LLM → llama.cpp embeddings → pgvector search → LLM reranker → play matching clip via persistent mpv (with volume fade and subtitle overlay).

## Architecture

```
[Client]                                [Server]
  Mic ──PCM/WebSocket──→                  whisper.cpp STT (Vulkan GPU)
                                               ↓
                                          llama.cpp LLM (roleplay response)
                                               ↓
                                          llama.cpp Embeddings (direct + context)
                                               ↓
                                          pgvector search (cosine similarity)
                                               ↓
                                          llama.cpp LLM reranker (pick funniest)
                                               ↓
  mpv (persistent IPC) ←─play command─   video file URL + subtitle text
  + ASS subtitle overlay
    cyan   = what you said
    yellow = LLM response
    green  = clip dialog
```

## Quick Start

### Prerequisites

- **Python 3.12+**
- **Docker** (for PostgreSQL + pgvector and llama.cpp model servers)
- **[whisper.cpp](https://github.com/ggerganov/whisper.cpp)** — speech-to-text (build with Vulkan for GPU acceleration)
- **mpv** — media player
- **ffmpeg / ffprobe** — media processing (used during movie ingestion)
- **GGUF models** — downloaded to `~/models/` (see Models section)

### 1. Install System Dependencies

```bash
# Fedora / RHEL
sudo dnf install mpv ffmpeg python3-devel

# Ubuntu / Debian
sudo apt install mpv ffmpeg python3-dev

# Pi (additional)
sudo apt install python3-dev libasound2-dev   # for pyalsaaudio
```

### 2. Download Models

All models are GGUF format, stored in `~/models/`:

```bash
mkdir -p ~/models

# Chat + reranker LLM
# Download Qwen3.5-0.8B-Q8_0.gguf → ~/models/Qwen3.5-0.8B-GGUF/

# Dialog embeddings (384d)
# Download all-MiniLM-L6-v2.F16.gguf → ~/models/all-MiniLM-L6-v2-GGUF/

# Response embeddings (1536d, optional)
# Download gte-Qwen2-1.5B-instruct-Q8_0.gguf → ~/models/gte-Qwen2-1.5B-instruct-GGUF/
```

### 3. Build whisper.cpp

```bash
git clone https://github.com/ggerganov/whisper.cpp.git ~/whisper.cpp
cd ~/whisper.cpp
cmake -B build -DGGML_VULKAN=ON    # or -DGGML_CUDA=ON for NVIDIA
cmake --build build -j

# Download models
./models/download-ggml-model.sh large-v3-turbo-q5_0
```

### 4. Python Environment

```bash
cd clipchat2000
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> On a desktop-only setup (no Pi), you can skip `flask` and `pyalsaaudio` — they're only needed on the Pi.

### 5. Start Services (Docker)

```bash
docker compose up -d   # PostgreSQL + pgvector + llama.cpp model servers
```

This starts:
- **PostgreSQL + pgvector** on port 5433
- **Qwen3.5-0.8B** LLM server on port 8070 (chat + reranking)
- **all-MiniLM-L6-v2** embedding server on port 8071 (384d dialog embeddings)
- **gte-Qwen2-1.5B-instruct** response embedding server on port 8072 (1536d, optional)

By default, containers use the `rocm` profile (AMD GPU). Other profiles:

```bash
docker compose --profile cuda up -d     # NVIDIA GPU (uses official llama.cpp CUDA image)
docker compose --profile vulkan up -d   # Vulkan fallback (any GPU vendor)
```

### 6. Ingest Movies

```bash
source venv/bin/activate
python ingest.py ~/Videos/    # transcribe + embed all movies in directory
```

### 7. Start mpv (persistent player)

Local (desktop):
```bash
mpv --idle --fullscreen --force-window=immediate --no-osc \
    --input-ipc-server=/tmp/clipchat2000-mpv.sock
```

Pi (HDMI output):
```bash
mpv --idle --fullscreen --force-window=immediate --no-osc \
    --drm-device=/dev/dri/card1 \
    --audio-device=alsa/hdmi:CARD=vc4hdmi0,DEV=0 \
    --input-ipc-server=/tmp/clipchat2000-mpv.sock
```

### 8. Start the Server

```bash
source venv/bin/activate
python server.py
```

The server runs on port 8766 by default. It also serves the debug dashboard at `http://localhost:8766/` and video files at `/videos/`.

### 9. Start a Client

**Local client** (desktop with mic + mpv on same machine as server):
```bash
python local_client.py
```

**Pi client** (Raspberry Pi with ALSA mic, separate from server):
```bash
# On the Pi — start the player service first:
python pi/player.py

# Then the WebSocket client:
python pi/client.py --server ws://SERVER_IP:8766/ws/audio
```

## Pipeline Modes

ClipChat2000 supports three pipeline modes, toggled via environment variables:

| Mode | Pipeline | Latency | Config |
|------|----------|---------|--------|
| **Normal** (default) | STT → LLM → embed → search → rerank → play | ~2-3s | Default |
| **Response Embedding** | STT → gte-Qwen2 embed → search → play | ~17ms | `RESPONSE_EMBEDDING_ENABLED=true` |
| **Echo** | STT → embed user speech → find match → play next clip | ~50ms | `ECHO_MODE=true` |

**Normal mode** generates an ideal response with the LLM, embeds it, searches for matching clips, and reranks with a second LLM pass.

**Response embedding mode** skips the LLM entirely. It uses gte-Qwen2-1.5B-instruct (a retrieval model with instruction-following) to directly embed the user's speech as a query and find matching clips in 1536d vector space. See `docs/plan-skip-llm-response-embeddings.md` for the design.

**Echo mode** embeds the user's speech, finds the most similar clip, and plays the *next* clip in that film — like the TV is continuing someone else's conversation.

## Local Client Options

```
python local_client.py [OPTIONS]

  --server URL          WebSocket server URL (default: ws://localhost:8766/ws/audio)
  --mpv-socket PATH     mpv IPC socket path (default: /tmp/clipchat2000-mpv.sock)
  --audio-device N      Audio input device index (integer)
  --list-devices        List available audio devices and exit
```

## Pi Client Options

```
python pi/client.py [OPTIONS]

  --server URL          WebSocket server URL (default: $SERVER_WS_URL or ws://192.168.1.106:8766/ws/audio)
  --audio-device NAME   ALSA audio device name (auto-detects USB mic if not set)
  --video-service URL   Player HTTP service (default: $VIDEO_SERVICE_URL or http://localhost:5000)
```

## Features

- **Persistent mpv** — single mpv process stays running, clips load via JSON IPC socket. No startup delay between clips, enables caching and smooth transitions.
- **Volume fade** — audio fades out over 2 seconds after dialog ends, video keeps playing silently until the next clip.
- **Loudness normalization** — `af=loudnorm` keeps all clips at consistent volume.
- **3-line subtitle overlay** — ASS subtitles show user speech (cyan, top), LLM response (yellow, bottom), and clip dialog (green, bottom-left).
- **Context embeddings** — search considers the last 3 conversation turns, so responses flow naturally in context.
- **LLM reranker** — after vector search returns candidates, a second LLM pass picks the funniest, most tonally appropriate clip.
- **Recency penalty** — recently played clips rank lower, avoiding repetition over a configurable decay window.
- **VAD with feedback suppression** — voice activity detection threshold increases during playback to avoid the TV triggering itself.
- **Live dashboard** — real-time WebSocket dashboard at the server root showing state, pipeline timing, match scores, conversation log, and database stats.

## Models

All inference runs locally via [llama.cpp](https://github.com/ggml-org/llama.cpp) servers (OpenAI-compatible API). No cloud dependencies, no NVIDIA required.

| Purpose | Model | Format | Dim | Port |
|---------|-------|--------|-----|------|
| Chat + reranker | Qwen3.5-0.8B | Q8_0 GGUF | — | 8070 |
| Dialog embeddings | all-MiniLM-L6-v2 | F16 GGUF | 384 | 8071 |
| Response embeddings | gte-Qwen2-1.5B-instruct | Q8_0 GGUF | 1536 | 8072 |
| Speech-to-text | whisper large-v3-turbo | Q5_0 | — | subprocess |

The docker-compose file runs each model in its own llama-server container with GPU offloading. Two profiles are available:

- **`rocm`** (default) — AMD ROCm GPU acceleration (Strix Halo / gfx1151)
- **`cuda`** — NVIDIA CUDA GPU acceleration (official llama.cpp CUDA image)
- **`vulkan`** — Vulkan fallback (works on any GPU vendor)

## Environment Variables

All settings via environment variables with sensible defaults. See `config.py` for the full list.

### Server / Pipeline

| Variable | Default | Description |
|----------|---------|-------------|
| `SERVER_HOST` | `0.0.0.0` | Server bind address |
| `SERVER_PORT` | `8766` | WebSocket + HTTP server port |
| `VIDEO_DIR` | `~/Videos` | Directory containing video files |
| `VIDEO_BASE_URL` | `http://localhost:8766/videos` | Base URL for video streaming |

### Database

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql://twistedtv:twistedtv@localhost:5433/twistedtv` | Full connection URL |
| `DB_HOST` | `localhost` | PostgreSQL host |
| `DB_PORT` | `5433` | PostgreSQL port |
| `DB_NAME` / `DB_USER` / `DB_PASS` | `twistedtv` | Database credentials |

### Models

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_URL` | `http://localhost:8070` | llama.cpp LLM server URL |
| `LLM_MODEL` | `qwen3.5` | Chat model name |
| `RERANK_MODEL` | `qwen3.5` | Reranker model name |
| `EMBEDDING_URL` | `http://localhost:8071` | llama.cpp embedding server URL |
| `EMBEDDING_MODEL` | `all-minilm` | Embedding model name |
| `EMBEDDING_DIM` | `384` | Embedding vector dimension |
| `RESPONSE_EMBEDDING_URL` | `http://localhost:8072` | Response embedding server URL |
| `RESPONSE_EMBEDDING_MODEL` | `gte-qwen2` | Response embedding model name |
| `RESPONSE_EMBEDDING_DIM` | `1536` | Response embedding dimension |
| `RESPONSE_EMBEDDING_ENABLED` | `false` | Enable response embedding mode (skip LLM) |
| `WHISPER_BIN` | `~/whisper.cpp/build/bin/whisper-cli` | whisper.cpp binary path |
| `WHISPER_MODEL` | `~/whisper.cpp/models/ggml-large-v3-turbo-q5_0.bin` | Whisper model path |

### Search & Ranking

| Variable | Default | Description |
|----------|---------|-------------|
| `MIN_CLIP_DURATION` | `1.5` | Minimum clip length (seconds) |
| `MAX_CLIP_DURATION` | `20.0` | Maximum clip length (seconds) |
| `SEARCH_LIMIT` | `10` | Number of search results |
| `RERANK_ENABLED` | `true` | Enable LLM reranking |
| `RERANK_CANDIDATES` | `5` | Candidates passed to reranker |
| `RECENCY_PENALTY_WEIGHT` | `0.4` | How much to penalize recent clips |
| `RECENCY_DECAY_MINUTES` | `30` | Time until recency penalty fades |
| `CONTEXT_EMBEDDING_ENABLED` | `true` | Use conversation context for search |
| `CONTEXT_EMBEDDING_WEIGHT` | `0.5` | Weight of context vs direct embedding |
| `CONVERSATION_CONTEXT_TURNS` | `3` | How many past turns to consider |
| `ECHO_MODE` | `false` | Echo mode (play next clip after match) |

### VAD

| Variable | Default | Description |
|----------|---------|-------------|
| `VAD_THRESHOLD` | `0.3` | Speech detection sensitivity |
| `VAD_MIN_SPEECH_MS` | `100` | Minimum speech duration (ms) |
| `VAD_STOP_SECS` | `0.8` | Silence before speech is considered ended |
| `VAD_RESPONDING_THRESHOLD` | `0.7` | Higher threshold during playback (feedback suppression) |

### Pi Player

| Variable | Default | Description |
|----------|---------|-------------|
| `MPV_SOCKET` | `/tmp/clipchat2000-mpv.sock` | mpv IPC socket path |
| `VIDEO_BASE` | `/home/twistedtv/videos` | Local video directory (Pi) |
| `PLAYER_PORT` | `5000` | Player HTTP service port |

### Pi Client

| Variable | Default | Description |
|----------|---------|-------------|
| `SERVER_WS_URL` | `ws://192.168.1.106:8766/ws/audio` | Server WebSocket URL |
| `VIDEO_SERVICE_URL` | `http://localhost:5000` | Local player service URL |
| `AUDIO_DEVICE` | *(auto-detect)* | ALSA capture device name |

## Files

| File | Purpose |
|------|---------|
| `server.py` | Main server: WebSocket audio input, VAD, pipeline orchestration, dashboard |
| `local_client.py` | Desktop client: sounddevice mic capture + mpv IPC control |
| `config.py` | All configuration and environment variable defaults |
| `llm.py` | llama.cpp OpenAI-compatible API client (chat, embeddings, reranker) |
| `search.py` | pgvector nearest-neighbor search with context + recency |
| `stt.py` | whisper.cpp subprocess wrapper |
| `vad.py` | Silero VAD (voice activity detection) |
| `state_machine.py` | Conversation flow state machine |
| `ingest.py` | Movie ingestion: transcribe + embed → database |
| `schema.sql` | PostgreSQL + pgvector schema |
| `docker-compose.yml` | PostgreSQL + pgvector + llama.cpp model servers |
| `dbquery.py` | Interactive database query / debug tool |
| `dashboard/index.html` | Live debug dashboard (served by server) |
| `pi/client.py` | Pi client: ALSA mic → WebSocket, forwards play commands |
| `pi/player.py` | Pi player: Flask HTTP service controlling mpv via IPC |

## API Endpoints

### Server

| Endpoint | Description |
|----------|-------------|
| `WS /ws/audio` | Audio streaming + play commands |
| `WS /ws/dashboard` | Real-time dashboard feed |
| `GET /health` | Server status, uptime, client count |
| `GET /api/stats` | Clip database statistics |
| `GET /videos/{file}` | Static video file serving |

### Pi Player

| Endpoint | Description |
|----------|-------------|
| `POST /play` | Play a clip (video_path, start, end, transcript, subtitle, llm_response) |
| `POST /stop` | Stop current playback |
| `GET /health` | Player + mpv connection status |
| `GET /status` | Current playback state |
