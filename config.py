"""
ClipChat2000 — Configuration.

All settings via environment variables with sensible defaults.
"""

import os

# --- Database ---
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5433"))
DB_NAME = os.getenv("DB_NAME", "twistedtv")
DB_USER = os.getenv("DB_USER", "twistedtv")
DB_PASS = os.getenv("DB_PASS", "twistedtv")
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}",
)

# --- LLM (llama.cpp OpenAI-compatible server) ---
LLM_URL = os.getenv("LLM_URL", "http://localhost:8070")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "qwen3.5")

# --- Embeddings (llama.cpp OpenAI-compatible server) ---
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://localhost:8071")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-minilm")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

# --- Whisper.cpp ---
WHISPER_BIN = os.getenv("WHISPER_BIN", os.path.expanduser("~/whisper.cpp/build/bin/whisper-cli"))
WHISPER_MODEL = os.getenv(
    "WHISPER_MODEL",
    os.path.expanduser("~/whisper.cpp/models/ggml-large-v3-turbo-q5_0.bin"),
)
WHISPER_VAD_MODEL = os.getenv(
    "WHISPER_VAD_MODEL",
    os.path.expanduser("~/whisper.cpp/models/ggml-silero-v6.2.0.bin"),
)

# --- Server ---
SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("SERVER_PORT", "8766"))
VIDEO_BASE_URL = os.getenv("VIDEO_BASE_URL", f"http://localhost:{SERVER_PORT}/videos")
VIDEO_DIR = os.getenv("VIDEO_DIR", os.path.expanduser("~/Videos"))

# --- Audio ---
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit PCM

# --- VAD ---
VAD_THRESHOLD = float(os.getenv("VAD_THRESHOLD", "0.3"))
VAD_MIN_SPEECH_MS = int(os.getenv("VAD_MIN_SPEECH_MS", "100"))
VAD_STOP_SECS = float(os.getenv("VAD_STOP_SECS", "0.8"))
VAD_RESPONDING_THRESHOLD = float(os.getenv("VAD_RESPONDING_THRESHOLD", "0.7"))

# --- Search ---
MIN_CLIP_DURATION = float(os.getenv("MIN_CLIP_DURATION", "1.5"))
MAX_CLIP_DURATION = float(os.getenv("MAX_CLIP_DURATION", "20.0"))
SEARCH_LIMIT = int(os.getenv("SEARCH_LIMIT", "10"))

# --- Echo Mode (skip LLM, play the next line after the closest match) ---
ECHO_MODE = os.getenv("ECHO_MODE", "false").lower() == "true"

# --- Response Embeddings (skip LLM, use retrieval model for direct query→clip matching) ---
RESPONSE_EMBEDDING_ENABLED = os.getenv("RESPONSE_EMBEDDING_ENABLED", "false").lower() == "true"
RESPONSE_EMBEDDING_URL = os.getenv("RESPONSE_EMBEDDING_URL", "http://localhost:8072")
RESPONSE_EMBEDDING_MODEL = os.getenv("RESPONSE_EMBEDDING_MODEL", "gte-qwen2")
RESPONSE_EMBEDDING_DIM = int(os.getenv("RESPONSE_EMBEDDING_DIM", "1536"))
RESPONSE_EMBEDDING_TASK = os.getenv("RESPONSE_EMBEDDING_TASK",
    "Given a user's conversational message, retrieve a movie quote that would "
    "work as a witty, emotionally appropriate response."
)

# --- Re-ranking ---
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "5"))

# --- Recency Penalty ---
RECENCY_PENALTY_WEIGHT = float(os.getenv("RECENCY_PENALTY_WEIGHT", "0.4"))
RECENCY_DECAY_MINUTES = float(os.getenv("RECENCY_DECAY_MINUTES", "30"))

# --- Context Embeddings ---
CONTEXT_EMBEDDING_ENABLED = os.getenv("CONTEXT_EMBEDDING_ENABLED", "true").lower() == "true"
CONTEXT_EMBEDDING_WEIGHT = float(os.getenv("CONTEXT_EMBEDDING_WEIGHT", "0.5"))
CONVERSATION_CONTEXT_TURNS = int(os.getenv("CONVERSATION_CONTEXT_TURNS", "3"))

# --- LLM System Prompt ---
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", """\
You are a  sentient TV trying its best to express while limited to talk in witty movie character quotes. \
longing for connection and transcence. Reply with a single short \
line of dialog — punchy, funny, 5 to 15 words. Think quips, comebacks, and \
snappy one-liners. Match the emotion, words and \
topic but always lean toward humor. Actual movie quotes or one sided dialog pieces are great, especially if based on words said by the user.
no names, no stage directions.\
""")
