"""Tests for config.py — default values and types."""

import config


def test_database_url_format():
    assert config.DATABASE_URL.startswith("postgresql://")
    assert "5433" in config.DATABASE_URL


def test_llm_url_default():
    assert config.LLM_URL == "http://localhost:8070"


def test_embedding_url_default():
    assert config.EMBEDDING_URL == "http://localhost:8071"


def test_response_embedding_url_default():
    assert config.RESPONSE_EMBEDDING_URL == "http://localhost:8072"


def test_embedding_dimensions():
    assert config.EMBEDDING_DIM == 384
    assert config.RESPONSE_EMBEDDING_DIM == 1536


def test_sample_rate():
    assert config.SAMPLE_RATE == 16000
    assert config.CHANNELS == 1
    assert config.SAMPLE_WIDTH == 2


def test_vad_defaults():
    assert 0 < config.VAD_THRESHOLD < 1
    assert config.VAD_RESPONDING_THRESHOLD > config.VAD_THRESHOLD


def test_search_defaults():
    assert config.MIN_CLIP_DURATION > 0
    assert config.MAX_CLIP_DURATION > config.MIN_CLIP_DURATION
    assert config.SEARCH_LIMIT > 0


def test_recency_defaults():
    assert 0 <= config.RECENCY_PENALTY_WEIGHT <= 1
    assert config.RECENCY_DECAY_MINUTES > 0


def test_context_defaults():
    assert isinstance(config.CONTEXT_EMBEDDING_ENABLED, bool)
    assert 0 <= config.CONTEXT_EMBEDDING_WEIGHT <= 1
    assert config.CONVERSATION_CONTEXT_TURNS > 0


def test_modes_default_off():
    assert config.ECHO_MODE is False
    assert config.RESPONSE_EMBEDDING_ENABLED is False


def test_system_prompt_is_nonempty():
    assert len(config.SYSTEM_PROMPT) > 20
