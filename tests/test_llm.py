"""Tests for llm.py — prompt construction and response parsing."""

import json
from unittest.mock import patch, MagicMock

import httpx

from llm import rerank_clips, embed, response_embed_query


# --- rerank_clips ---

def _mock_rerank_response(best: int):
    """Create a mock httpx response for reranking."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [
            {"message": {"content": json.dumps({"best": best})}}
        ]
    }
    return mock_resp


def test_rerank_returns_correct_index():
    candidates = [
        {"text": "First clip"},
        {"text": "Second clip"},
        {"text": "Third clip"},
    ]

    with patch("llm._llm_client") as mock_client:
        mock_client.post.return_value = _mock_rerank_response(2)
        result = rerank_clips("hello", "hi there", candidates)

    assert result == 1  # 0-based index of "best": 2


def test_rerank_fallback_on_error():
    candidates = [
        {"text": "First clip"},
        {"text": "Second clip"},
    ]

    with patch("llm._llm_client") as mock_client:
        mock_client.post.side_effect = httpx.ConnectError("connection refused")
        result = rerank_clips("hello", "hi there", candidates)

    assert result == 0  # Falls back to top-1


def test_rerank_fallback_on_out_of_range():
    candidates = [
        {"text": "First clip"},
        {"text": "Second clip"},
    ]

    with patch("llm._llm_client") as mock_client:
        mock_client.post.return_value = _mock_rerank_response(99)
        result = rerank_clips("hello", "hi there", candidates)

    assert result == 0  # Falls back to top-1


def test_rerank_fallback_on_bad_json():
    candidates = [{"text": "Clip"}]

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "not json at all"}}]
    }

    with patch("llm._llm_client") as mock_client:
        mock_client.post.return_value = mock_resp
        result = rerank_clips("hello", "hi there", candidates)

    assert result == 0


# --- embed ---

def test_embed_single_string():
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]
    }

    with patch("llm._embed_client") as mock_client:
        mock_client.post.return_value = mock_resp
        result = embed("hello")

    assert len(result) == 1
    assert result[0] == [0.1, 0.2, 0.3]


def test_embed_multiple_strings():
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "data": [
            {"index": 1, "embedding": [0.4, 0.5, 0.6]},
            {"index": 0, "embedding": [0.1, 0.2, 0.3]},
        ]
    }

    with patch("llm._embed_client") as mock_client:
        mock_client.post.return_value = mock_resp
        result = embed(["first", "second"])

    # Should be sorted by index
    assert result[0] == [0.1, 0.2, 0.3]
    assert result[1] == [0.4, 0.5, 0.6]


# --- response_embed_query ---

def test_response_embed_query_adds_instruction():
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "data": [{"index": 0, "embedding": [0.1, 0.2]}]
    }

    with patch("llm._response_embed_client") as mock_client:
        mock_client.post.return_value = mock_resp
        result = response_embed_query("hello")

    # Verify the instruction prefix was added
    call_args = mock_client.post.call_args
    input_text = call_args[1]["json"]["input"][0] if "json" in call_args[1] else call_args[0][1]["input"][0]
    assert input_text.startswith("Instruct: ")
    assert "Query: hello" in input_text
