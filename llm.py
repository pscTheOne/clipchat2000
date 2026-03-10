"""
ClipChat2000 — LLM & Embedding client.

All inference via llama.cpp OpenAI-compatible API (GPU-accelerated).
Chat/rerank on LLM_URL, embeddings on EMBEDDING_URL.
"""

import json
import logging

import httpx

from config import (
    LLM_URL, EMBEDDING_URL, LLM_MODEL, RERANK_MODEL, EMBEDDING_MODEL, SYSTEM_PROMPT,
    RESPONSE_EMBEDDING_URL, RESPONSE_EMBEDDING_MODEL, RESPONSE_EMBEDDING_TASK,
)

logger = logging.getLogger(__name__)

_llm_client = httpx.Client(base_url=LLM_URL, timeout=60.0)
_embed_client = httpx.Client(base_url=EMBEDDING_URL, timeout=60.0)
_response_embed_client = httpx.Client(base_url=RESPONSE_EMBEDDING_URL, timeout=120.0)


def chat(
    user_message: str,
    history: list[dict],
    system_prompt: str | None = None,
) -> str:
    """
    Send a chat message to the LLM and get a roleplay response.

    Args:
        user_message: What the user said (transcribed speech).
        history: Conversation history as list of {role, content} dicts.
        system_prompt: Override the default system prompt.

    Returns:
        The LLM's response text.
    """
    messages = [{"role": "system", "content": system_prompt or SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    resp = _llm_client.post(
        "/v1/chat/completions",
        json={
            "model": LLM_MODEL,
            "messages": messages,
            "max_tokens": 50,
            "temperature": 0.7,
        },
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()
    logger.info("LLM response: \"%s\"", text)
    return text


def embed(texts: str | list[str]) -> list[list[float]]:
    """
    Get embeddings for one or more texts.

    Args:
        texts: A single string or list of strings.

    Returns:
        List of embedding vectors (list of floats).
    """
    if isinstance(texts, str):
        texts = [texts]

    resp = _embed_client.post(
        "/v1/embeddings",
        json={
            "model": EMBEDDING_MODEL,
            "input": texts,
        },
    )
    resp.raise_for_status()
    data = resp.json()
    # OpenAI API returns embeddings sorted by index
    return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]


def embed_one(text: str) -> list[float]:
    """Get embedding for a single text string."""
    return embed(text)[0]


def response_embed(texts: str | list[str]) -> list[list[float]]:
    """Embed texts via the response-embedding model (gte-Qwen2, last-token pooling).

    Used for clip embeddings at ingest — raw text, no instruction prefix.
    """
    if isinstance(texts, str):
        texts = [texts]

    resp = _response_embed_client.post(
        "/v1/embeddings",
        json={
            "model": RESPONSE_EMBEDDING_MODEL,
            "input": texts,
        },
    )
    resp.raise_for_status()
    data = resp.json()
    return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]


def response_embed_one(text: str) -> list[float]:
    """Embed a single text via the response-embedding model."""
    return response_embed(text)[0]


def response_embed_query(user_text: str) -> list[float]:
    """Embed a user query with the instruction prefix for asymmetric retrieval."""
    formatted = f"Instruct: {RESPONSE_EMBEDDING_TASK}\nQuery: {user_text}"
    return response_embed_one(formatted)


def rerank_clips(
    user_said: str,
    llm_response: str,
    candidates: list[dict],
) -> int:
    """
    Ask the LLM to pick the best response clip from candidates.

    Returns the 0-based index of the best candidate clip.
    Falls back to 0 (top embedding match) on any failure.
    """
    numbered = "\n".join(
        f"{i+1}. {c.get('text', '')}"
        for i, c in enumerate(candidates)
    )

    prompt_text = (
        "Someone said something and you must pick the best reply from the options below.\n\n"
        f"They said: \"{user_said}\"\n\n"
        "Possible replies:\n"
        f"{numbered}\n\n"
        "Pick the reply that is: 1) Funniest as a response 2) Best emotional tone match "
        "3) Most natural in conversation.\n"
        "Return JSON: {\"best\": N}"
    )

    try:
        resp = _llm_client.post(
            "/v1/chat/completions",
            json={
                "model": RERANK_MODEL,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": 20,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        result = json.loads(text)
        best = int(result["best"])
        idx = best - 1
        if 0 <= idx < len(candidates):
            logger.info("Rerank picked %d/%d: \"%s\"", best, len(candidates),
                        candidates[idx].get("text", "")[:80])
            return idx
        logger.warning("Rerank returned out-of-range index %d, falling back to 0", best)
    except Exception:
        logger.exception("Rerank failed, falling back to top-1")

    return 0
