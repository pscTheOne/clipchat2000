"""
ClipChat2000 — pgvector nearest-neighbor search.

Two-phase search: HNSW index scan for candidates, then Python-side reranking
with context embeddings and recency penalty.
"""

import logging
import time
from datetime import datetime, timezone

import asyncpg

from config import (
    DATABASE_URL, MIN_CLIP_DURATION, MAX_CLIP_DURATION, SEARCH_LIMIT,
    CONTEXT_EMBEDDING_WEIGHT, RECENCY_PENALTY_WEIGHT, RECENCY_DECAY_MINUTES,
)

logger = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None

# Fetch more candidates than needed so recency/context reranking has room to work
CANDIDATE_MULTIPLIER = 4


async def init_pool():
    """Create the database connection pool."""
    global _pool
    _pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=5)
    logger.info("Database pool created")


async def close_pool():
    """Close the database connection pool."""
    global _pool
    if _pool:
        await _pool.close()
        _pool = None


def _get_pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("Database pool not initialized — call init_pool() first")
    return _pool


def _recency_penalty(
    last_played_at: datetime | None,
    weight: float,
    decay_minutes: float,
) -> float:
    """Compute recency penalty in Python. Returns 0.0 if not recently played."""
    if last_played_at is None or weight <= 0:
        return 0.0
    now = datetime.now(timezone.utc)
    elapsed_secs = (now - last_played_at).total_seconds()
    decay_secs = decay_minutes * 60
    if elapsed_secs >= decay_secs:
        return 0.0
    return max(0.0, 1.0 - elapsed_secs / decay_secs) * weight


async def find_nearest_clip(
    embedding: list[float],
    context_embedding: list[float] | None = None,
    context_weight: float = CONTEXT_EMBEDDING_WEIGHT,
    limit: int = SEARCH_LIMIT,
    min_duration: float = MIN_CLIP_DURATION,
    max_duration: float = MAX_CLIP_DURATION,
    exclude_ids: set[int] | None = None,
    recency_penalty_weight: float = RECENCY_PENALTY_WEIGHT,
    recency_decay_minutes: float = RECENCY_DECAY_MINUTES,
) -> list[dict]:
    """
    Find the nearest clips to the given embedding.

    Phase 1: HNSW index scan — fetch candidates ordered by pure embedding distance.
    Phase 2: Python rerank — blend context distance + recency penalty, return top N.
    """
    pool = _get_pool()
    embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"
    exclude = list(exclude_ids) if exclude_ids else []
    fetch_limit = limit * CANDIDATE_MULTIPLIER

    # Phase 1: HNSW-accelerated fetch by pure embedding distance
    rows = await pool.fetch(
        """
        SELECT c.id, c.text, c.start_time, c.end_time,
               c.last_played_at,
               m.filename, m.title,
               c.embedding <=> $1::vector AS distance
        FROM clips c
        JOIN movies m ON m.id = c.movie_id
        WHERE c.embedding IS NOT NULL
          AND (c.end_time - c.start_time) >= $2
          AND (c.end_time - c.start_time) <= $3
          AND c.id != ALL($4::int[])
        ORDER BY c.embedding <=> $1::vector
        LIMIT $5
        """,
        embedding_str,
        min_duration,
        max_duration,
        exclude,
        fetch_limit,
    )

    if not rows:
        return []

    # Phase 2: compute context distance + recency penalty in Python
    use_context = (
        context_embedding is not None
        and context_weight > 0
    )

    # Batch-fetch context distances if needed
    ctx_distances: dict[int, float] = {}
    if use_context:
        ctx_embedding_str = "[" + ",".join(str(x) for x in context_embedding) + "]"
        candidate_ids = [row["id"] for row in rows]
        ctx_rows = await pool.fetch(
            """
            SELECT id, context_embedding <=> $1::vector AS ctx_distance
            FROM clips
            WHERE id = ANY($2::int[])
              AND context_embedding IS NOT NULL
            """,
            ctx_embedding_str,
            candidate_ids,
        )
        ctx_distances = {r["id"]: r["ctx_distance"] for r in ctx_rows}

    single_weight = 1.0 - context_weight if use_context else 1.0
    results = []
    for row in rows:
        distance = row["distance"]
        ctx_dist = ctx_distances.get(row["id"])

        if use_context and ctx_dist is not None:
            combined = single_weight * distance + context_weight * ctx_dist
        else:
            combined = distance
            ctx_dist = None

        penalty = _recency_penalty(
            row["last_played_at"],
            recency_penalty_weight,
            recency_decay_minutes,
        )
        final = combined + penalty

        results.append({
            "id": row["id"],
            "text": row["text"],
            "start": row["start_time"],
            "end": row["end_time"],
            "filename": row["filename"],
            "title": row["title"],
            "distance": distance,
            "ctx_distance": ctx_dist,
            "combined_distance": combined,
            "final_distance": final,
            "last_played_at": row["last_played_at"],
        })

    # Sort by final_distance and return top N
    results.sort(key=lambda r: r["final_distance"])
    results = results[:limit]

    if results:
        best = results[0]
        if best.get("ctx_distance") is not None:
            logger.info(
                "Search: best match (d=%.4f, ctx=%.4f, combined=%.4f, final=%.4f) \"%s\" from %s [%.1f-%.1fs]",
                best["distance"], best["ctx_distance"],
                best["combined_distance"], best["final_distance"],
                (best["text"] or "")[:60],
                best["filename"], best["start"], best["end"],
            )
        else:
            logger.info(
                "Search: best match (d=%.4f, final=%.4f) \"%s\" from %s [%.1f-%.1fs]",
                best["distance"], best["final_distance"],
                (best["text"] or "")[:60],
                best["filename"], best["start"], best["end"],
            )

    return results


async def find_nearest_clip_response(
    embedding: list[float],
    limit: int = SEARCH_LIMIT,
    min_duration: float = MIN_CLIP_DURATION,
    max_duration: float = MAX_CLIP_DURATION,
    recency_penalty_weight: float = RECENCY_PENALTY_WEIGHT,
    recency_decay_minutes: float = RECENCY_DECAY_MINUTES,
) -> list[dict]:
    """Find nearest clips using response_embedding (gte-Qwen2, 1536d).

    Simpler than find_nearest_clip — no context embedding blending needed
    since the retrieval model already captures response-level semantics.
    """
    pool = _get_pool()
    embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"
    fetch_limit = limit * CANDIDATE_MULTIPLIER

    rows = await pool.fetch(
        """
        SELECT c.id, c.text, c.start_time, c.end_time,
               c.last_played_at,
               m.filename, m.title,
               c.response_embedding <=> $1::vector AS distance
        FROM clips c
        JOIN movies m ON m.id = c.movie_id
        WHERE c.response_embedding IS NOT NULL
          AND (c.end_time - c.start_time) >= $2
          AND (c.end_time - c.start_time) <= $3
        ORDER BY c.response_embedding <=> $1::vector
        LIMIT $4
        """,
        embedding_str,
        min_duration,
        max_duration,
        fetch_limit,
    )

    if not rows:
        return []

    results = []
    for row in rows:
        distance = row["distance"]
        penalty = _recency_penalty(
            row["last_played_at"],
            recency_penalty_weight,
            recency_decay_minutes,
        )
        final = distance + penalty

        results.append({
            "id": row["id"],
            "text": row["text"],
            "start": row["start_time"],
            "end": row["end_time"],
            "filename": row["filename"],
            "title": row["title"],
            "distance": distance,
            "ctx_distance": None,
            "combined_distance": distance,
            "final_distance": final,
            "last_played_at": row["last_played_at"],
        })

    results.sort(key=lambda r: r["final_distance"])
    results = results[:limit]

    if results:
        best = results[0]
        logger.info(
            "Response search: best (d=%.4f, final=%.4f) \"%s\" from %s [%.1f-%.1fs]",
            best["distance"], best["final_distance"],
            (best["text"] or "")[:60],
            best["filename"], best["start"], best["end"],
        )

    return results


async def find_next_clip(clip_id: int, movie_id: int | None = None) -> dict | None:
    """
    Find the next clip in the same movie after the given clip.

    Returns the immediately following clip (by start_time), or None if
    this was the last clip in the movie.
    """
    pool = _get_pool()
    row = await pool.fetchrow(
        """
        SELECT c.id, c.text, c.start_time, c.end_time,
               c.last_played_at,
               m.filename, m.title
        FROM clips c
        JOIN movies m ON m.id = c.movie_id
        WHERE c.movie_id = (SELECT movie_id FROM clips WHERE id = $1)
          AND c.start_time > (SELECT end_time FROM clips WHERE id = $1)
        ORDER BY c.start_time
        LIMIT 1
        """,
        clip_id,
    )
    if not row:
        return None
    return {
        "id": row["id"],
        "text": row["text"],
        "start": row["start_time"],
        "end": row["end_time"],
        "filename": row["filename"],
        "title": row["title"],
        "distance": None,
        "ctx_distance": None,
        "combined_distance": None,
        "final_distance": None,
        "last_played_at": row["last_played_at"],
    }


async def mark_clip_played(clip_id: int) -> None:
    """Update last_played_at timestamp for a clip."""
    pool = _get_pool()
    await pool.execute(
        "UPDATE clips SET last_played_at = now() WHERE id = $1",
        clip_id,
    )


async def count_clips() -> int:
    """Count all clips."""
    pool = _get_pool()
    return await pool.fetchval("SELECT count(*) FROM clips")


async def clip_stats() -> dict:
    """Return clip counts by movie."""
    pool = _get_pool()

    movie_rows = await pool.fetch(
        """
        SELECT m.title, m.filename, count(*) AS cnt
        FROM clips c JOIN movies m ON m.id = c.movie_id
        GROUP BY m.title, m.filename
        ORDER BY cnt DESC
        """
    )
    by_movie = [
        {"title": row["title"], "filename": row["filename"], "count": row["cnt"]}
        for row in movie_rows
    ]

    total = sum(m["count"] for m in by_movie)

    return {"by_movie": by_movie, "total": total}
