#!/usr/bin/env python3
"""
ClipChat2000 — Movie Ingestion CLI.

Processes movie files: whisper transcription → subtitle parsing → embedding → DB.

Usage:
    python ingest.py /path/to/videos/
    python ingest.py /path/to/videos/ --force       # Re-process existing movies
    python ingest.py movie.mp4                       # Single file
"""

import argparse
import asyncio
import logging
import os
import shutil
import sys
from pathlib import Path

import asyncpg
from tqdm import tqdm

import config
from stt import transcribe_movie_srt, parse_srt, dedup_subtitles, trim_subtitle_timestamps, merge_short_subtitles
from llm import embed, response_embed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm"}


async def ingest_movie(conn: asyncpg.Connection, movie_path: str, force: bool = False) -> None:
    """Process a single movie file and insert into the database."""
    filename = os.path.basename(movie_path)
    title = Path(movie_path).stem.replace("_", " ").replace("-", " ").title()

    # Copy video to VIDEO_DIR so the server can serve it
    video_dir = Path(config.VIDEO_DIR)
    video_dir.mkdir(parents=True, exist_ok=True)
    dest = video_dir / filename
    if not dest.exists() or not dest.samefile(movie_path):
        logger.info("Copying %s to %s", filename, video_dir)
        shutil.copy2(movie_path, dest)

    # Check if already ingested
    existing = await conn.fetchval(
        "SELECT id FROM movies WHERE filename = $1", filename
    )
    if existing and not force:
        logger.info("Skipping %s (already ingested, use --force to re-process)", filename)
        return
    if existing and force:
        logger.info("Re-processing %s (--force)", filename)
        await conn.execute("DELETE FROM movies WHERE id = $1", existing)

    # Step 1: Get subtitles (external file → embedded track → whisper)
    logger.info("Step 1/3: Getting subtitles for %s...", filename)
    srt_content = transcribe_movie_srt(movie_path)

    # Save SRT alongside the video so future runs skip whisper
    srt_dest = dest.with_suffix(".srt")
    if not srt_dest.exists():
        srt_dest.write_text(srt_content)
        logger.info("Saved SRT to %s", srt_dest)

    # Step 2: Parse and merge subtitles
    logger.info("Step 2/3: Parsing subtitles...")
    entries = parse_srt(srt_content)
    logger.info("  Raw subtitles: %d", len(entries))

    entries = dedup_subtitles(entries)
    entries = trim_subtitle_timestamps(entries)
    entries = merge_short_subtitles(entries)
    logger.info("  After merging: %d", len(entries))

    if not entries:
        logger.warning("No subtitles found for %s, skipping", filename)
        return

    # Step 3: Embed and insert
    logger.info("Step 3/3: Embedding %d subtitles...", len(entries))

    # Insert movie record
    movie_id = await conn.fetchval(
        "INSERT INTO movies (filename, title) VALUES ($1, $2) RETURNING id",
        filename, title,
    )

    # Batch embed
    batch_size = 64
    all_texts = [e["text"] for e in entries]

    for batch_start in tqdm(range(0, len(all_texts), batch_size), desc="Embedding"):
        batch_texts = all_texts[batch_start : batch_start + batch_size]
        batch_entries = entries[batch_start : batch_start + batch_size]

        embeddings = embed(batch_texts)

        for entry, emb in zip(batch_entries, embeddings):
            emb_str = "[" + ",".join(str(x) for x in emb) + "]"

            await conn.execute(
                """
                INSERT INTO clips (movie_id, start_time, end_time, text, embedding)
                VALUES ($1, $2, $3, $4, $5::vector)
                ON CONFLICT (movie_id, start_time) DO UPDATE
                SET end_time = EXCLUDED.end_time, text = EXCLUDED.text, embedding = EXCLUDED.embedding
                """,
                movie_id, entry["start"], entry["end"], entry["text"], emb_str,
            )

    # Second pass: response embeddings (gte-Qwen2, 1536d)
    if config.RESPONSE_EMBEDDING_ENABLED:
        logger.info("Computing response embeddings for %d clips...", len(entries))
        for batch_start in tqdm(range(0, len(all_texts), batch_size), desc="Response embedding"):
            batch_texts = all_texts[batch_start : batch_start + batch_size]
            batch_entries = entries[batch_start : batch_start + batch_size]
            resp_embeddings = response_embed(batch_texts)

            for entry, emb in zip(batch_entries, resp_embeddings):
                emb_str = "[" + ",".join(str(x) for x in emb) + "]"
                await conn.execute(
                    """
                    UPDATE clips SET response_embedding = $1::vector
                    WHERE movie_id = $2 AND start_time = $3
                    """,
                    emb_str, movie_id, entry["start"],
                )

    # Third pass: compute context embeddings
    logger.info("Computing context embeddings for %d clips...", len(entries))
    ctx_texts = []
    for i, entry in enumerate(entries):
        prev_text = entries[i - 1]["text"] if i > 0 else None
        next_text = entries[i + 1]["text"] if i < len(entries) - 1 else None
        parts = []
        if prev_text:
            parts.append(prev_text)
        parts.append(entry["text"])
        if next_text:
            parts.append(next_text)
        ctx_texts.append(" | ".join(parts))

    for batch_start in tqdm(range(0, len(ctx_texts), batch_size), desc="Context embedding"):
        batch_texts = ctx_texts[batch_start : batch_start + batch_size]
        batch_entries = entries[batch_start : batch_start + batch_size]
        ctx_embeddings = embed(batch_texts)

        for entry, emb in zip(batch_entries, ctx_embeddings):
            emb_str = "[" + ",".join(str(x) for x in emb) + "]"
            await conn.execute(
                """
                UPDATE clips SET context_embedding = $1::vector
                WHERE movie_id = $2 AND start_time = $3
                """,
                emb_str, movie_id, entry["start"],
            )

    logger.info("Ingested %s: %d clips (with context embeddings)", filename, len(entries))


async def main():
    parser = argparse.ArgumentParser(description="ClipChat2000 Movie Ingestion")
    parser.add_argument("path", help="Path to a movie file or directory of movies")
    parser.add_argument("--force", action="store_true", help="Re-process existing movies")
    args = parser.parse_args()

    path = Path(args.path)

    # Collect movie files
    if path.is_file():
        movie_files = [str(path)]
    elif path.is_dir():
        movie_files = sorted(
            str(f) for f in path.iterdir()
            if f.suffix.lower() in VIDEO_EXTENSIONS
        )
    else:
        logger.error("Path does not exist: %s", path)
        sys.exit(1)

    if not movie_files:
        logger.error("No video files found in %s", path)
        sys.exit(1)

    logger.info("Found %d movie(s) to process", len(movie_files))

    conn = await asyncpg.connect(config.DATABASE_URL)

    try:
        for movie_path in movie_files:
            try:
                await ingest_movie(conn, movie_path, force=args.force)
            except Exception:
                logger.exception("Failed to process %s", movie_path)
    finally:
        await conn.close()

    logger.info("Ingestion complete")


if __name__ == "__main__":
    asyncio.run(main())
