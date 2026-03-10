#!/usr/bin/env python3
"""
ClipChat2000 — A/B embedding model comparison.

Pulls random clips from the database, embeds test queries with two models,
and prints side-by-side top-5 results with cosine similarity scores.

Usage:
    python test_embeddings.py                                          # compare current vs nomic
    python test_embeddings.py --model all-minilm --dim 384             # compare current vs all-minilm
    python test_embeddings.py --model snowflake-arctic-embed:110m --dim 768
"""

import argparse
import asyncio
import logging
import time

import asyncpg
import httpx
import numpy as np

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Test queries: mix of user utterances and LLM-style responses
TEST_QUERIES = [
    "I'm so tired of everything",
    "Tell me something funny",
    "You can't handle the truth",
    "I need your help with something important",
    "That's the stupidest thing I've ever heard",
    "I think I'm falling in love",
    "Get out of my way",
    "Life is meaningless and absurd",
    "They don't really ever listen to me",
    "Let's get out of here before it's too late",
]

CORPUS_SIZE = 50


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def embed_with_model(client: httpx.Client, texts: list[str], model: str) -> list[list[float]]:
    """Embed texts using the OpenAI-compatible embeddings API."""
    resp = client.post(
        "/v1/embeddings",
        json={"model": model, "input": texts},
    )
    resp.raise_for_status()
    data = resp.json()
    return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]


def benchmark_model(client: httpx.Client, model: str, texts: list[str], n_runs: int = 3) -> dict:
    """Benchmark single and batch embedding speed."""
    # Single embedding (average of n_runs)
    single_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        embed_with_model(client, [texts[0]], model)
        single_times.append((time.perf_counter() - t0) * 1000)

    # Batch embedding
    batch_texts = texts[:10]
    batch_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        embed_with_model(client, batch_texts, model)
        batch_times.append((time.perf_counter() - t0) * 1000)

    return {
        "single_ms": np.median(single_times),
        "batch10_ms": np.median(batch_times),
    }


async def main():
    parser = argparse.ArgumentParser(description="A/B embedding model comparison")
    parser.add_argument("--model", default="nomic-embed-text",
                        help="Candidate model to compare against current (default: nomic-embed-text)")
    parser.add_argument("--dim", type=int, default=768,
                        help="Candidate model embedding dimension (default: 768)")
    parser.add_argument("--corpus", type=int, default=CORPUS_SIZE,
                        help="Number of random clips to use as corpus (default: 50)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of top results to show (default: 5)")
    parser.add_argument("--skip-speed", action="store_true",
                        help="Skip speed benchmark")
    args = parser.parse_args()

    current_model = config.EMBEDDING_MODEL
    candidate_model = args.model

    print(f"\n{'='*70}")
    print(f"  A/B Embedding Comparison")
    print(f"  Current:   {current_model} ({config.EMBEDDING_DIM}d)")
    print(f"  Candidate: {candidate_model} ({args.dim}d)")
    print(f"{'='*70}\n")

    # Pull random clips from database
    conn = await asyncpg.connect(config.DATABASE_URL)
    try:
        clips = await conn.fetch(
            """
            SELECT id, text FROM clips
            WHERE text IS NOT NULL AND length(text) > 5
            ORDER BY random()
            LIMIT $1
            """,
            args.corpus,
        )
    finally:
        await conn.close()

    if not clips:
        print("No clips found in database!")
        return

    corpus_texts = [row["text"] for row in clips]
    corpus_ids = [row["id"] for row in clips]
    print(f"Corpus: {len(corpus_texts)} random clips from database\n")

    client = httpx.Client(base_url=config.EMBEDDING_URL, timeout=120.0)

    # Speed benchmark
    if not args.skip_speed:
        print("Speed benchmark...")
        current_speed = benchmark_model(client, current_model, corpus_texts)
        candidate_speed = benchmark_model(client, candidate_model, corpus_texts)
        print(f"  {current_model:40s}  single: {current_speed['single_ms']:6.1f}ms  batch(10): {current_speed['batch10_ms']:6.1f}ms")
        print(f"  {candidate_model:40s}  single: {candidate_speed['single_ms']:6.1f}ms  batch(10): {candidate_speed['batch10_ms']:6.1f}ms")
        speedup = current_speed["batch10_ms"] / candidate_speed["batch10_ms"]
        print(f"  Candidate is {speedup:.1f}x {'faster' if speedup > 1 else 'slower'} (batch)\n")

    # Embed corpus with both models
    print("Embedding corpus with both models...")
    t0 = time.perf_counter()
    current_corpus_embs = embed_with_model(client, corpus_texts, current_model)
    t_current = time.perf_counter() - t0

    t0 = time.perf_counter()
    candidate_corpus_embs = embed_with_model(client, corpus_texts, candidate_model)
    t_candidate = time.perf_counter() - t0

    print(f"  {current_model}: {t_current:.2f}s")
    print(f"  {candidate_model}: {t_candidate:.2f}s\n")

    current_corpus = np.array(current_corpus_embs)
    candidate_corpus = np.array(candidate_corpus_embs)

    # Compare queries
    for query in TEST_QUERIES:
        print(f"{'─'*70}")
        print(f"  Query: \"{query}\"")
        print(f"{'─'*70}")

        # Embed query with both models
        current_q = np.array(embed_with_model(client, [query], current_model)[0])
        candidate_q = np.array(embed_with_model(client, [query], candidate_model)[0])

        # Compute similarities
        current_sims = [cosine_similarity(current_q, c) for c in current_corpus]
        candidate_sims = [cosine_similarity(candidate_q, c) for c in candidate_corpus]

        # Sort by similarity (descending)
        current_ranked = sorted(enumerate(current_sims), key=lambda x: -x[1])
        candidate_ranked = sorted(enumerate(candidate_sims), key=lambda x: -x[1])

        # Score spread
        current_spread = current_sims[current_ranked[0][0]] - current_sims[current_ranked[-1][0]]
        candidate_spread = candidate_sims[candidate_ranked[0][0]] - candidate_sims[candidate_ranked[-1][0]]

        # Print side-by-side
        print(f"\n  {'Current (' + current_model + ')':<35s} {'Candidate (' + candidate_model + ')':}")
        print(f"  {'Score spread: ' + f'{current_spread:.4f}':35s} Score spread: {candidate_spread:.4f}")
        print()

        for rank in range(args.top_k):
            ci, cs = current_ranked[rank]
            xi, xs = candidate_ranked[rank]
            ct = corpus_texts[ci][:50]
            xt = corpus_texts[xi][:50]

            print(f"  {rank+1}. [{cs:.4f}] {ct:50s}  {rank+1}. [{xs:.4f}] {xt}")

        print()

    # Summary statistics
    print(f"\n{'='*70}")
    print("  Summary: Score Distribution Across All Queries")
    print(f"{'='*70}\n")

    all_current_sims = []
    all_candidate_sims = []
    for query in TEST_QUERIES:
        current_q = np.array(embed_with_model(client, [query], current_model)[0])
        candidate_q = np.array(embed_with_model(client, [query], candidate_model)[0])
        all_current_sims.extend([cosine_similarity(current_q, c) for c in current_corpus])
        all_candidate_sims.extend([cosine_similarity(candidate_q, c) for c in candidate_corpus])

    all_current_sims = np.array(all_current_sims)
    all_candidate_sims = np.array(all_candidate_sims)

    print(f"  {'Metric':<25s} {current_model:<25s} {candidate_model}")
    print(f"  {'─'*75}")
    print(f"  {'Mean similarity':<25s} {all_current_sims.mean():<25.4f} {all_candidate_sims.mean():.4f}")
    print(f"  {'Std deviation':<25s} {all_current_sims.std():<25.4f} {all_candidate_sims.std():.4f}")
    print(f"  {'Min':<25s} {all_current_sims.min():<25.4f} {all_candidate_sims.min():.4f}")
    print(f"  {'Max':<25s} {all_current_sims.max():<25.4f} {all_candidate_sims.max():.4f}")
    print(f"  {'Spread (max-min)':<25s} {all_current_sims.max()-all_current_sims.min():<25.4f} {all_candidate_sims.max()-all_candidate_sims.min():.4f}")
    print()

    client.close()


if __name__ == "__main__":
    asyncio.run(main())
