#!/usr/bin/env python3
"""
ClipChat2000 — Response embedding validation.

Tests whether Qwen3.5 with last-token pooling produces meaningful
"response prediction" vectors that rank good clip responses higher
than random clips.

Compares two approaches:
  A) Baseline: all-MiniLM (384d, mean pooling) — embed user text, find similar clips
  B) Response embeddings: retrieval model (last-token pooling) — embed query with instruction, find response clips

Supports multiple query formats:
  --query-format chat    : Qwen chat template (for generative models)
  --query-format instruct: "Instruct: ...\nQuery: ..." (for gte-Qwen2-instruct)
  --query-format plain   : raw text (no formatting)

Requires:
  - all-MiniLM embed server on :8071
  - Response-embed server on :8072 (--embedding --pooling last)
  - PostgreSQL with clips on :5433

Usage:
    python test_response_embeddings.py
    python test_response_embeddings.py --query-format instruct
    python test_response_embeddings.py --corpus-size 500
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

# --- Test pairs: (user_input, expected_good_clip_text_substring) ---
# These represent things a user might say and clips that would be good responses.
# The clip text doesn't need to be exact — we'll find the closest match in the DB.
TEST_PAIRS = [
    ("I had a really long day at work",
     "After all, tomorrow is another day"),
    ("I'm feeling kind of lonely tonight",
     "I see dead people"),
    ("What do you think about the meaning of life?",
     "Life is like a box of chocolates"),
    ("I'm so angry right now I could scream",
     "Frankly my dear, I don't give a damn"),
    ("Do you think I should quit my job?",
     "I'll make him an offer he can't refuse"),
    ("I'm really scared about the future",
     "There's no place like home"),
    ("Tell me something funny",
     "I'll bet you have the most amazing play times"),
    ("I don't know what to do anymore",
     "Just hope we're in that kind of shape"),
    ("How do you deal with difficult people?",
     "That's going overboard, mate"),
    ("I think I'm falling in love",
     "Pleased to meet you"),
    ("Everything is going wrong today",
     "I wonder if I'd see you again"),
    ("Can you keep a secret?",
     "Would he hurt you? He would kill me if he could"),
    ("I need some advice",
     "Now, let's find your husband, shall we"),
    ("What's the point of anything?",
     "When they come out in a hundred years"),
    ("I just want to be happy",
     "Just as long as you're a perfect match"),
]

SYSTEM_PROMPT = config.SYSTEM_PROMPT

GTE_INSTRUCT_TASK = (
    "Given a user's conversational message, retrieve a movie quote that would "
    "work as a witty, emotionally appropriate response."
)


def cosine_sim(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(np.dot(a, b) / norm)


def embed_batch(client: httpx.Client, texts: list[str]) -> list[list[float]]:
    """Embed texts via OpenAI-compatible /v1/embeddings endpoint."""
    resp = client.post(
        "/v1/embeddings",
        json={"input": texts},
    )
    resp.raise_for_status()
    data = resp.json()
    return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]


def embed_one(client: httpx.Client, text: str) -> list[float]:
    return embed_batch(client, [text])[0]


def format_query(user_text: str, fmt: str = "chat", system_prompt: str = SYSTEM_PROMPT) -> str:
    """Format user input for the response-embedding model.

    Formats:
      chat     — Qwen chat template ending at assistant turn (generative models)
      instruct — "Instruct: task\\nQuery: text" (gte-Qwen2-instruct style)
      plain    — raw text, no formatting
    """
    if fmt == "chat":
        return (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    elif fmt == "instruct":
        return f"Instruct: {GTE_INSTRUCT_TASK}\nQuery: {user_text}"
    else:  # plain
        return user_text


async def main():
    parser = argparse.ArgumentParser(description="Validate response embeddings")
    parser.add_argument("--baseline-url", default="http://localhost:8071",
                        help="all-MiniLM embedding server URL")
    parser.add_argument("--response-url", default="http://localhost:8072",
                        help="Qwen3.5 response-embedding server URL (--pooling last)")
    parser.add_argument("--corpus-size", type=int, default=200,
                        help="Number of random clips to use as corpus")
    parser.add_argument("--query-format", default="instruct",
                        choices=["chat", "instruct", "plain"],
                        help="Query formatting: chat (Qwen template), instruct (gte-style), plain")
    parser.add_argument("--db-url", default=config.DATABASE_URL)
    args = parser.parse_args()

    baseline_client = httpx.Client(base_url=args.baseline_url, timeout=120.0)
    response_client = httpx.Client(base_url=args.response_url, timeout=120.0)

    # Verify servers
    for name, client in [("baseline", baseline_client), ("response", response_client)]:
        try:
            r = client.get("/health")
            r.raise_for_status()
            logger.info("%s server OK: %s", name, client.base_url)
        except Exception as e:
            logger.error("%s server not available at %s: %s", name, client.base_url, e)
            return

    # Connect to DB and fetch corpus
    pool = await asyncpg.create_pool(args.db_url, min_size=1, max_size=3)

    corpus_rows = await pool.fetch(
        """
        SELECT c.id, c.text, c.start_time, c.end_time, c.movie_id, m.title
        FROM clips c JOIN movies m ON m.id = c.movie_id
        WHERE c.text IS NOT NULL AND length(c.text) > 10
        ORDER BY random()
        LIMIT $1
        """,
        args.corpus_size,
    )
    logger.info("Corpus: %d clips from database", len(corpus_rows))

    corpus_texts = [row["text"] for row in corpus_rows]
    corpus_ids = [row["id"] for row in corpus_rows]

    # Also fetch the "next clip" for each corpus clip (for echo mode comparison)
    next_clip_map: dict[int, dict] = {}
    for row in corpus_rows:
        next_row = await pool.fetchrow(
            """
            SELECT id, text FROM clips
            WHERE movie_id = $1 AND start_time > $2
            ORDER BY start_time LIMIT 1
            """,
            row["movie_id"], row["end_time"],
        )
        if next_row and next_row["text"]:
            next_clip_map[row["id"]] = {"id": next_row["id"], "text": next_row["text"]}

    # --- Embed corpus with both models ---
    print("\nEmbedding corpus...")

    t0 = time.monotonic()
    baseline_corpus_embs = []
    batch_size = 50
    for i in range(0, len(corpus_texts), batch_size):
        batch = corpus_texts[i:i + batch_size]
        baseline_corpus_embs.extend(embed_batch(baseline_client, batch))
    t_baseline_corpus = time.monotonic() - t0

    t0 = time.monotonic()
    response_corpus_embs = []
    for i in range(0, len(corpus_texts), batch_size):
        batch = corpus_texts[i:i + batch_size]
        response_corpus_embs.extend(embed_batch(response_client, batch))
    t_response_corpus = time.monotonic() - t0

    print(f"  Baseline corpus embed: {t_baseline_corpus:.1f}s ({len(corpus_texts)} clips)")
    print(f"  Response corpus embed: {t_response_corpus:.1f}s ({len(corpus_texts)} clips)")

    baseline_corpus_np = np.array(baseline_corpus_embs)
    response_corpus_np = np.array(response_corpus_embs)

    # Normalize for fast cosine
    baseline_corpus_norm = baseline_corpus_np / np.linalg.norm(baseline_corpus_np, axis=1, keepdims=True)
    response_corpus_norm = response_corpus_np / np.linalg.norm(response_corpus_np, axis=1, keepdims=True)

    # --- Run test pairs ---
    print(f"\n{'='*100}")
    print(f"Running {len(TEST_PAIRS)} test pairs against corpus of {len(corpus_texts)} clips")
    print(f"{'='*100}\n")

    baseline_ranks = []
    response_ranks = []
    echo_ranks = []

    for user_input, expected_substr in TEST_PAIRS:
        print(f"User: \"{user_input}\"")
        print(f"Expected (substring): \"{expected_substr}\"")

        # Find which corpus clip(s) match the expected substring
        expected_indices = [
            i for i, t in enumerate(corpus_texts)
            if expected_substr.lower() in t.lower()
        ]

        # --- Approach A: Baseline (all-MiniLM, embed user text directly) ---
        baseline_query_emb = np.array(embed_one(baseline_client, user_input))
        baseline_query_norm = baseline_query_emb / np.linalg.norm(baseline_query_emb)
        baseline_sims = baseline_corpus_norm @ baseline_query_norm
        baseline_ranking = np.argsort(-baseline_sims)

        # --- Approach B: Response embeddings (retrieval model, formatted query) ---
        formatted_query = format_query(user_input, fmt=args.query_format)
        response_query_emb = np.array(embed_one(response_client, formatted_query))
        response_query_norm = response_query_emb / np.linalg.norm(response_query_emb)
        response_sims = response_corpus_norm @ response_query_norm
        response_ranking = np.argsort(-response_sims)

        # Print top-5 for each approach
        print(f"\n  {'Baseline (all-MiniLM, user text)':^48s} | {'Response embed (' + args.query_format + ')':^48s}")
        print(f"  {'-'*48} | {'-'*48}")

        for rank in range(5):
            b_idx = baseline_ranking[rank]
            r_idx = response_ranking[rank]
            b_sim = baseline_sims[b_idx]
            r_sim = response_sims[r_idx]
            b_text = corpus_texts[b_idx][:42]
            r_text = corpus_texts[r_idx][:42]
            b_mark = " *" if b_idx in expected_indices else "  "
            r_mark = " *" if r_idx in expected_indices else "  "
            print(f"  {rank+1}. {b_sim:.3f} {b_text:42s}{b_mark} | {rank+1}. {r_sim:.3f} {r_text:42s}{r_mark}")

        # Track where expected clip ranks (if it's in the corpus)
        if expected_indices:
            # Best rank among matching clips
            best_baseline_rank = min(
                int(np.where(baseline_ranking == idx)[0][0]) + 1
                for idx in expected_indices
            )
            best_response_rank = min(
                int(np.where(response_ranking == idx)[0][0]) + 1
                for idx in expected_indices
            )
            baseline_ranks.append(best_baseline_rank)
            response_ranks.append(best_response_rank)
            print(f"\n  Expected clip rank:  baseline=#{best_baseline_rank}  response=#{best_response_rank}")

            # --- Approach C: Echo mode (baseline match -> next clip) ---
            # The "best baseline match" — check if its next clip is good
            top_baseline_idx = baseline_ranking[0]
            top_clip_id = corpus_ids[top_baseline_idx]
            next_clip = next_clip_map.get(top_clip_id)
            if next_clip:
                echo_match = any(
                    expected_substr.lower() in next_clip["text"].lower()
                    for _ in [0]  # just checking the next clip text
                )
                print(f"  Echo mode next clip: \"{next_clip['text'][:60]}\" {'(MATCH!)' if echo_match else ''}")
        else:
            print(f"\n  (expected clip not in random corpus sample)")

        print()

    # --- Summary ---
    print(f"\n{'='*100}")
    print("SUMMARY")
    print(f"{'='*100}")
    print(f"Corpus size: {len(corpus_texts)} clips")
    print(f"Test pairs with expected clip in corpus: {len(baseline_ranks)}/{len(TEST_PAIRS)}")

    if baseline_ranks:
        print(f"\nMedian rank of expected clip:")
        print(f"  Baseline (all-MiniLM):     #{np.median(baseline_ranks):.0f}")
        print(f"  Response ({args.query_format}):   #{np.median(response_ranks):.0f}")

        print(f"\nMean rank of expected clip:")
        print(f"  Baseline (all-MiniLM):     #{np.mean(baseline_ranks):.1f}")
        print(f"  Response ({args.query_format}):   #{np.mean(response_ranks):.1f}")

        for k in [1, 5, 10, 20]:
            b_hits = sum(1 for r in baseline_ranks if r <= k)
            r_hits = sum(1 for r in response_ranks if r <= k)
            n = len(baseline_ranks)
            print(f"\n  Top-{k:2d} hit rate:  baseline={b_hits}/{n} ({100*b_hits/n:.0f}%)  response={r_hits}/{n} ({100*r_hits/n:.0f}%)")
    else:
        print("\nNo expected clips found in corpus sample. Try increasing --corpus-size")
        print("or edit TEST_PAIRS to use clips that exist in your database.")
        print("\nThe top-5 results above still show qualitative differences between approaches.")

    # --- Speed comparison ---
    print(f"\n{'='*100}")
    print("SPEED")
    print(f"{'='*100}")

    n_speed = 5
    t0 = time.monotonic()
    for user_input, _ in TEST_PAIRS[:n_speed]:
        embed_one(baseline_client, user_input)
    baseline_ms = (time.monotonic() - t0) / n_speed * 1000

    t0 = time.monotonic()
    for user_input, _ in TEST_PAIRS[:n_speed]:
        embed_one(response_client, format_query(user_input, fmt=args.query_format))
    response_ms = (time.monotonic() - t0) / n_speed * 1000

    print(f"  Baseline query embed:  {baseline_ms:.1f}ms avg")
    print(f"  Response query embed:  {response_ms:.1f}ms avg")

    await pool.close()
    baseline_client.close()
    response_client.close()


if __name__ == "__main__":
    asyncio.run(main())
