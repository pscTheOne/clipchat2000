#!/usr/bin/env python3
"""
ClipChat2000 — Database Query Tool.

Interactive tool for querying the ClipChat2000 database.

Usage:
    python dbquery.py                        # Show overview
    python dbquery.py movies                 # List all movies
    python dbquery.py subs                   # List all subtitles
    python dbquery.py subs --movie clip.mp4  # Subtitles for a specific movie
    python dbquery.py search "hello world"   # Search subtitles by text (ILIKE)
    python dbquery.py sql "SELECT ..."       # Run arbitrary SQL
"""

import argparse
import asyncio
import sys

import asyncpg

import config


async def get_conn() -> asyncpg.Connection:
    return await asyncpg.connect(config.DATABASE_URL)


async def cmd_overview(conn: asyncpg.Connection):
    movie_count = await conn.fetchval("SELECT count(*) FROM movies")
    sub_count = await conn.fetchval("SELECT count(*) FROM subtitles")
    embedded = await conn.fetchval("SELECT count(*) FROM subtitles WHERE embedding IS NOT NULL")
    print(f"Movies:     {movie_count}")
    print(f"Subtitles:  {sub_count}")
    print(f"Embedded:   {embedded}")


async def cmd_movies(conn: asyncpg.Connection):
    rows = await conn.fetch(
        """
        SELECT m.id, m.filename, m.title, m.added_at,
               count(s.id) AS subs
        FROM movies m
        LEFT JOIN subtitles s ON s.movie_id = m.id
        GROUP BY m.id
        ORDER BY m.id
        """
    )
    if not rows:
        print("No movies ingested.")
        return

    print(f"{'ID':<5} {'Title':<30} {'Filename':<30} {'Subs':<8} {'Added'}")
    print("-" * 100)
    for r in rows:
        print(f"{r['id']:<5} {(r['title'] or ''):<30} {r['filename']:<30} {r['subs']:<8} {r['added_at']:%Y-%m-%d %H:%M}")


async def cmd_subs(conn: asyncpg.Connection, movie: str | None, limit: int):
    if movie:
        rows = await conn.fetch(
            """
            SELECT s.id, s.start_time, s.end_time, s.text, m.filename
            FROM subtitles s
            JOIN movies m ON m.id = s.movie_id
            WHERE m.filename = $1
            ORDER BY s.start_time
            LIMIT $2
            """,
            movie, limit,
        )
    else:
        rows = await conn.fetch(
            """
            SELECT s.id, s.start_time, s.end_time, s.text, m.filename
            FROM subtitles s
            JOIN movies m ON m.id = s.movie_id
            ORDER BY m.id, s.start_time
            LIMIT $1
            """,
            limit,
        )

    if not rows:
        print("No subtitles found.")
        return

    print(f"{'ID':<7} {'Time':<16} {'Movie':<25} Text")
    print("-" * 100)
    for r in rows:
        start = f"{r['start_time']:.1f}"
        end = f"{r['end_time']:.1f}"
        time_range = f"{start}-{end}s"
        text = r["text"].replace("\n", " ")[:60]
        print(f"{r['id']:<7} {time_range:<16} {r['filename']:<25} {text}")

    print(f"\n({len(rows)} rows shown, limit={limit})")


async def cmd_search(conn: asyncpg.Connection, query: str, limit: int):
    rows = await conn.fetch(
        """
        SELECT s.id, s.start_time, s.end_time, s.text, m.filename, m.title
        FROM subtitles s
        JOIN movies m ON m.id = s.movie_id
        WHERE s.text ILIKE $1
        ORDER BY m.id, s.start_time
        LIMIT $2
        """,
        f"%{query}%", limit,
    )

    if not rows:
        print(f"No subtitles matching '{query}'.")
        return

    print(f"{'ID':<7} {'Time':<16} {'Movie':<25} Text")
    print("-" * 100)
    for r in rows:
        start = f"{r['start_time']:.1f}"
        end = f"{r['end_time']:.1f}"
        time_range = f"{start}-{end}s"
        text = r["text"].replace("\n", " ")[:60]
        print(f"{r['id']:<7} {time_range:<16} {r['filename']:<25} {text}")

    print(f"\n({len(rows)} matches)")


async def cmd_sql(conn: asyncpg.Connection, query: str):
    try:
        rows = await conn.fetch(query)
    except asyncpg.PostgresError as e:
        print(f"Error: {e}")
        return

    if not rows:
        print("(no rows)")
        return

    cols = list(rows[0].keys())
    print("\t".join(cols))
    print("-" * 80)
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))

    print(f"\n({len(rows)} rows)")


async def main():
    parser = argparse.ArgumentParser(description="ClipChat2000 Database Query Tool")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("overview", help="Database overview (default)")

    sub.add_parser("movies", help="List all movies")

    p_subs = sub.add_parser("subs", help="List subtitles")
    p_subs.add_argument("--movie", help="Filter by movie filename")
    p_subs.add_argument("--limit", type=int, default=50)

    p_search = sub.add_parser("search", help="Search subtitles by text")
    p_search.add_argument("query", help="Text to search for (case-insensitive)")
    p_search.add_argument("--limit", type=int, default=50)

    p_sql = sub.add_parser("sql", help="Run arbitrary SQL")
    p_sql.add_argument("query", help="SQL query to execute")

    args = parser.parse_args()

    conn = await get_conn()
    try:
        if args.command == "movies":
            await cmd_movies(conn)
        elif args.command == "subs":
            await cmd_subs(conn, args.movie, args.limit)
        elif args.command == "search":
            await cmd_search(conn, args.query, args.limit)
        elif args.command == "sql":
            await cmd_sql(conn, args.query)
        else:
            await cmd_overview(conn)
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
