import argparse
import time
from pathlib import Path
import duckdb

EVENT_COLUMNS = "{time_us: 'UBIGINT', did: 'VARCHAR', kind: 'VARCHAR', op: 'VARCHAR', rkey: 'VARCHAR', subject: 'VARCHAR', reply_parent: 'VARCHAR'}"

def sql_string(text: str) -> str:
    """Quotes `text` as an SQL string literal."""
    return "'" + text.replace("'", "''") + "'"

def main():
    parser = argparse.ArgumentParser(description="Turns events captured by `atlas ingest` into Parquet files of likes and posts.")
    parser.add_argument("captures", nargs="+", type=Path, help="The directories with the captured *.ndjson.zst files.")
    parser.add_argument("--out", type=Path, default=Path("data"), help="The directory to save the Parquet files in.")
    args = parser.parse_args()

    files = sorted(str(file) for directory in args.captures for file in directory.glob("*.ndjson.zst"))
    if not files:
        raise SystemExit("Could not find any complete capture files in the given directories.")

    args.out.mkdir(parents=True, exist_ok=True)
    likes_path = sql_string((args.out / "likes.parquet").as_posix())
    posts_path = sql_string((args.out / "posts.parquet").as_posix())

    print(f"Reading {len(files)} capture files...")
    started = time.time()

    db = duckdb.connect()
    file_list = "[" + ", ".join(sql_string(file) for file in files) + "]"
    db.execute(f"CREATE VIEW events AS SELECT * FROM read_ndjson({file_list}, compression = 'zstd', columns = {EVENT_COLUMNS})")

    # Captures can overlap, so we might see the same like more than once.
    # We also skip likes that were taken back, as well as people liking their own posts.
    db.execute(f"""
        COPY (
            WITH likes AS (
                SELECT DISTINCT ON (did, rkey)
                    time_us,
                    did AS liker,
                    subject AS post,
                    split_part(subject, '/', 3) AS author,
                    rkey
                FROM events
                WHERE kind = 'like'
                  AND op = 'create'
                  AND subject LIKE 'at://did:%/app.bsky.feed.post/%'
            ),
            unlikes AS (
                SELECT DISTINCT did, rkey FROM events WHERE kind = 'like' AND op = 'delete'
            )
            SELECT likes.time_us, likes.liker, likes.post, likes.author
            FROM likes
            ANTI JOIN unlikes ON likes.liker = unlikes.did AND likes.rkey = unlikes.rkey
            WHERE likes.liker <> likes.author
            ORDER BY likes.time_us
        ) TO {likes_path} (FORMAT parquet, COMPRESSION zstd)
    """)

    # Posts CAN be edited, so we only keep the newest version of each. Do note that this doesn't
    # include posts made before the capture started, even if we have likes for them.
    db.execute(f"""
        COPY (
            SELECT DISTINCT ON (did, rkey)
                'at://' || did || '/app.bsky.feed.post/' || rkey AS post,
                reply_parent IS NOT NULL AS is_reply,
                nullif(split_part(reply_parent, '/', 3), '') AS parent_author
            FROM events
            WHERE kind = 'post' AND op IN ('create', 'update')
            ORDER BY did, rkey, time_us DESC
        ) TO {posts_path} (FORMAT parquet, COMPRESSION zstd)
    """)

    count, first, last = db.execute(f"""
        SELECT count(*), make_timestamp(min(time_us)::BIGINT), make_timestamp(max(time_us)::BIGINT)
        FROM {likes_path}
    """).fetchone()

    posts, replies = db.execute(f"SELECT count(*), count(*) FILTER (WHERE is_reply) FROM {posts_path}").fetchone()

    print(f"Wrote {count:,} likes from {first} to {last} UTC, and {posts:,} posts ({replies:,} replies) to {args.out} in {time.time() - started:.0f}s.")

if __name__ == "__main__":
    main()
