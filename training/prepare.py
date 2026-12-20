import argparse
import time
from pathlib import Path
import duckdb

EVENT_COLUMNS = "{time_us: 'UBIGINT', did: 'VARCHAR', kind: 'VARCHAR', op: 'VARCHAR', rkey: 'VARCHAR', subject: 'VARCHAR'}"

def sql_string(text: str) -> str:
    """Quotes `text` as an SQL string literal."""
    return "'" + text.replace("'", "''") + "'"

def main():
    parser = argparse.ArgumentParser(description="Turns events captured by `atlas ingest` into a Parquet file of likes.")
    parser.add_argument("captures", nargs="+", type=Path, help="The directories with the captured *.ndjson.zst files.")
    parser.add_argument("--out", type=Path, default=Path("likes.parquet"))
    args = parser.parse_args()

    files = sorted(str(file) for directory in args.captures for file in directory.glob("*.ndjson.zst"))
    if not files:
        raise SystemExit("Could not find any complete capture files in the given directories.")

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
        ) TO {sql_string(args.out.as_posix())} (FORMAT parquet, COMPRESSION zstd)
    """)

    count, first, last = db.execute(f"""
        SELECT count(*), make_timestamp(min(time_us)::BIGINT), make_timestamp(max(time_us)::BIGINT)
        FROM {sql_string(args.out.as_posix())}
    """).fetchone()

    print(f"Wrote {count:,} likes from {first} to {last} UTC to {args.out} in {time.time() - started:.0f}s.")

if __name__ == "__main__":
    main()
