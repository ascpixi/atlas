import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import torch
import torch.nn.functional as F

MICROSECONDS_PER_HOUR = 3_600_000_000

K_VALUES = (50, 200, 1000) # We check how many of the right posts made it into the top 50, 200, and 1000

METHODS = ("likers", "author", "likers+author", "popularity", "repeat")

@dataclass
class Likes:
    """All likes, sorted by time. Every array has one item per like."""
    time_us: np.ndarray
    user: np.ndarray
    post: np.ndarray

    # The index of the post's author in the embeddings, or -1 if they don't have one
    author: np.ndarray

def load_embeddings(directory: Path) -> tuple[np.ndarray, list[str], dict]:
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    dids = (directory / "authors.txt").read_text(encoding="utf-8").split()
    vectors = np.fromfile(directory / "authors.f16", dtype="<f2").reshape(len(dids), meta["dim"])
    return vectors.astype(np.float32), dids, meta

def load_likes(path: Path, author_dids: list[str]) -> Likes:
    db = duckdb.connect()
    db.execute("CREATE TABLE embedded_authors (did VARCHAR, row INTEGER)")
    db.executemany("INSERT INTO embedded_authors VALUES (?, ?)", [(did, row) for row, did in enumerate(author_dids)])

    columns = db.execute(f"""
        SELECT
            likes.time_us,
            (dense_rank() OVER (ORDER BY likes.liker) - 1)::INTEGER AS user,
            (dense_rank() OVER (ORDER BY likes.post) - 1)::INTEGER AS post,
            coalesce(embedded_authors.row, -1)::INTEGER AS author
        FROM read_parquet('{path.as_posix()}') AS likes
        LEFT JOIN embedded_authors ON embedded_authors.did = likes.author
        ORDER BY likes.time_us
    """).fetchnumpy()

    return Likes(columns["time_us"], columns["user"], columns["post"], columns["author"])


def index_at(likes: Likes, time_us: int) -> int:
    """Returns the index of the first like at or after `time_us`."""
    return int(np.searchsorted(likes.time_us, time_us))


def sum_by(index: torch.Tensor, values: torch.Tensor, size: int) -> torch.Tensor:
    """Sums up all rows of `values` that have the same `index`. Returns `size` rows."""
    totals = torch.zeros(size, values.shape[1], device=values.device)
    return totals.index_add_(0, index, values)


def user_vectors(likes: Likes, end: int, embeddings: torch.Tensor, user_count: int) -> torch.Tensor:
    """Returns the normalized vectors of all users, based on the likes in `likes[:end]`."""
    device = embeddings.device
    totals = torch.zeros(user_count, embeddings.shape[1], device=device)

    # We do this in chunks, since the vectors of all likes wouldn't fit in memory at once
    chunk_size = 4_000_000
    for start in range(0, end, chunk_size):
        chunk = slice(start, min(start + chunk_size, end))
        has_vector = likes.author[chunk] >= 0
        users = torch.from_numpy(likes.user[chunk][has_vector]).to(device)
        authors = torch.from_numpy(likes.author[chunk][has_vector]).to(device)
        totals.index_add_(0, users.long(), embeddings[authors.long()])

    return F.normalize(totals, dim=1)

@dataclass
class Candidates:
    posts: np.ndarray

    # How many likes each candidate got, and who made it (-1 if the author has no embedding)
    like_counts: np.ndarray
    authors: np.ndarray

    # Maps post IDs to indices into `posts`, or -1 if the post is not a candidate
    index_of: np.ndarray

def find_candidates(likes: Likes, start: int, end: int, min_likes: int, post_count: int) -> Candidates:
    window_posts = likes.post[start:end]
    like_counts = np.bincount(window_posts, minlength=post_count)
    posts = np.flatnonzero(like_counts >= min_likes)

    index_of = np.full(post_count, -1, dtype=np.int64)
    index_of[posts] = np.arange(len(posts))

    authors = np.full(post_count, -1, dtype=np.int64)
    authors[likes.post] = likes.author

    return Candidates(posts, like_counts[posts], authors[posts], index_of)

def post_vectors(likes: Likes, start: int, end: int, candidates: Candidates, users: torch.Tensor, embeddings: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Builds the vectors of all candidates in three different ways:
      - "likers" sums up the vectors of everyone who liked the post,
      - "author" uses the vector of the post's author,
      - "likers+author" combines both.
    """
    device = embeddings.device
    candidate_index = candidates.index_of[likes.post[start:end]]
    is_candidate = candidate_index >= 0

    likers = sum_by(
        torch.from_numpy(candidate_index[is_candidate]).to(device),
        users[torch.from_numpy(likes.user[start:end][is_candidate]).to(device).long()],
        len(candidates.posts)
    )

    has_author = torch.from_numpy(candidates.authors >= 0).to(device)
    author = torch.zeros_like(likers)
    author[has_author] = embeddings[torch.from_numpy(candidates.authors[candidates.authors >= 0]).to(device)]

    likers = F.normalize(likers, dim=1)
    author = F.normalize(author, dim=1)

    return {
        "likers": likers.half(),
        "author": author.half(),
        "likers+author": F.normalize(likers + author, dim=1).half()
    }


def evaluate_snapshot(likes: Likes, snapshot_us: int, embeddings: torch.Tensor, args, rng: np.random.Generator) -> dict:
    """
    Goes back in time to `snapshot_us`, and tries to guess which posts the users will like in the
    next `horizon_hours` hours, using only the likes we would've known about back then.
    """
    device = embeddings.device
    user_count = int(likes.user.max()) + 1
    post_count = int(likes.post.max()) + 1

    window_start = index_at(likes, snapshot_us - int(args.window_hours * MICROSECONDS_PER_HOUR))
    snapshot = index_at(likes, snapshot_us)
    horizon_end = index_at(likes, snapshot_us + int(args.horizon_hours * MICROSECONDS_PER_HOUR))

    users = user_vectors(likes, snapshot, embeddings, user_count)
    candidates = find_candidates(likes, window_start, snapshot, args.min_likes, post_count)
    vectors = post_vectors(likes, window_start, snapshot, candidates, users, embeddings)
    popularity = torch.from_numpy(np.log(candidates.like_counts)).float().to(device)
    candidate_authors = torch.from_numpy(candidates.authors).to(device)

    # How many likes each user had before the snapshot. If it's too few, we don't really know
    # what they like yet, so we skip them.
    history_lengths = np.bincount(likes.user[:snapshot], minlength=user_count)

    # The right answers, i.e. the candidates that were actually liked after the snapshot
    future = slice(snapshot, horizon_end)
    future_candidates = candidates.index_of[likes.post[future]]
    is_relevant = (future_candidates >= 0) & (history_lengths[likes.user[future]] >= args.min_history)
    relevant_users = likes.user[future][is_relevant]
    relevant_posts = future_candidates[is_relevant]

    # Most of the posts that people like next don't even exist yet at the time of the snapshot.
    # We can't possibly guess those, so we also keep track of how many we could've guessed.
    coverage = is_relevant.sum() / max((history_lengths[likes.user[future]] >= args.min_history).sum(), 1)

    chosen = rng.choice(np.unique(relevant_users), min(args.eval_users, len(np.unique(relevant_users))), replace=False)
    relevant_by_user = {user: set() for user in chosen.tolist()}
    for user, post in zip(relevant_users.tolist(), relevant_posts.tolist()):
        if user in relevant_by_user:
            relevant_by_user[user].add(post)

    # Everything the chosen users liked before the snapshot. We shouldn't recommend these again,
    # and their authors count as in-network.
    is_chosen = np.zeros(user_count, dtype=bool)
    is_chosen[chosen] = True
    past = np.flatnonzero(is_chosen[likes.user[:snapshot]])
    row_of_user = np.full(user_count, -1, dtype=np.int64)
    row_of_user[chosen] = np.arange(len(chosen))

    recalls = {method: {scope: {k: [] for k in K_VALUES} for scope in ("all", "out-of-network")} for method in METHODS}

    for chunk_start in range(0, len(chosen), args.eval_chunk):
        chunk = chosen[chunk_start:chunk_start + args.eval_chunk]
        rows = len(chunk)

        in_chunk = (row_of_user[likes.user[past]] >= chunk_start) & (row_of_user[likes.user[past]] < chunk_start + rows)
        chunk_likes = past[in_chunk]
        chunk_rows = torch.from_numpy(row_of_user[likes.user[chunk_likes]] - chunk_start).to(device)

        already_liked = torch.zeros(rows, len(candidates.posts), dtype=torch.bool, device=device)
        liked_candidates = candidates.index_of[likes.post[chunk_likes]]
        was_candidate = torch.from_numpy(liked_candidates >= 0).to(device)
        already_liked[chunk_rows[was_candidate], torch.from_numpy(liked_candidates[liked_candidates >= 0]).to(device)] = True

        author_counts = torch.zeros(rows, embeddings.shape[0] + 1, device=device)
        author_counts.index_put_(
            (chunk_rows, torch.from_numpy(likes.author[chunk_likes]).to(device).long() + 1),
            torch.ones(len(chunk_likes), device=device),
            accumulate=True
        )
        author_counts[:, 0] = 0

        # How many times each user liked the author of each candidate. Authors without an embedding
        # have an index of -1, so we add 1 to make them use column 0, which is always zero.
        candidate_author_counts = author_counts[:, candidate_authors + 1]
        in_network = candidate_author_counts > 0

        user_rows = users[torch.from_numpy(chunk).to(device).long()].half()
        scores = {method: user_rows @ vectors[method].T for method in ("likers", "author", "likers+author")}
        scores["popularity"] = popularity.expand(rows, -1).clone()
        scores["repeat"] = candidate_author_counts * 1000 + popularity

        relevant_all = [relevant_by_user[user] for user in chunk.tolist()]
        relevant_out_of_network = []
        for row, wanted in enumerate(relevant_all):
            in_network_posts = set(torch.nonzero(in_network[row]).flatten().tolist()) if wanted else set()
            relevant_out_of_network.append(wanted - in_network_posts)

        for method, method_scores in scores.items():
            method_scores = method_scores.float().masked_fill(already_liked, float("-inf"))
            top_all = method_scores.topk(max(K_VALUES), dim=1).indices.cpu()
            top_out_of_network = method_scores.masked_fill(in_network, float("-inf")).topk(max(K_VALUES), dim=1).indices.cpu()

            for k in K_VALUES:
                recalls[method]["all"][k] += recall_per_user(top_all, relevant_all, k)
                recalls[method]["out-of-network"][k] += recall_per_user(top_out_of_network, relevant_out_of_network, k)

    return {
        "candidates": len(candidates.posts),
        "users": len(chosen),
        "coverage": float(coverage),
        "recall": {
            method: {scope: {k: float(np.mean(values)) for k, values in by_k.items()} for scope, by_k in by_scope.items()}
            for method, by_scope in recalls.items()
        }
    }

def recall_per_user(top: torch.Tensor, relevant: list[set[int]], k: int) -> list[float]:
    """
    Returns how many of the relevant posts made it into the top `k`, for each user.
    Users without any relevant posts are skipped.
    """
    return [
        len(set(row[:k].tolist()) & wanted) / len(wanted)
        for row, wanted in zip(top, relevant)
        if wanted
    ]

def print_snapshot(snapshot_us: int, result: dict):
    when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(snapshot_us / 1_000_000))
    print(
        f"\nSnapshot at {when} UTC: {result['candidates']:,} candidates, {result['users']:,} users,"
        f" {result['coverage']:.1%} of the upcoming likes could be guessed."
    )

    header = "".join(f"{scope[:3]}@{k:<6}" for scope in ("all", "out") for k in K_VALUES)
    print(f"  {'method':<15}{header}")

    for method in METHODS:
        by_scope = result["recall"][method]
        values = "".join(f"{by_scope[scope][k]:<10.3f}" for scope in ("all", "out-of-network") for k in K_VALUES)
        print(f"  {method:<15}{values}")

def main():
    parser = argparse.ArgumentParser(description="Checks how well the embeddings trained by train.py can pick posts.")
    parser.add_argument("likes", type=Path, help="The Parquet file written by prepare.py.")
    parser.add_argument("embeddings", type=Path, help="The directory written by train.py.")
    parser.add_argument("--snapshots", type=int, default=4, help="How many points in time to test at.")
    parser.add_argument("--window-hours", type=float, default=24)
    parser.add_argument("--horizon-hours", type=float, default=2)
    parser.add_argument("--min-likes", type=int, default=2)
    parser.add_argument("--min-history", type=int, default=3)
    parser.add_argument("--eval-users", type=int, default=10_000)
    parser.add_argument("--eval-chunk", type=int, default=32, help="How many users to test at once. Lower this if you run out of GPU memory.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    started = time.time()
    vectors, author_dids, meta = load_embeddings(args.embeddings)
    likes = load_likes(args.likes, author_dids)
    embeddings = torch.from_numpy(vectors).to(device)
    print(f"Loaded {len(likes.user):,} likes and {len(author_dids):,} author embeddings in {time.time() - started:.0f}s.")

    # All snapshots are taken after the training period, so the model never saw the likes we're trying to guess
    held_out_us = meta["test_end_us"] - meta["train_end_us"]
    usable_us = held_out_us - int(args.horizon_hours * MICROSECONDS_PER_HOUR)
    snapshots = [meta["train_end_us"] + usable_us * i // max(args.snapshots - 1, 1) for i in range(args.snapshots)]

    results = []
    for snapshot_us in snapshots:
        result = evaluate_snapshot(likes, snapshot_us, embeddings, args, rng)
        print_snapshot(snapshot_us, result)
        results.append({"snapshot_us": snapshot_us} | result)

    (args.embeddings / "post-evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
