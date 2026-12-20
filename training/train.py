import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import torch
import torch.nn.functional as F

MICROSECONDS_PER_HOUR = 3_600_000_000

@dataclass
class Likes:
    user: np.ndarray
    author: np.ndarray
    time_us: np.ndarray

@dataclass
class Dataset:
    author_dids: list[str]

    # How many likes each author got in the training period
    author_frequency: np.ndarray

    train: Likes
    test: Likes
    split_us: int


def load_dataset(path: Path, test_hours: float, min_author_likers: int) -> Dataset:
    """
    Loads the likes, and splits them into a training and a test period. The test period is the
    last `test_hours` hours. Authors liked by less than `min_author_likers` people are skipped.
    """
    db = duckdb.connect()
    db.execute(f"CREATE TABLE likes AS SELECT time_us, liker, author FROM read_parquet('{path.as_posix()}')")

    last_us = db.execute("SELECT max(time_us) FROM likes").fetchone()[0]
    split_us = last_us - int(test_hours * MICROSECONDS_PER_HOUR)

    db.execute(f"""
        CREATE TABLE authors AS
        SELECT author, (row_number() OVER (ORDER BY count(*) DESC) - 1)::INTEGER AS id, count(*) AS likes
        FROM likes
        WHERE time_us < {split_us}
        GROUP BY author
        HAVING count(DISTINCT liker) >= {min_author_likers}
    """)

    db.execute("""
        CREATE TABLE users AS
        SELECT liker, (row_number() OVER (ORDER BY liker) - 1)::INTEGER AS id
        FROM (SELECT DISTINCT liker FROM likes)
    """)

    authors = db.execute("SELECT author, likes FROM authors ORDER BY id").fetchnumpy()

    def fetch_likes(condition: str) -> Likes:
        columns = db.execute(f"""
            SELECT users.id AS user, authors.id AS author, likes.time_us
            FROM likes
            JOIN users USING (liker)
            JOIN authors USING (author)
            WHERE {condition}
            ORDER BY users.id, likes.time_us
        """).fetchnumpy()

        return Likes(columns["user"], columns["author"], columns["time_us"])

    return Dataset(
        author_dids=list(authors["author"]),
        author_frequency=authors["likes"].astype(np.float64),
        train=fetch_likes(f"likes.time_us < {split_us}"),
        test=fetch_likes(f"likes.time_us >= {split_us}"),
        split_us=split_us
    )


def user_ranges(likes: Likes) -> tuple[np.ndarray, np.ndarray]:
    """Returns where the likes of each user start, and how many there are."""
    user_count = int(likes.user.max()) + 1
    starts = np.searchsorted(likes.user, np.arange(user_count))
    lengths = np.bincount(likes.user, minlength=user_count)
    return starts, lengths


def train(dataset: Dataset, args, device: torch.device) -> torch.Tensor:
    """Trains the author embeddings. Do note that the result is NOT normalized."""
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    likes = dataset.train
    starts, lengths = user_ranges(likes)

    # We guess each like from the other likes of the same user, so they need at least two
    targets = np.flatnonzero(lengths[likes.user] >= 2)

    author_count = len(dataset.author_dids)
    embeddings = torch.nn.Parameter(torch.randn(author_count, args.dim, device=device) * 0.1)
    optimizer = torch.optim.Adam([embeddings], lr=args.lr)

    log_frequency = torch.tensor(np.log(dataset.author_frequency / dataset.author_frequency.sum()), device=device, dtype=torch.float32)
    labels = torch.arange(args.batch_size, device=device)

    steps = math.ceil(args.epochs * len(targets) / args.batch_size)
    print(f"Training on {len(targets):,} likes of {author_count:,} authors, for {steps:,} steps...")
    started = time.time()

    for step in range(steps):
        # Pick random likes to guess, along with `context_size` other likes of the same user
        # to guess them from. If we accidentally pick the like itself, we give it a weight of 0.
        target = rng.choice(targets, args.batch_size)
        user = likes.user[target]
        context = starts[user][:, None] + (rng.random((args.batch_size, args.context_size)) * lengths[user][:, None]).astype(np.int64)
        weights = (context != target[:, None]).astype(np.float32)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0)

        context_authors = torch.from_numpy(likes.author[context]).to(device)
        target_authors = torch.from_numpy(likes.author[target]).to(device)
        weights = torch.from_numpy(weights).to(device)

        user_vectors = F.normalize(F.embedding_bag(context_authors, embeddings, per_sample_weights=weights, mode="sum"), dim=1)
        target_vectors = F.normalize(embeddings[target_authors], dim=1)

        # The right answer for one user is used as a wrong answer for everyone else in the batch.
        # Popular authors are used as wrong answers way more often, so without correcting for that,
        # the model would learn to avoid them. This is called the "logQ correction".
        # https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/
        logits = user_vectors @ target_vectors.T / args.temperature
        logits = logits - log_frequency[target_authors][None, :]

        # Two users can have the same right answer - that doesn't make it wrong for either of them!
        same_author = target_authors[None, :] == target_authors[:, None]
        same_author.fill_diagonal_(False)
        logits = logits.masked_fill(same_author, float("-inf"))

        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 1000 == 0 or step == steps - 1:
            print(f"  step {step:>6,}/{steps:,}  loss {loss.item():.3f}  ({time.time() - started:.0f}s)")

    return embeddings.detach()

@dataclass
class UserHistory:
    """The authors a single user liked in the training and test periods."""
    train_authors: np.ndarray
    test_authors: set[int]

def evaluation_users(dataset: Dataset, args, rng: np.random.Generator) -> list[UserHistory]:
    """Picks random users that liked something in both the training and test periods."""
    train_starts, train_lengths = user_ranges(dataset.train)
    test_starts, test_lengths = user_ranges(dataset.test)

    user_count = min(len(train_lengths), len(test_lengths))
    candidates = np.flatnonzero((train_lengths[:user_count] >= args.min_history) & (test_lengths[:user_count] >= 1))
    chosen = rng.choice(candidates, min(args.eval_users, len(candidates)), replace=False)

    histories = []
    for user in chosen:
        train_range = slice(train_starts[user], train_starts[user] + train_lengths[user])
        test_range = slice(test_starts[user], test_starts[user] + test_lengths[user])

        histories.append(UserHistory(
            train_authors=dataset.train.author[train_range],
            test_authors=set(dataset.test.author[test_range].tolist())
        ))

    return histories

def recall_at(top: torch.Tensor, relevant: list[set[int]], k: int) -> float:
    """
    Returns how many of the relevant authors made it into the top `k`, averaged over all users.
    Users without any relevant authors are skipped.
    """
    recalls = [
        len(set(row[:k].tolist()) & wanted) / len(wanted)
        for row, wanted in zip(top, relevant)
        if wanted
    ]

    return float(np.mean(recalls)) if recalls else float("nan")

def evaluate(embeddings: torch.Tensor, dataset: Dataset, args, device: torch.device) -> dict:
    """
    Measures how well we can guess which authors the users liked in the test period, where:
      - "all" counts every author,
      - "new" only counts authors the user has never liked before.
    """
    rng = np.random.default_rng(args.seed + 1)
    users = evaluation_users(dataset, args, rng)
    k_values = (50, 200)
    largest_k = max(k_values)

    normalized = F.normalize(embeddings, dim=1)
    popularity = torch.tensor(np.log(dataset.author_frequency), device=device, dtype=torch.float32)

    methods = ("model", "popularity", "repeat")
    results = {method: {"all": {k: [] for k in k_values}, "new": {k: [] for k in k_values}} for method in methods}

    for chunk_start in range(0, len(users), args.eval_chunk):
        chunk = users[chunk_start:chunk_start + args.eval_chunk]
        rows = len(chunk)

        # How many times each user liked each author in the training period
        history_rows = np.concatenate([np.full(len(user.train_authors), row) for row, user in enumerate(chunk)])
        history_authors = np.concatenate([user.train_authors for user in chunk])
        history_counts = torch.zeros(rows, len(dataset.author_dids), device=device)
        history_counts.index_put_(
            (torch.from_numpy(history_rows).to(device), torch.from_numpy(history_authors).to(device)),
            torch.ones(len(history_rows), device=device),
            accumulate=True
        )

        user_vectors = F.normalize(history_counts @ embeddings, dim=1)
        is_history = history_counts > 0

        scores = {
            "model": user_vectors @ normalized.T,
            "popularity": popularity.expand(rows, -1).clone(),
            "repeat": history_counts * 1000 + popularity
        }

        all_relevant = [user.test_authors for user in chunk]
        new_relevant = [user.test_authors - set(user.train_authors.tolist()) for user in chunk]

        for method, method_scores in scores.items():
            top_all = method_scores.topk(largest_k, dim=1).indices.cpu()
            top_new = method_scores.masked_fill(is_history, float("-inf")).topk(largest_k, dim=1).indices.cpu()

            for k in k_values:
                results[method]["all"][k].append((recall_at(top_all, all_relevant, k), rows))
                results[method]["new"][k].append((recall_at(top_new, new_relevant, k), rows))

    def weighted_mean(parts):
        values = [(value, weight) for value, weight in parts if not math.isnan(value)]
        return sum(value * weight for value, weight in values) / sum(weight for _, weight in values)

    return {
        method: {
            scope: {f"recall@{k}": weighted_mean(parts) for k, parts in by_k.items()}
            for scope, by_k in by_scope.items()
        }
        for method, by_scope in results.items()
    } | {"users": len(users)}

def export(embeddings: torch.Tensor, dataset: Dataset, metrics: dict, args, out: Path):
    """
    Saves the embeddings as:
      - authors.f16, the normalized vectors of all authors, as little-endian 16-bit floats,
      - authors.txt, the DIDs of said authors, in the same order,
      - meta.json, which describes how the embeddings were trained, and how well they did.
    """
    out.mkdir(parents=True, exist_ok=True)

    normalized = F.normalize(embeddings, dim=1).cpu().numpy().astype("<f2")
    normalized.tofile(out / "authors.f16")
    (out / "authors.txt").write_text("\n".join(dataset.author_dids) + "\n", encoding="utf-8")

    meta = {
        "authors": len(dataset.author_dids),
        "dim": args.dim,
        "train_start_us": int(dataset.train.time_us.min()),
        "train_end_us": int(dataset.split_us),
        "test_end_us": int(dataset.test.time_us.max()),
        "args": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "metrics": metrics
    }

    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {len(dataset.author_dids):,} author embeddings to {out}.")

def print_metrics(metrics: dict):
    print(f"Evaluated on {metrics['users']:,} users:")
    print(f"  {'method':<12} {'all@50':>8} {'all@200':>8} {'new@50':>8} {'new@200':>8}")

    for method in ("model", "popularity", "repeat"):
        scores = metrics[method]
        print(
            f"  {method:<12} {scores['all']['recall@50']:>8.3f} {scores['all']['recall@200']:>8.3f}"
            f" {scores['new']['recall@50']:>8.3f} {scores['new']['recall@200']:>8.3f}"
        )

def main():
    parser = argparse.ArgumentParser(description="Trains author embeddings from the likes written by prepare.py.")
    parser.add_argument("likes", type=Path, help="The Parquet file written by prepare.py.")
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--test-hours", type=float, default=8, help="How many hours at the end to use for testing instead of training.")
    parser.add_argument("--min-author-likers", type=int, default=5)
    parser.add_argument("--min-history", type=int, default=3, help="How many likes a user needs in the training period to be used for testing.")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--context-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--eval-users", type=int, default=20_000)
    parser.add_argument("--eval-chunk", type=int, default=128, help="How many users to test at once (higher values = more VRAM usage)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'no GPU'}).")

    started = time.time()
    dataset = load_dataset(args.likes, args.test_hours, args.min_author_likers)
    print(
        f"Loaded {len(dataset.train.user):,} training and {len(dataset.test.user):,} test likes"
        f" of {len(dataset.author_dids):,} authors in {time.time() - started:.0f}s."
    )

    embeddings = train(dataset, args, device)
    metrics = evaluate(embeddings, dataset, args, device)
    print_metrics(metrics)
    export(embeddings, dataset, metrics, args, args.out)

if __name__ == "__main__":
    main()
