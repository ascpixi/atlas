from dataclasses import dataclass

import numpy as np

@dataclass
class FeedOptions:
    # How much of the feed is out-of-network, from 0 to 1.
    out_of_network_share: float = 0.5

    # The most posts a single author can have in the feed.
    max_per_author: int = 2

    length: int = 1000

def blend(in_network: list[int], out_of_network: list[int], author_of: np.ndarray, options: FeedOptions) -> list[int]:
    """
    Mixes two ranked lists of candidates into one feed. The same author never appears twice in a
    row. The feed may end up shorter than `options.length` if we run out of candidates.

    `author_of` maps candidates to their authors, where -1 means that we don't know the author.
    """
    queues = [list(in_network), list(out_of_network)]
    taken_per_queue = [0, 0]
    author_counts: dict[int, int] = {}
    previous_author = None
    feed = []

    def acceptable(candidate: int) -> bool:
        author = int(author_of[candidate])
        if author < 0:
            return True

        return author != previous_author and author_counts.get(author, 0) < options.max_per_author

    while len(feed) < options.length:
        # Pick an out-of-network post if we don't have enough of them yet
        wants_out_of_network = taken_per_queue[1] < options.out_of_network_share * (len(feed) + 1)
        order = (1, 0) if wants_out_of_network else (0, 1)

        picked = None
        for queue_index in order:
            queue = queues[queue_index]
            position = next((i for i, candidate in enumerate(queue) if acceptable(candidate)), None)

            if position is not None:
                picked = queue.pop(position)
                taken_per_queue[queue_index] += 1
                break

        if picked is None:
            break

        author = int(author_of[picked])
        if author >= 0:
            author_counts[author] = author_counts.get(author, 0) + 1

        previous_author = author if author >= 0 else None
        feed.append(picked)

    return feed
