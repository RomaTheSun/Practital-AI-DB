"""Reciprocal Rank Fusion, Cormack, Clarke, Büttcher, SIGIR 2009.

https://doi.org/10.1145/1571941.1572114
"""

from collections import defaultdict

RRF_K = 60


def rrf(rankings: list[list[str]], k: int = RRF_K, top_k: int = 10) -> list[tuple[str, float]]:
    """Fuse rankings of fragment IDs using one-based ranks and stable tie breaks."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[chunk_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:top_k]
