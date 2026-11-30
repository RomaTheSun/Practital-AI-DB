"""Конфігурація порівняння пошуку Л3."""

from .chunk import CHUNK_SIZE, OVERLAP
from .embed import DEFAULT_MODEL
from .rrf import RRF_K

CONFIG = {
    "chunk_size_chars": CHUNK_SIZE,
    "chunk_overlap_chars": OVERLAP,
    "embed_model": DEFAULT_MODEL,
    "embed_dim": 1024,
    "embed_window_tokens": 8192,
    "truncate": False,
    "lex_mode": "exact",
    "rrf_lex_mode": "exact",
    "single_backend": "lex",
    "k_lex": 10,
    "k_dense": 10,
    "rrf_k": RRF_K,
    "top_k": 10,
}
