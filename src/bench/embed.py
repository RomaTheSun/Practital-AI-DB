"""Ембеддинги локальної Ollama через API без автоматичного обрізання."""

from .ollama import OllamaError, post

DEFAULT_MODEL = "bge-m3"


class EmbeddingError(OllamaError):
    pass


def embed(texts: list[str], model: str) -> list[list[float]]:
    try:
        payload = post("/api/embed", {"model": model, "input": texts, "truncate": False}, timeout=120)
    except OllamaError as error:
        raise EmbeddingError(str(error), error.status) from error
    vectors = payload.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise EmbeddingError("Ollama повернула неправильну кількість векторів")
    return vectors
