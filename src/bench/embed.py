"""Ембеддинги локальної Ollama через API без автоматичного обрізання."""

import json
import os
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

DEFAULT_MODEL = "bge-m3"


class EmbeddingError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def embed(texts: list[str], model: str) -> list[list[float]]:
    base = (os.environ.get("LOCAL_BASE_URL") or "http://127.0.0.1:11434/v1").rstrip("/")
    parts = urlsplit(base)
    if (
        parts.scheme != "http" or parts.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parts.username or parts.password or parts.query or parts.fragment
        or parts.path not in {"", "/v1"}
    ):
        raise ValueError("LOCAL_BASE_URL має вказувати на локальний HTTP-сервер Ollama")
    url = base.removesuffix("/v1") + "/api/embed"
    request = Request(
        url,
        data=json.dumps({"model": model, "input": texts, "truncate": False}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=120) as response:
            payload = json.load(response)
    except HTTPError as error:
        with error:
            body = error.read().decode(errors="replace")
        try:
            message = json.loads(body)["error"]
        except (ValueError, TypeError, KeyError):
            message = body
        raise EmbeddingError(str(message), error.code) from error
    vectors = payload.get("embeddings") if isinstance(payload, dict) else None
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise EmbeddingError("Ollama повернула неправильну кількість векторів")
    return vectors
