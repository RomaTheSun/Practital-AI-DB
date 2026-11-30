"""Локальний HTTP-транспорт Ollama для нативних API Л3."""

import json
import os
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


class OllamaError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def local_base() -> str:
    base = (os.environ.get("LOCAL_BASE_URL") or "http://127.0.0.1:11434/v1").rstrip("/")
    parts = urlsplit(base)
    if (
        parts.scheme != "http" or parts.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parts.username or parts.password or parts.query or parts.fragment
        or parts.path not in {"", "/v1"}
    ):
        raise ValueError("LOCAL_BASE_URL має вказувати на локальний HTTP-сервер Ollama")
    return base.removesuffix("/v1")


def post(endpoint: str, payload: dict, *, timeout: int) -> dict:
    request = Request(
        local_base() + endpoint, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        with error:
            body = error.read().decode(errors="replace")
        try:
            message = json.loads(body)["error"]
        except (ValueError, TypeError, KeyError):
            message = body
        raise OllamaError(str(message), error.code) from error
    if not isinstance(result, dict):
        raise OllamaError("Ollama повернула відповідь невідомого формату")
    return result
