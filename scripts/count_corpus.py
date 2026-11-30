"""Виміряти токени корпусу та контекст завантаженої локальної моделі Ollama."""

import os
import subprocess
import sys
from pathlib import Path

from openai import APIError

from bench import clients, models
from validate_corpus import LAB, ROOT, read_objects, validate_manifest

LOCAL_URL = "http://127.0.0.1:11434/v1"
PREFIX = "Текст корпусу:\n"


def prompt_tokens(text: str) -> int:
    turn = clients.chat(
        "local", [{"role": "user", "content": PREFIX + text}],
        max_tokens=1, reasoning_effort=None,
    )
    if turn.usage.input is None:
        raise ValueError("Ollama не повернула кількість вхідних токенів")
    return turn.usage.input


def measure(package: Path) -> None:
    model = models.get("local")
    if model.base_url != LOCAL_URL:
        raise ValueError(f"для вимірювання встановіть LOCAL_BASE_URL={LOCAL_URL}")

    errors = []
    rows = read_objects(package / "manifest.jsonl", errors)
    documents = validate_manifest(rows, package / "docs", errors)
    if errors:
        raise ValueError("\n".join(errors))
    texts = list(documents.values())
    baseline = prompt_tokens("")
    counts = [prompt_tokens(text) for text in texts]
    estimate = sum(count - baseline for count in counts)
    print(f"Токенізатор: {model.model} (Ollama) · документів: {len(texts)}", flush=True)
    print(f"Оцінка токенів корпусу: {estimate} · службові токени на запит: {baseline}", flush=True)

    try:
        full = prompt_tokens("\n\n".join(texts))
    except APIError as error:
        print(f"Запит з усім корпусом: {error}", flush=True)
    else:
        print(f"Запит з усім корпусом: сервер повідомив {full} вхідних токенів", flush=True)
        print(f"Різниця між оцінкою разом зі службовими токенами й звітом сервера: {estimate + baseline - full}", flush=True)

    subprocess.run(
        ["ollama", "ps"], check=True,
        env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"},
    )


def main() -> int:
    try:
        measure(ROOT / LAB)
    except (OSError, ValueError, KeyError, APIError, subprocess.CalledProcessError) as error:
        print(f"ПОМИЛКА {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
