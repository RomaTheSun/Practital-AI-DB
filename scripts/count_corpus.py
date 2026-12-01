"""Виміряти токени корпусу та контекст завантаженої локальної моделі Ollama."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from bench.answer import BASE_MODEL, MODEL_PARAMS
from bench.ollama import OllamaError, local_base, post
from gen_lab3_corpus import generate
from validate_corpus import LAB, ROOT, read_objects, validate_manifest

PREFIX = "Текст корпусу:\n"


def prompt_tokens(text: str) -> int:
    payload = post("/api/chat", {
        "model": os.environ.get("LOCAL_MODEL") or BASE_MODEL, "think": False, "stream": False,
        "messages": [{"role": "user", "content": PREFIX + text}],
        "options": {"num_predict": 1, "num_ctx": MODEL_PARAMS["num_ctx"]},
    }, timeout=120)
    count = payload.get("prompt_eval_count")
    if not isinstance(count, int) or count < 1:
        raise ValueError("Ollama не повернула кількість вхідних токенів")
    return count


def measure(package: Path) -> None:
    model = os.environ.get("LOCAL_MODEL") or BASE_MODEL
    host = urlsplit(local_base()).netloc

    errors = []
    rows = read_objects(package / "manifest.jsonl", errors)
    documents = validate_manifest(rows, package / "docs", errors)
    if errors:
        raise ValueError("\n".join(errors))
    texts = list(documents.values())
    baseline = prompt_tokens("")
    counts = [prompt_tokens(text) for text in texts]
    estimate = sum(count - baseline for count in counts)
    print(f"Токенізатор: {model} (Ollama) · документів: {len(texts)}", flush=True)
    print(f"Оцінка токенів корпусу: {estimate} · службові токени на запит: {baseline}", flush=True)

    try:
        full = prompt_tokens("\n\n".join(texts))
    except OllamaError as error:
        print(f"Запит з усім корпусом: {error}", flush=True)
    else:
        print(f"Запит з усім корпусом: сервер повідомив {full} вхідних токенів", flush=True)
        print(f"Різниця між оцінкою разом зі службовими токенами й звітом сервера: {estimate + baseline - full}", flush=True)

    subprocess.run(
        ["ollama", "ps"], check=True,
        env={**os.environ, "OLLAMA_HOST": host},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="виміряти тимчасовий корпус")
    args = parser.parse_args()
    try:
        if args.preview:
            with TemporaryDirectory(prefix="lab3-tokens-") as directory:
                package = Path(directory) / "lab3"
                generate(package)
                measure(package)
        else:
            measure(ROOT / LAB)
    except (OSError, ValueError, KeyError, OllamaError, subprocess.CalledProcessError) as error:
        print(f"ПОМИЛКА {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
