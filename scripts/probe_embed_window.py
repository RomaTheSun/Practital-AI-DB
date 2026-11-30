"""Виміряти межу входу локальної моделі ембеддингів без обрізання."""

import argparse
from urllib.error import URLError

from bench.embed import DEFAULT_MODEL, EmbeddingError, embed

UNIT = " заявка"
MAX_REPEATS = 65536


def probe(model: str, embedder=embed) -> tuple[int, int, str]:
    def check(repeats: int) -> str | None:
        try:
            embedder([UNIT * repeats], model)
        except EmbeddingError as error:
            message = str(error)
            if "context length" not in message.casefold() or "exceeds" not in message.casefold():
                raise
            return message
        return None

    if check(1) is not None:
        raise ValueError("навіть одне слово перевищує контекст")
    low, high = 1, 2
    while high <= MAX_REPEATS:
        message = check(high)
        if message is not None:
            break
        low, high = high, high * 2
    else:
        raise ValueError(f"сервер прийняв усі {MAX_REPEATS * len(UNIT)} символів")
    while high - low > 1:
        middle = (low + high) // 2
        failure = check(middle)
        if failure is None:
            low = middle
        else:
            high, message = middle, failure
    return low * len(UNIT), high * len(UNIT), message


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        low, high, message = probe(args.model)
        dim = len(embed([UNIT], args.model)[0])
    except (EmbeddingError, OSError, URLError, ValueError) as error:
        print(f"ПОМИЛКА {error}")
        return 1
    print(f"{args.model} · dim: {dim} · шаблон {UNIT!r} · прийнято {low} символів · відхилено {high}")
    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
