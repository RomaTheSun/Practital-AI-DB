"""Єдина точка входу сервісу екстракції Лабораторної 2.

На кроці 00 це навмисно вузький каркас. Кроки 01–05 додадуть медіа,
структуровані поля, semantic verification і одну спробу ремонту, не створюючи
другого шляху витягу поза extract().
"""

import argparse
from pathlib import Path


def extract(source: str | Path, *, model: str = "local-vision", channel: str = "clean") -> dict:
    """Витягти перевірені поля з одного документа.

    Реалізація з'явиться після мультимодальної канарки кроку 01. Явна помилка
    не дозволяє випадково подати заглушку як завершений сервіс.
    """
    raise NotImplementedError(
        f"Л2 крок 00: extract() ще не реалізовано для {source!s} "
        f"(model={model}, channel={channel})"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Витяг структурованих полів із документа")
    parser.add_argument("--in", dest="input_path", required=True, help="вхідний документ")
    parser.add_argument("--out", required=True, help="JSONL для дописування результату")
    parser.add_argument("--model", default="local-vision", help="псевдонім із models.py")
    parser.add_argument("--channel", default="clean", choices=("text", "clean", "scan"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    extract(args.input_path, model=args.model, channel=args.channel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
