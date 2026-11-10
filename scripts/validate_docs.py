"""Валідація наборів документів Л2 без мережі й без виправлення даних.

uv run python scripts/validate_docs.py --path data/lab2/docs.jsonl
"""

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

from validate_golden import check_file

ROOT = Path(__file__).resolve().parents[1]
MEDIA_ROOT = ROOT / "data" / "lab2" / "media"
FONTS_ROOT = ROOT / "data" / "lab2" / "fonts"
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_MEDIA_BYTES = 40 * 1024 * 1024
CHANNELS = {"text", "clean", "scan"}
DOC_FIELDS = ("src_id", "channel", "input_file", "input_sha256")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_path(value: object) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = (ROOT / value).resolve()
    return path if path.is_relative_to(ROOT) else None


def validate_docs(path: str | Path) -> tuple[list[dict], list[str]]:
    path = Path(path)
    if not path.is_file():
        return [], [f"{path}: файла немає"]

    rows, errors = check_file(str(path), {"dev", "test"})
    pairs: set[tuple[str, str]] = set()
    for number, row in enumerate(rows, start=1):
        prefix = f"{path}:{number}"
        missing = [field for field in DOC_FIELDS if field not in row]
        if missing:
            errors.append(f"{prefix}: бракує полів {', '.join(missing)}")
            continue
        src_id, channel = row["src_id"], row["channel"]
        if not isinstance(src_id, str) or not src_id.strip():
            errors.append(f"{prefix}: src_id — непорожній рядок")
        if channel not in CHANNELS:
            errors.append(f"{prefix}: channel має бути одним із {sorted(CHANNELS)}")
            continue
        pair = (str(src_id), str(channel))
        if pair in pairs:
            errors.append(f"{prefix}: повторюється пара src_id × channel {pair}")
        pairs.add(pair)

        input_path = _repo_path(row["input_file"])
        if input_path is None:
            errors.append(f"{prefix}: input_file — шлях усередині репозиторію")
            continue
        if channel == "text":
            continue
        if not input_path.is_relative_to(MEDIA_ROOT.resolve()):
            errors.append(f"{prefix}: медіафайл має лежати в data/lab2/media")
        if not input_path.is_file():
            errors.append(f"{prefix}: файла {row['input_file']!r} немає")
            continue
        size = input_path.stat().st_size
        if size > MAX_FILE_BYTES:
            errors.append(f"{prefix}: файл {size} байтів, межа {MAX_FILE_BYTES}")
        digest = row["input_sha256"]
        if not isinstance(digest, str) or digest != sha256(input_path):
            errors.append(f"{prefix}: input_sha256 не збігається з файлом")

    media_size = sum(path.stat().st_size for path in MEDIA_ROOT.rglob("*") if path.is_file())
    if media_size > MAX_MEDIA_BYTES:
        errors.append(f"{MEDIA_ROOT}: {media_size} байтів, межа {MAX_MEDIA_BYTES}")
    licenses = [path for path in FONTS_ROOT.glob("LICENSE*") if path.is_file()]
    if not licenses:
        errors.append(f"{FONTS_ROOT}: потрібен файл LICENSE*")
    attributes = ROOT / ".gitattributes"
    if attributes.is_file() and "filter=lfs" in attributes.read_text(encoding="utf-8"):
        errors.append(".gitattributes: Git LFS для Л2 заборонено")
    return rows, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="data/lab2/docs.jsonl")
    args = parser.parse_args(argv)
    rows, errors = validate_docs(args.path)
    print(
        f"рядків: {len(rows)} · channels: "
        f"{dict(Counter(str(row.get('channel')) for row in rows))}"
    )
    for error in errors:
        print("ПОМИЛКА", error)
    print("OK" if not errors else f"помилок: {len(errors)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
