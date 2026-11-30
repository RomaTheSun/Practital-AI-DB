"""Імпорт підготовлених документів і запитів до data/lab3 після валідації."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from bench.chunk import chunk_document
from bench.data import sha256_file
from validate_corpus import (
    LAB,
    MAX_FILE_BYTES,
    ROOT,
    read_objects,
    validate_package,
)


def source_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path}: потрібен звичайний файл обсягом до 2 МіБ")
    return path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def import_corpus(source: Path, destination: Path) -> list[str]:
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"{destination}: каталог призначення вже існує")
    errors = []
    rows = read_objects(source_file(source / "manifest.jsonl"), errors)
    if not 20 <= len(rows) <= 60:
        errors.append(f"документів {len(rows)}, потрібно від 20 до 60")
    if errors:
        raise ValueError("\n".join(errors))
    if (source / "docs").is_symlink():
        raise ValueError("docs має бути звичайним каталогом")
    queries = source_file(source / "queries.jsonl")

    with TemporaryDirectory(prefix=".lab3-import-", dir=destination.parent) as staging:
        package = Path(staging) / "lab3"
        docs = package / "docs"
        docs.mkdir(parents=True)
        manifest = []
        chunks = []
        for row in rows:
            name = row.get("path")
            if (
                not isinstance(name, str) or Path(name).name != name
                or name.startswith(".") or Path(name).suffix not in {".md", ".txt"}
            ):
                raise ValueError("path має бути назвою файла .md або .txt у вхідному docs/")
            doc_id = row.get("doc_id")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"{name}: потрібен непорожній doc_id")
            path = docs / name
            if path.exists():
                raise ValueError(f"{name}: документ повторюється")
            copyfile(source_file(source / "docs" / name), path)
            chunks.extend(chunk_document(doc_id, path.read_bytes().decode("utf-8")))
            manifest.append({
                **row,
                "path": (LAB / "docs" / name).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            })
        write_jsonl(package / "manifest.jsonl", manifest)
        write_jsonl(package / "chunks.jsonl", chunks)
        copyfile(queries, package / "queries.jsonl")
        messages, errors = validate_package(package)
        if errors:
            raise ValueError("\n".join(errors))
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"{destination}: каталог призначення вже існує")
        package.rename(destination)
    return messages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    try:
        messages = import_corpus(args.source, ROOT / LAB)
    except (OSError, ValueError) as error:
        for message in str(error).splitlines():
            print("ПОМИЛКА", message)
        return 1
    for message in messages:
        print(message)
    print(f"OK · {LAB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
