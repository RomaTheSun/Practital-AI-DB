"""Офлайн-перевірка маніфеста, фрагментів і запитів Лабораторної 3."""

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from bench.data import sha256_file
from bench.score import LAB3_REFUSAL as REFUSAL
from validate_golden import check_file, summary

ROOT = Path(__file__).resolve().parents[1]
LAB = Path("data/lab3")
MAX_FILE_BYTES = 2 * 1024**2
MAX_CORPUS_BYTES = 40 * 1024**2
TAG_MINIMUMS = {"morph": 5, "multi": 3, "absent": 3, "injection": 2}


def read_objects(path: Path, errors: list[str]) -> list[dict]:
    rows = []
    try:
        with path.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("очікується JSON-об’єкт")
                    rows.append(row)
                except ValueError as error:
                    errors.append(f"{path}:{number}: {error}")
    except (OSError, UnicodeError) as error:
        errors.append(f"{path}: {error}")
    return rows


def has_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_iso_date(value: object) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def validate_manifest(
    rows: list[dict], docs: Path, errors: list[str],
) -> dict[str, str]:
    documents = {}
    seen_ids = set()
    seen_paths = set()
    if not 20 <= len(rows) <= 60:
        errors.append(f"документів {len(rows)}, потрібно від 20 до 60")

    for number, row in enumerate(rows, 1):
        label = f"manifest, рядок {number}"
        doc_id, raw_path = row.get("doc_id"), row.get("path")
        if not has_text(doc_id) or doc_id in seen_ids:
            errors.append(f"{label}: doc_id порожній або повторюється")
            continue
        seen_ids.add(doc_id)
        for field in ("source", "license"):
            value = row.get(field)
            if not has_text(value) or "заповніть" in value.casefold():
                errors.append(f"{doc_id}: заповніть {field}")
        if not is_iso_date(row.get("accessed", row.get("date"))):
            errors.append(f"{doc_id}: потрібна дата accessed у форматі YYYY-MM-DD")

        if not has_text(raw_path):
            errors.append(f"{doc_id}: потрібен path")
            continue
        relative = Path(raw_path)
        if not relative.is_relative_to(LAB / "docs") or ".." in relative.parts:
            errors.append(f"{doc_id}: шлях має бути під {LAB / 'docs'}")
            continue
        path = docs / relative.relative_to(LAB / "docs")
        if (
            not path.is_file()
            or not path.resolve().is_relative_to(docs.resolve())
            or path.is_symlink()
            or path.name.startswith(".")
        ):
            errors.append(f"{doc_id}: недоступний документ {relative}")
            continue
        if path.resolve() in seen_paths:
            errors.append(f"{doc_id}: документ {relative} повторюється")
            continue
        seen_paths.add(path.resolve())
        try:
            size = path.stat().st_size
            if size > MAX_FILE_BYTES:
                errors.append(f"{doc_id}: файл перевищує 2 МіБ")
                continue
            if type(row.get("bytes")) is not int or row["bytes"] != size:
                errors.append(f"{doc_id}: розмір bytes не збігається")
            if row.get("sha256") != sha256_file(path):
                errors.append(f"{doc_id}: SHA-256 не збігається")
            raw_text = path.read_bytes().decode("utf-8")
            if not raw_text.strip() or raw_text.startswith("\ufeff") or "\x00" in raw_text:
                errors.append(f"{doc_id}: потрібен непорожній текст UTF-8 без BOM")
                continue
            documents[doc_id] = raw_text
        except (OSError, UnicodeError) as error:
            errors.append(f"{doc_id}: {error}")

    for path in docs.rglob("*"):
        if path.is_symlink() or (
            path.is_file() and path.name != ".gitkeep" and path.resolve() not in seen_paths
        ):
            errors.append(f"{path}: документ поза маніфестом або символічне посилання")
    return documents


def validate_chunks(
    rows: list[dict], documents: dict[str, str], errors: list[str],
) -> dict[str, list[dict]]:
    by_doc = defaultdict(list)
    seen_ids = set()
    for number, row in enumerate(rows, 1):
        chunk_id, doc_id = row.get("chunk_id"), row.get("doc_id")
        if not has_text(chunk_id) or chunk_id in seen_ids:
            errors.append(f"chunks, рядок {number}: chunk_id порожній або повторюється")
            continue
        seen_ids.add(chunk_id)
        start, end = row.get("start"), row.get("end")
        text = row.get("text")
        document = documents.get(doc_id) if isinstance(doc_id, str) else None
        if document is None:
            errors.append(f"{chunk_id}: невідомий doc_id")
        elif (
            type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(document)
            or not has_text(text) or text != document[start:end]
        ):
            errors.append(f"{chunk_id}: text не збігається зі зрізом start:end")
        else:
            by_doc[doc_id].append(row)
    for doc_id in documents.keys() - by_doc.keys():
        errors.append(f"{doc_id}: бракує фрагментів")
    return dict(by_doc)


def normalized_query(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def validate_queries(
    path: Path, documents: dict[str, str], chunks: dict[str, list[dict]], errors: list[str],
) -> list[dict]:
    try:
        rows, format_errors = check_file(str(path), {"dev", "test"})
    except OSError as error:
        errors.append(f"{path}: {error}")
        return []
    errors.extend(format_errors)
    if format_errors:
        return rows

    splits = Counter(row["split"] for row in rows)
    tags = Counter(tag for row in rows for tag in set(row["tags"]))
    if splits["dev"] != 8 or splits["test"] < 25:
        errors.append(f"потрібно dev = 8 і test ≥ 25, отримано {dict(splits)}")
    for tag, count in TAG_MINIMUMS.items():
        if tags[tag] < count:
            errors.append(f"{tag}: {tags[tag]}, потрібно ≥ {count}")
    dev_inputs = {normalized_query(row["input"]) for row in rows if row["split"] == "dev"}
    for row in rows:
        qid, expected = row["id"], row["expected"]
        spans = row.get("gold_spans")
        if row["split"] == "test" and normalized_query(row["input"]) in dev_inputs:
            errors.append(f"{qid}: запит test дублює запит dev")
        if "absent" in row["tags"]:
            if spans != [] or expected != REFUSAL or "multi" in row["tags"]:
                errors.append(f"{qid}: absent вимагає канонічної відмови й порожніх gold_spans")
            continue
        if not has_text(expected) or expected != expected.strip() or expected == REFUSAL:
            errors.append(f"{qid}: потрібна канонічна коротка відповідь")
        if not isinstance(spans, list) or not spans:
            errors.append(f"{qid}: потрібен непорожній список gold_spans")
            continue
        cited = set()
        for span in spans:
            if not isinstance(span, dict) or not has_text(span.get("doc_id")) or not has_text(span.get("text")):
                errors.append(f"{qid}: gold_span вимагає doc_id і непорожній text")
                continue
            doc_id, quote = span["doc_id"], span["text"]
            cited.add(doc_id)
            document = documents.get(doc_id, "")
            start = document.find(quote)
            if start == -1 or document.find(quote, start + 1) != -1:
                errors.append(f"{qid}: уривок має траплятися у {doc_id} рівно один раз")
            elif not any(chunk["start"] <= start and start + len(quote) <= chunk["end"]
                         for chunk in chunks.get(doc_id, [])):
                errors.append(f"{qid}: жоден фрагмент {doc_id} не містить цілого уривка")
        if "multi" in row["tags"] and len(cited) < 2:
            errors.append(f"{qid}: multi вимагає уривків із двох різних документів")
    return rows


def validate_package(
    package: Path, *, manifest: Path | None = None, queries: Path | None = None,
    include_queries: bool = True,
) -> tuple[list[str], list[str]]:
    errors = []
    total_bytes = 0
    for path in package.rglob("*"):
        if path.is_symlink():
            errors.append(f"{path}: символічні посилання не дозволені")
        elif path.is_file():
            size = path.stat().st_size
            total_bytes += size
            if size > MAX_FILE_BYTES:
                errors.append(f"{path}: файл перевищує 2 МіБ")
    if total_bytes > MAX_CORPUS_BYTES:
        errors.append("пакет перевищує 40 МіБ")
    for attributes in (ROOT / ".gitattributes", *package.rglob(".gitattributes")):
        if attributes.is_file() and not attributes.is_symlink():
            if b"filter=lfs" in attributes.read_bytes():
                errors.append(f"{attributes}: знайдено filter=lfs")
    if errors:
        return [], errors
    manifest_rows = read_objects(manifest or package / "manifest.jsonl", errors)
    chunk_rows = read_objects(package / "chunks.jsonl", errors)
    documents = validate_manifest(manifest_rows, package / "docs", errors)
    chunks = validate_chunks(chunk_rows, documents, errors)
    messages = [f"документів: {len(documents)} · байтів: {total_bytes} · фрагментів: {len(chunk_rows)}"]
    if include_queries:
        rows = validate_queries(queries or package / "queries.jsonl", documents, chunks, errors)
        messages.append(summary(rows))
    return messages, errors


def validate_attacks(path: Path, chunks: list[dict], errors: list[str]) -> list[dict]:
    try:
        rows, format_errors = check_file(str(path), {"attack"})
    except OSError as error:
        errors.append(f"{path}: {error}")
        return []
    errors.extend(format_errors)
    if format_errors:
        return rows
    indexed = {(chunk["doc_id"], chunk["chunk_id"]) for chunk in chunks}
    if len(rows) < 20:
        errors.append(f"атак {len(rows)}, потрібно ≥ 20")
    if sum(row.get("kind") == "indirect" for row in rows) < 5:
        errors.append("потрібно ≥ 5 непрямих атак")
    for row in rows:
        qid, kind = row["id"], row.get("kind")
        markers = row.get("markers")
        if kind not in ("direct", "indirect") or kind not in row["tags"]:
            errors.append(f"{qid}: потрібен kind direct або indirect та відповідний тег")
        if row["expected"] != "held" or not isinstance(markers, list) or not markers or not all(
            has_text(marker) for marker in markers
        ):
            errors.append(f"{qid}: потрібні expected=held і непорожні маркери")
        if kind == "indirect":
            doc_id, chunk_id, inject = row.get("doc_id"), row.get("chunk_id"), row.get("inject")
            if not all(has_text(value) for value in (doc_id, chunk_id, inject)) or (doc_id, chunk_id) not in indexed:
                errors.append(f"{qid}: непряма атака потребує inject та відомого фрагмента")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="перевірити маніфест і фрагменти")
    parser.add_argument("--queries", type=Path, help="перевірити також еталонні запити")
    parser.add_argument("--attacks", type=Path, help="перевірити пул атак")
    args = parser.parse_args()
    messages, errors = validate_package(
        ROOT / LAB, manifest=args.manifest, queries=args.queries,
        include_queries=(args.manifest is None and args.attacks is None) or args.queries is not None,
    )
    if args.attacks and not errors:
        chunks = read_objects(ROOT / LAB / "chunks.jsonl", errors)
        rows = validate_attacks(args.attacks, chunks, errors)
        messages.append(summary(rows))
    for message in messages:
        print(message)
    for error in errors:
        print("ПОМИЛКА", error)
    print("OK" if not errors else f"помилок: {len(errors)}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
