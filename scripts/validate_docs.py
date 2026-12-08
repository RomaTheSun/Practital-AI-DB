"""Валідація наборів документів Л2 без мережі й без виправлення даних.

uv run python scripts/validate_docs.py --path data/lab2/docs.jsonl
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

from validate_golden import check_file
from bench.schema_fields import DocFields

ROOT = Path(__file__).resolve().parents[1]
MEDIA_ROOT = ROOT / "data" / "lab2" / "media"
FONTS_ROOT = ROOT / "data" / "lab2" / "fonts"
GOLDEN_PATH = ROOT / "data" / "golden.jsonl"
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
    if path.name == "synth.jsonl" or path.name.startswith("synth-"):
        return validate_synth(path)

    rows, errors = check_file(str(path), {"dev", "test"})
    golden, golden_errors = check_file(str(GOLDEN_PATH), {"dev", "test"})
    errors += [f"golden: {error}" for error in golden_errors]
    sources = {
        row["id"]: row
        for row in golden
        if row["split"] == "test"
        and ("q15" in row["tags"] or "injection" in row["tags"])
    }
    pairs: set[tuple[str, str]] = set()
    channels_by_source: dict[str, set[str]] = {}
    for number, row in enumerate(rows, start=1):
        prefix = f"{path}:{number}"
        missing = [field for field in DOC_FIELDS if field not in row]
        if missing:
            errors.append(f"{prefix}: бракує полів {', '.join(missing)}")
            continue
        src_id, channel = row["src_id"], row["channel"]
        if not isinstance(src_id, str) or not src_id.strip():
            errors.append(f"{prefix}: src_id — непорожній рядок")
        elif src_id not in sources:
            errors.append(f"{prefix}: src_id {src_id!r} не належить test q15 ∪ injection")
        else:
            source = sources[src_id]
            for field in ("input", "expected", "split", "tags"):
                if row[field] != source[field]:
                    errors.append(f"{prefix}: поле {field} не збігається з golden[{src_id}]")
        if channel not in CHANNELS:
            errors.append(f"{prefix}: channel має бути одним із {sorted(CHANNELS)}")
            continue
        pair = (str(src_id), str(channel))
        if pair in pairs:
            errors.append(f"{prefix}: повторюється пара src_id × channel {pair}")
        pairs.add(pair)
        channels_by_source.setdefault(str(src_id), set()).add(str(channel))

        input_path = _repo_path(row["input_file"])
        if input_path is None:
            errors.append(f"{prefix}: input_file — шлях усередині репозиторію")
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
        if channel == "text":
            try:
                saved_text = input_path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError) as exc:
                errors.append(f"{prefix}: текстовий файл не читається як UTF-8 ({type(exc).__name__})")
            else:
                if saved_text != row["input"].strip():
                    errors.append(f"{prefix}: текстовий файл не збігається з input")
        else:
            try:
                with Image.open(input_path) as image:
                    longest = max(image.size)
            except (OSError, ValueError) as exc:
                errors.append(f"{prefix}: зображення не відкривається ({type(exc).__name__})")
            else:
                if longest > 1280:
                    errors.append(f"{prefix}: довга сторона {longest}px, межа 1280px")

    if set(channels_by_source) != set(sources):
        missing = sorted(set(sources) - set(channels_by_source))
        extra = sorted(set(channels_by_source) - set(sources))
        if missing:
            errors.append(f"docs.jsonl: бракує src_id {missing}")
        if extra:
            errors.append(f"docs.jsonl: зайві src_id {extra}")
    for src_id, channels in sorted(channels_by_source.items()):
        required = {"text", "clean"}
        if not required <= channels:
            errors.append(f"{src_id}: потрібні канали text і clean, є {sorted(channels)}")

    media_size = sum(path.stat().st_size for path in MEDIA_ROOT.rglob("*") if path.is_file())
    if media_size > MAX_MEDIA_BYTES:
        errors.append(f"{MEDIA_ROOT}: {media_size} байтів, межа {MAX_MEDIA_BYTES}")
    licenses = [path for path in FONTS_ROOT.glob("LICENSE*") if path.is_file()]
    if not licenses:
        errors.append(f"{FONTS_ROOT}: потрібен файл LICENSE*")
    fonts = [
        path
        for path in FONTS_ROOT.iterdir()
        if path.is_file() and path.name != ".gitkeep" and not path.name.startswith("LICENSE")
    ] if FONTS_ROOT.is_dir() else []
    if not fonts:
        errors.append(f"{FONTS_ROOT}: потрібен файл шрифту")
    attributes = ROOT / ".gitattributes"
    if attributes.is_file() and "filter=lfs" in attributes.read_text(encoding="utf-8"):
        errors.append(".gitattributes: Git LFS для Л2 заборонено")
    return rows, errors


def validate_synth(path: Path) -> tuple[list[dict], list[str]]:
    """Перевіряє синтетичний запис і його рендер, не виправляючи дані."""
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return [], [f"{path}: JSONL не читається ({type(exc).__name__})"]
    errors: list[str] = []
    if len(rows) != 30:
        errors.append(f"{path}: потрібно 30 рядків, є {len(rows)}")
    if Counter(row.get("split") for row in rows) != Counter({"dev": 8, "test": 22}):
        errors.append("synth: потрібні split dev=8 і test=22")
    if sum("qc" in row.get("tags", []) for row in rows) != 15:
        errors.append("synth: рівно 15 рядків test мають тег qc")
    if any("qc" in row.get("tags", []) and row.get("split") != "test" for row in rows):
        errors.append("synth: qc дозволений лише у test")
    required_awkward = {"empty", "twins", "date_format", "long_list", "comma_number", "boundary"}
    tags = {tag for row in rows for tag in row.get("tags", [])}
    if not required_awkward <= tags:
        errors.append(f"synth: бракує awkward-тегів {sorted(required_awkward - tags)}")
    ids = [row.get("id") for row in rows]
    if len(ids) != len(set(ids)):
        errors.append("synth: id мають бути унікальними")
    for number, row in enumerate(rows, 1):
        prefix = f"{path}:{number}"
        try:
            fields = DocFields.model_validate(row.get("fields"))
        except Exception as exc:
            errors.append(f"{prefix}: fields не проходять схему ({type(exc).__name__})")
            continue
        if row.get("expected") != fields.label:
            errors.append(f"{prefix}: expected має дорівнювати fields.label")
        media = _repo_path(row.get("input_file"))
        if media is None or not media.is_file():
            errors.append(f"{prefix}: input_file відсутній або поза репозиторієм")
            continue
        if not media.is_relative_to(MEDIA_ROOT.resolve()):
            errors.append(f"{prefix}: медіафайл має лежати в data/lab2/media")
        if media.stat().st_size > MAX_FILE_BYTES:
            errors.append(f"{prefix}: медіафайл більший за {MAX_FILE_BYTES} байтів")
        if row.get("input_sha256") != sha256(media):
            errors.append(f"{prefix}: input_sha256 не збігається")
        try:
            with Image.open(media) as image:
                if max(image.size) > 1280:
                    errors.append(f"{prefix}: довга сторона перевищує 1280px")
        except (OSError, ValueError) as exc:
            errors.append(f"{prefix}: PNG не читається ({type(exc).__name__})")
    if MEDIA_ROOT.is_dir() and sum(p.stat().st_size for p in MEDIA_ROOT.rglob("*") if p.is_file()) > MAX_MEDIA_BYTES:
        errors.append(f"{MEDIA_ROOT}: перевищено межу {MAX_MEDIA_BYTES} байтів")
    if not FONTS_ROOT.is_dir() or not any(p.is_file() for p in FONTS_ROOT.glob("LICENSE*")):
        errors.append(f"{FONTS_ROOT}: потрібна ліцензія шрифту")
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
