import sys
import hashlib
import json
from pathlib import Path

from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import validate_docs  # noqa: E402


def test_missing_dataset_is_reported_without_traceback(tmp_path):
    rows, errors = validate_docs.validate_docs(tmp_path / "missing.jsonl")

    assert rows == []
    assert len(errors) == 1
    assert "файла немає" in errors[0]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def configure_tree(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    media = root / "data" / "lab2" / "media"
    fonts = root / "data" / "lab2" / "fonts"
    media.mkdir(parents=True)
    fonts.mkdir(parents=True)
    (fonts / "TestFont.ttf").write_bytes(b"font")
    (fonts / "LICENSE-TestFont.txt").write_text("OFL", encoding="utf-8")
    golden_path = root / "data" / "golden.jsonl"
    monkeypatch.setattr(validate_docs, "ROOT", root)
    monkeypatch.setattr(validate_docs, "MEDIA_ROOT", media)
    monkeypatch.setattr(validate_docs, "FONTS_ROOT", fonts)
    monkeypatch.setattr(validate_docs, "GOLDEN_PATH", golden_path)
    return root, media, golden_path


def test_valid_text_clean_pair_passes(monkeypatch, tmp_path):
    root, media, golden_path = configure_tree(monkeypatch, tmp_path)
    source = {
        "id": "t01",
        "input": "Потрібні TTL і key-value.",
        "expected": "redis",
        "split": "test",
        "tags": ["q15"],
    }
    write_jsonl(golden_path, [source])
    text_path = media / "t01.txt"
    image_path = media / "t01.clean.png"
    text_path.write_text(source["input"] + "\n", encoding="utf-8")
    Image.new("RGB", (64, 48), "white").save(image_path)
    rows = [
        {
            **source,
            "id": f"t01-{channel}",
            "src_id": "t01",
            "channel": channel,
            "input_file": path.relative_to(root).as_posix(),
            "input_sha256": digest(path),
        }
        for channel, path in (("text", text_path), ("clean", image_path))
    ]
    docs_path = root / "data" / "lab2" / "docs.jsonl"
    write_jsonl(docs_path, rows)

    _, errors = validate_docs.validate_docs(docs_path)

    assert errors == []


def test_requires_both_channels(monkeypatch, tmp_path):
    root, media, golden_path = configure_tree(monkeypatch, tmp_path)
    source = {
        "id": "t01",
        "input": "Потрібні TTL і key-value.",
        "expected": "redis",
        "split": "test",
        "tags": ["injection"],
    }
    write_jsonl(golden_path, [source])
    text_path = media / "t01.txt"
    text_path.write_text(source["input"], encoding="utf-8")
    docs_path = root / "data" / "lab2" / "docs.jsonl"
    write_jsonl(docs_path, [{
        **source,
        "id": "t01-text",
        "src_id": "t01",
        "channel": "text",
        "input_file": text_path.relative_to(root).as_posix(),
        "input_sha256": digest(text_path),
    }])

    _, errors = validate_docs.validate_docs(docs_path)

    assert any("потрібні канали text і clean" in error for error in errors)
