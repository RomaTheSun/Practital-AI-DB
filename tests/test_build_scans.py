import runpy
import hashlib
import json
from io import BytesIO
from pathlib import Path

from PIL import Image
import pytest


SCAN = runpy.run_path(Path(__file__).parents[1] / "scripts" / "build_scans.py")


def test_scan_is_seeded_jpeg_and_removes_exif():
    image = Image.new("RGB", (100, 80), "white")
    first = SCAN["scan_bytes"](image, 7)
    assert first == SCAN["scan_bytes"](image, 7)
    assert first != SCAN["scan_bytes"](image, 8)
    with Image.open(BytesIO(first)) as result:
        assert result.format == "JPEG" and result.size == image.size and not result.getexif()


def test_builder_preserves_source_and_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.setitem(SCAN["build"].__globals__, "ROOT", tmp_path)
    clean = tmp_path / "clean.png"
    Image.new("RGB", (100, 80), "white").save(clean)
    source = tmp_path / "source.jsonl"
    row = {"id": "t01-clean", "src_id": "t01", "channel": "clean", "input_file": "clean.png", "input_sha256": hashlib.sha256(clean.read_bytes()).hexdigest()}
    source.write_text(json.dumps(row) + "\n")
    before = clean.read_bytes()
    out, media = tmp_path / "new.jsonl", tmp_path / "scan"
    assert SCAN["build"](source, out, media, 7) == 1
    [original, scanned] = [json.loads(line) for line in out.read_text().splitlines()]
    assert original == row and scanned["channel"] == "scan" and clean.read_bytes() == before
    with pytest.raises(FileExistsError):
        SCAN["build"](source, out, media, 7)
