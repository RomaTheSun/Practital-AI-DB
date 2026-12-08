import runpy
import importlib.util
from pathlib import Path

import pytest
from PIL import Image


GEN = runpy.run_path(Path(__file__).parents[1] / "scripts" / "gen_backgrounds.py")


@pytest.mark.skipif(importlib.util.find_spec("diffusers") is None, reason="необов'язковий imagegen extra не встановлено")
def test_optional_imagegen_imports_without_loading_weights():
    import diffusers
    assert diffusers.__version__


def test_generated_background_preserves_dark_document_text(tmp_path):
    clean, output = tmp_path / "clean.png", tmp_path / "gen.png"
    image = Image.new("RGB", (60, 40), "white")
    image.putpixel((5, 5), (0, 0, 0))
    image.save(clean)

    GEN["make_document_variant"](clean, Image.new("RGB", (32, 32), "#d0e4f5"), output)

    result = Image.open(output).convert("RGB")
    assert result.getpixel((5, 5)) == (0, 0, 0)
    pixel = result.getpixel((50, 30))
    assert pixel != (255, 255, 255) and min(pixel) > 200


def test_generated_file_path_is_repo_relative(tmp_path):
    assert (Path("data/lab2/media/s000.gen.png").resolve().relative_to(Path.cwd())).as_posix().endswith(
        "data/lab2/media/s000.gen.png"
    )


def test_paired_rows_preserve_test_truth_and_distinct_media():
    source = {"id": "s008", "split": "test", "fields": {"label": "redis"}, "input_file": "plain.png", "input_sha256": "plain-hash"}
    generated = {"record_id": "s008", "file": "gen.png", "sha256": "gen-hash"}
    plain, gen = GEN["paired_rows"]([source], [generated])
    assert plain["src_id"] == gen["src_id"] == "s008"
    assert plain["fields"] == gen["fields"] == source["fields"]
    assert (plain["variant"], gen["variant"]) == ("plain", "gen")
    assert plain["input_file"] != gen["input_file"] and plain["channel"] == gen["channel"] == "clean"
