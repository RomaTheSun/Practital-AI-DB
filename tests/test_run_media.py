import json
from pathlib import Path

import pytest
from PIL import Image

from bench import data, models, prompts, run


PROMPT = """version: lab2-test

## system
Класифікуй.

## user
<document>
<<input>>
</document>
"""


def prompt(tmp_path: Path) -> prompts.Prompt:
    path = tmp_path / "prompt.md"
    path.write_text(PROMPT, encoding="utf-8")
    return prompts.load_prompt(path)


def test_text_channel_keeps_source_text(tmp_path):
    example = data.Example(
        "t01-text",
        "Потрібні TTL і key-value.",
        "redis",
        "test",
        ["q15"],
        src_id="t01",
        channel="text",
    )

    messages, prepared = run.request_input(example, prompt(tmp_path), [])

    assert "TTL і key-value" in messages[1]["content"]
    assert prepared is None


def test_clean_channel_hides_source_text_and_loads_image(tmp_path):
    image_path = tmp_path / "t01.clean.png"
    Image.new("RGB", (32, 24), "white").save(image_path)
    example = data.Example(
        "t01-clean",
        "Потрібні TTL і key-value.",
        "redis",
        "test",
        ["q15"],
        src_id="t01",
        channel="clean",
        input_file=str(image_path),
    )

    messages, prepared = run.request_input(example, prompt(tmp_path), [])

    assert "TTL і key-value" not in messages[1]["content"]
    assert "прикріпленому зображенні" in messages[1]["content"]
    assert prepared and prepared[0].source_name == image_path.name


def test_text_model_preflight_stops_before_output(tmp_path):
    with pytest.raises(SystemExit, match=r"caps\['image'\]"):
        run.ensure_channel_supported(models.get("local"), "clean", None)


def test_lab2_jsonl_loads_channel_fields(tmp_path):
    path = tmp_path / "docs.jsonl"
    path.write_text(json.dumps({
        "id": "t01-clean",
        "input": "x",
        "expected": "redis",
        "split": "test",
        "tags": ["q15"],
        "src_id": "t01",
        "channel": "clean",
        "input_file": "data/lab2/media/t01.clean.png",
        "input_sha256": "abc",
    }) + "\n", encoding="utf-8")

    [example] = data.load_jsonl(path)

    assert example.src_id == "t01" and example.channel == "clean"
    assert data.select([example], channel="clean") == [example]


def test_no_dotenv_flag_skips_secret_file(tmp_path, monkeypatch):
    called = False

    def forbidden_dotenv(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(run, "load_dotenv", forbidden_dotenv)
    monkeypatch.setattr(run, "ensure_channel_supported", lambda *args: None)
    monkeypatch.setattr(run, "data", data)
    with pytest.raises(FileNotFoundError):
        run.main(["--no-dotenv", "--prompt", str(tmp_path / "missing.md"), "--model", "local"])
    assert called is False
