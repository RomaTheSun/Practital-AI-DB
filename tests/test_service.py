"""Офлайн-перевірка єдиної точки входу сервісу для зображення."""
from PIL import Image

from bench import clients, service
from bench.schema_fields import DocFields


def test_extract_sends_image_and_returns_verified_fields(tmp_path, monkeypatch):
    path = tmp_path / "input.png"
    Image.new("RGB", (16, 12), "white").save(path)
    expected = {"doc_no": "IN-1234", "total": 42, "issued_on": "2026-01-01", "items": [{"name": "кабель", "qty": 1}], "note": None, "label": "redis"}
    calls = []

    def fake_chat(alias, messages, **kwargs):
        calls.append(kwargs)
        parsed = DocFields.model_validate(expected)
        return clients.Turn(parsed.model_dump_json(), parsed, True, [], clients.Usage(), "stop", 1, "fake", {})

    monkeypatch.setattr(clients, "chat", fake_chat)
    result = service.extract(path, model="local-vision", channel="clean")

    assert len(calls) == 1 and len(calls[0]["media"]) == 1
    assert calls[0]["media"][0].mime_type == "image/png"
    assert result["parsed"] == expected and result["violations"] == []
    assert result["repair_attempted"] is False
