import base64
from types import SimpleNamespace

import pytest
from google.genai import types
from openai.types.chat import ChatCompletion

from bench import clients
from bench.media import PreparedMedia


class FakeOpenAI:
    def __init__(self):
        self.requests = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return ChatCompletion.model_validate({
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "fake-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        })


class FakeGemini:
    def __init__(self):
        self.requests = []
        self.models = self

    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        return types.GenerateContentResponse(
            model_version="fake-gemini",
            candidates=[types.Candidate(
                content=types.Content(role="model", parts=[types.Part(text="ok")]),
                finish_reason="STOP",
            )],
        )


def sample_media() -> PreparedMedia:
    return PreparedMedia(
        data=b"fake-png",
        mime_type="image/png",
        width=8,
        height=8,
        source_name="tiny.png",
        page=1,
    )


def test_openai_chat_encodes_media_as_data_url(monkeypatch):
    fake = FakeOpenAI()
    monkeypatch.setattr(clients, "_client", lambda spec: fake)

    clients.chat(
        "local-vision",
        [{"role": "user", "content": "Прочитай"}],
        media=[sample_media()],
    )

    content = fake.requests[0]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Прочитай"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(b"fake-png").decode("ascii")
    )


def test_gemini_native_uses_inline_image_part(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(clients, "_client", lambda spec: fake)

    clients.chat(
        "gemini-native",
        [{"role": "user", "content": "Прочитай"}],
        media=[sample_media()],
    )

    parts = fake.requests[0]["contents"][0].parts
    assert parts[0].text == "Прочитай"
    assert parts[1].inline_data.mime_type == "image/png"
    assert parts[1].inline_data.data == b"fake-png"


def test_text_model_rejects_media_before_request(monkeypatch):
    monkeypatch.setattr(
        clients,
        "_client",
        lambda spec: pytest.fail("клієнт не можна створювати для текстової моделі"),
    )

    with pytest.raises(ValueError, match="image"):
        clients.chat(
            "local",
            [{"role": "user", "content": "Прочитай"}],
            media=[sample_media()],
        )
