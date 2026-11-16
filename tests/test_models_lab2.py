from bench import models


def test_local_vision_4b_is_a_separate_reproducible_model_spec(monkeypatch):
    monkeypatch.setenv("LOCAL_VISION_MODEL", "not-used-for-fixed-alias")

    spec = models.get("local-vision-4b")

    assert spec.model == "bonsai-2:4b"
    assert spec.num_ctx == 4096
    assert spec.caps["image"] is True
