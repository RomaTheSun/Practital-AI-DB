from bench import models


def test_local_vision_4b_is_a_separate_reproducible_model_spec(monkeypatch):
    monkeypatch.setenv("LOCAL_VISION_MODEL", "not-used-for-fixed-alias")

    spec = models.get("local-vision-4b")

    assert spec.model == "bonsai-2:4b"
    assert spec.num_ctx == 4096
    assert spec.caps["image"] is True


def test_gemini_lite_is_distinct_native_image_model():
    spec = models.get("gemini-native-lite")
    assert spec.api == "gemini_native"
    assert spec.model == "gemini-3.5-flash-lite" and spec.caps["image"] is True
    assert spec.key_env == "GEMINI_API_KEY"
    assert models.get("gemini-native").model == "gemini-3.8-flash"
