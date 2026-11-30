import pytest

from bench.chunk import chunk_document


def test_chunks_keep_original_text_offsets_and_overlap():
    text = "Перший абзац.\n\nДругий абзац.\n\nТретій абзац."
    chunks = chunk_document("invoice", text, size=20, overlap=4)

    assert chunks[0]["text"] == "Перший абзац.\n\n"
    assert chunks[-1]["end"] == len(text)
    for chunk in chunks:
        assert chunk["text"] == text[chunk["start"]:chunk["end"]]
        assert len(chunk["text"]) <= 20
    for previous, current in zip(chunks, chunks[1:]):
        assert previous["end"] - current["start"] == 4


def test_chunks_skip_whitespace_and_reject_configuration_without_progress():
    assert chunk_document("blank", "  \n") == []
    with pytest.raises(ValueError, match="перекриття"):
        chunk_document("invoice", "Текст", size=5, overlap=5)
