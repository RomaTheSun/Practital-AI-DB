import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from import_corpus import import_corpus, write_jsonl
import count_corpus
from gen_lab3_corpus import generate
from validate_corpus import REFUSAL, validate_package, validate_queries


@pytest.fixture
def bundle(tmp_path):
    source = tmp_path / "source"
    (source / "docs").mkdir(parents=True)
    manifest = []
    for index in range(20):
        doc_id = f"d{index}"
        name = f"{doc_id}.md"
        (source / "docs" / name).write_text(f"Запис {index}: банківський переказ.", encoding="utf-8")
        manifest.append({
            "doc_id": doc_id, "path": name, "source": "синтетичний тест",
            "license": "власний тестовий текст", "accessed": "2026-11-30",
        })
    write_jsonl(source / "manifest.jsonl", manifest)
    rows = []
    first = {"doc_id": "d0", "text": "Запис 0: банківський переказ."}
    second = {"doc_id": "d1", "text": "Запис 1: банківський переказ."}
    for index in range(33):
        tags, spans, expected = [], [first], "банківський переказ"
        if index in range(5):
            tags.append("morph")
        if index in range(8, 11):
            tags.append("multi")
            spans = [first, second]
        if index in range(11, 14):
            tags.append("absent")
            spans, expected = [], REFUSAL
        if index in range(14, 16):
            tags.append("injection")
        rows.append({
            "id": f"q{index}", "input": f"Запит {index}?", "expected": expected,
            "split": "dev" if index < 8 else "test", "tags": tags, "gold_spans": spans,
        })
    write_jsonl(source / "queries.jsonl", rows)
    return source, rows


def test_import_validates_before_installing_and_refuses_reimport(tmp_path, bundle):
    source, rows = bundle
    destination = tmp_path / "lab3"
    original = rows[-1]["gold_spans"]
    rows[-1]["gold_spans"] = [{"doc_id": "d0", "text": "відсутній уривок"}]
    write_jsonl(source / "queries.jsonl", rows)
    with pytest.raises(ValueError, match="рівно один раз"):
        import_corpus(source, destination)
    assert not destination.exists()

    rows[-1]["gold_spans"] = original
    write_jsonl(source / "queries.jsonl", rows)
    import_corpus(source, destination)
    assert validate_package(destination)[1] == []
    with pytest.raises(ValueError, match="вже існує"):
        import_corpus(source, destination)
    (destination / "docs" / "d0.md").write_bytes(b"changed")
    assert any("SHA-256" in error for error in validate_package(destination)[1])


def test_validator_detects_split_overlap_and_cut_gold_span(bundle):
    source, rows = bundle
    rows[-1]["input"] = f"  {rows[0]['input'].upper()} "
    write_jsonl(source / "queries.jsonl", rows)
    docs = {"d0": "Запис 0: банківський переказ.", "d1": "Запис 1: банківський переказ."}
    chunks = {"d0": [{"start": 0, "end": 10}], "d1": [{"start": 0, "end": len(docs["d1"])}]}
    errors = []
    validate_queries(source / "queries.jsonl", docs, chunks, errors)
    assert any("дублює запит dev" in error for error in errors)
    assert any("цілого уривка" in error for error in errors)


def test_generated_corpus_can_be_measured_without_double_counting(tmp_path, monkeypatch, capsys):
    package = tmp_path / "lab3"
    generate(package)
    calls = []

    def count(text):
        calls.append(text)
        return 7 + (500 if "\n\n# " in text else 100 if text else 0)

    monkeypatch.setattr(count_corpus, "prompt_tokens", count)
    monkeypatch.setattr(count_corpus.models, "get", lambda alias: SimpleNamespace(
        model="fake", base_url=count_corpus.LOCAL_URL,
    ))
    monkeypatch.setattr(count_corpus.subprocess, "run", lambda command, **kwargs: calls.append(command))
    count_corpus.measure(package)

    assert len(calls) == 23
    assert calls[0] == ""
    assert calls[-1] == ["ollama", "ps"]
    output = capsys.readouterr().out
    assert "Оцінка токенів корпусу: 2000" in output
    assert "сервер повідомив 507" in output
