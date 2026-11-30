import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from bench.embed import EmbeddingError
from bench.index import build_dense, build_lex, morph_row, retrieve_dense, retrieve_lex, score_retrieval


@pytest.fixture
def conn():
    with closing(sqlite3.connect(":memory:")) as connection:
        yield connection


CHUNKS = [
    {"doc_id": "a", "chunk_id": "a:0", "text": "Погодження погодження погодження рахунку."},
    {"doc_id": "b", "chunk_id": "b:0", "text": "Для погоджень закрито чергу."},
    {"doc_id": "c", "chunk_id": "c:0", "text": "Ручне погодження."},
]


def test_lex_modes_use_bm25_and_literal_queries(conn):
    build_lex(conn, CHUNKS)
    exact = retrieve_lex(conn, 'погодження ")', "exact", 10)
    assert len(exact) == 2
    assert exact[0]["score"] <= exact[1]["score"] < 0
    assert morph_row(conn, "prefix")["forms"] == ["погодження", "погоджень"]
    assert morph_row(conn, "trigram")["matches"] == 3
    assert morph_row(conn, "trigram")["index_bytes"] > 0


def test_dense_checks_model_and_vector_dimension_before_search(conn):
    def fake(texts, model):
        return [[float(len(text)), 1.0] for text in texts]

    assert build_dense(conn, CHUNKS, "fake", embedder=fake) == 2
    assert retrieve_dense(conn, CHUNKS[1]["text"], "fake", 2, embedder=fake)[0]["doc_id"] == "b"
    with pytest.raises(ValueError, match="побудовано для fake"):
        retrieve_dense(conn, "запит", "other", 1, embedder=fake)
    with pytest.raises(ValueError, match="розмірності 2"):
        retrieve_dense(conn, "запит", "fake", 1, embedder=lambda texts, model: [[1.0]])


def test_scoring_skips_absent_and_requires_matching_document():
    span = {"doc_id": "b", "text": "закрито чергу"}
    query = {"tags": ["multi"], "gold_spans": [span, {"doc_id": "a", "text": "рахунку"}]}
    assert score_retrieval({"tags": ["absent"]}, CHUNKS, CHUNKS) == {}
    assert score_retrieval(query, [{"doc_id": "a", "text": span["text"]}], CHUNKS)["hit"] is False
    score = score_retrieval(query, [CHUNKS[2], CHUNKS[1]], CHUNKS)
    assert score["hit"] and not score["all_spans"]
    assert score["recall"] == score["reciprocal_rank"] == 0.5
    assert 0 < score["ndcg10"] < 1


def test_embedding_probe_distinguishes_context_from_missing_model(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from probe_embed_window import UNIT, probe

    def fake(texts, model):
        if len(texts[0]) > 41 * len(UNIT):
            raise EmbeddingError("the input length exceeds the context length", 413)

    assert probe("fake", fake) == (41 * len(UNIT), 42 * len(UNIT), "the input length exceeds the context length")

    def missing(texts, model):
        raise EmbeddingError("model not found", 404)

    with pytest.raises(EmbeddingError, match="model not found"):
        probe("fake", missing)


def test_retrieval_report_excludes_absent_from_denominator(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report

    common = {
        "_file": "01-dense.jsonl", "error_type": None, "mode": "retrieval", "split": "test",
        "dataset_sha256": "a" * 64,
        "params": {"backend": "dense", "mode": None, "embed_model": "fake", "k": 10, "dim": 2},
    }
    rows = [
        {**common, "id": "absent", "tags": ["absent"]},
        {**common, "id": "morph", "tags": ["morph"], "hit": True, "all_spans": True,
         "recall": 1, "reciprocal_rank": 1, "ndcg10": 1},
    ]
    monkeypatch.setattr(report, "load_rows", lambda pattern: rows)

    assert "| всі | 1 | 1/1 |" in report.block_retrieval({})
