import sys
from pathlib import Path

import pytest

from bench.index import fuse_hits, main
from bench.rrf import rrf


def test_rrf_starts_at_rank_one_and_keeps_single_source_candidates():
    assert rrf([["a", "b"]]) == [("a", 1 / 61), ("b", 1 / 62)]
    assert [item for item, _ in rrf([["a", "left"], ["a", "right"]])] == ["a", "left", "right"]


def test_rrf_ties_are_stable_and_distinct_fragments_can_share_document():
    a = {"chunk_id": "a:0", "doc_id": "a", "text": "перша цитата"}
    b = {"chunk_id": "a:10", "doc_id": "a", "text": "друга цитата"}
    assert rrf([["b", "a"], ["a", "b"]]) == rrf([["a", "b"], ["b", "a"]])
    hits = fuse_hits([a, b], [b, a], 2)
    assert [match["text"] for match in hits] == ["перша цитата", "друга цитата"]
    assert [match["rank"] for match in hits] == [1, 2]


def test_index_refuses_parameter_overrides_on_test(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["index", "--backend", "both", "--fuse", "rrf", "--k", "3"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "лише на dev" in capsys.readouterr().err


def test_paired_report_counts_found_and_lost_only_for_matching_cases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report

    def row(filename, identifier, hit, *, fuse=None, tags=()):
        return {
            "_file": filename, "id": identifier, "hit": hit, "tags": tags, "split": "test",
            "params": {"fuse": fuse, "k": 10, "chunks_sha256": "chunks"},
            "config_sha256": "config", "dataset_sha256": "queries", "prompt_sha256": None,
            "error_type": None,
        }

    single, hybrid = "02-single-best.jsonl", "02-rrf.jsonl"
    rows = [
        row(single, "found", False), row(single, "lost", True), row(single, "base-only", True),
        row(single, "absent", True, tags=("absent",)),
        row(hybrid, "found", True, fuse="rrf"), row(hybrid, "lost", False, fuse="rrf"),
        row(hybrid, "absent", False, fuse="rrf", tags=("absent",)),
    ]
    monkeypatch.setattr(report, "load_rows", lambda pattern: rows)
    table = report.block_flips_ret({})
    assert "| 02-rrf.jsonl | 2 | 1/2 |" in table
    assert table.endswith("| 1 | 1 |")

    rows[-1]["config_sha256"] = "other"
    with pytest.raises(SystemExit, match="різні config_sha256"):
        report.block_flips_ret({})
