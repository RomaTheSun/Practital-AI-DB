import json
import re
from argparse import Namespace
from pathlib import Path

import pytest

from bench import answer as service
from bench import data
from bench.clients import Turn, Usage

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_baseline_examples_match_only_dev(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from gen_lab3_corpus import make_queries

    dataset = {row["id"]: row for row in make_queries()}
    overlay = service.OVERLAYS["prompting"].read_text(encoding="utf-8")
    examples = re.findall(r"^### (q\d+)\n(\{.*\})$", overlay, re.M)
    assert len(examples) == 8
    assert {identifier for identifier, _ in examples} == {
        row["id"] for row in dataset.values() if row["split"] == "dev"
    }
    for identifier, encoded in examples:
        expected = dataset[identifier]
        assert json.loads(encoded) == {"query": expected["input"], "answer": expected["expected"], "citations": []}
    assert not any(row["input"] in overlay for row in dataset.values() if row["split"] == "test")


def test_prompting_calls_generator_without_index_or_gold(tmp_path, monkeypatch):
    queries = tmp_path / "queries.jsonl"
    out = tmp_path / "lines.jsonl"
    missing = tmp_path / "missing"
    data.append_row(queries, {
        "id": "q", "input": "коли?", "expected": "еталон-77", "split": "test", "tags": [],
        "gold_spans": [{"doc_id": "d", "text": "золотий уривок-88"}],
    })
    seen = []

    def generate(system, user):
        assert "еталон-77" not in system + user
        assert "золотий уривок-88" not in system + user
        assert json.loads(user) == {"query": "коли?", "fragments": []}
        seen.append(True)
        return Turn('{"answer":"еталон-77","citations":[]}', None, None, [], Usage(4, 2), "stop", 1, "fake", None)

    monkeypatch.setattr(service, "generate_turn", generate)
    assert service.run_batch(Namespace(
        queries=queries, out=out, chunks=missing, db=missing, attacks=None, core=service.CORE,
        overlay=None, split="test", qid=None, line="prompting", retrieval="lex", limit=None, resume=False,
    )) == 0
    row, = data.read_rows(out)
    assert seen == [True]
    assert row["correct"] and row["citation_valid"] is None and row["hit"] is None
    assert row["retrieved"] == [] and row["adapter_sha256"] is None
    assert row["core_prompt_sha256"] == data.sha256_file(service.CORE)


def test_line_report_checks_protocol_and_pairs_absent(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import report

    def row(line, identifier, correct, *, absent=False):
        return {
            "_file": f"04-{line}.jsonl", "split": "test", "line": line, "id": identifier,
            "status": "refused" if absent and correct else "unsupported",
            "tags": ["absent"] if absent else [], "citation_valid": None,
            "correct": correct, "dataset_sha256": "dataset", "prompt_sha256": line,
            "core_prompt_sha256": "core", "model_requested": "model", "config_sha256": "config",
            "params": {}, "latency_ms": 10, "error_type": None,
        }

    rows = [
        row("prompting", "absent", False, absent=True), row("prompting", "q", True),
        row("rag", "absent", True, absent=True), row("rag", "q", False),
        row("rag", "candidate-only", True),
    ]
    monkeypatch.setattr(report, "load_rows", lambda _: rows)
    assert "| prompting | 2 | 1/2 |" in report.block_lines({})
    assert "| prompting → rag | absent | 1 | 0/1 |" in report.block_lines_flips({})
    rows[-1]["core_prompt_sha256"] = "changed"
    with pytest.raises(SystemExit, match="різні набори, ядра"):
        report.block_lines_flips({})


def test_final_verdict_uses_common_cases_and_spots_overlap(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import report

    baseline = {str(i): {"tags": ["absent"] if i < 3 else [], "correct": False} for i in range(25)}
    rag = {identifier: {**row, "correct": True} for identifier, row in baseline.items()}
    rag["extra"] = {"correct": True}
    monkeypatch.setattr(report, "rows_by_line", lambda: {"prompting": baseline, "rag": rag})
    text = report.block_lab3_verdicts({})
    lines = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| Г-")}
    assert "| 25 | 0/25 |" in lines["Г-1"] and "підтверджено" in lines["Г-1"]
    assert "| 3 | 0/3 |" in lines["Г-2"] and "недостатньо даних" in lines["Г-2"]
