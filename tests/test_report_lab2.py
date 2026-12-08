import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import report  # noqa: E402


def row(alias, channel, src_id, correct, latency=100):
    return {
        "_file": f"02-{channel}-{alias}.jsonl",
        "id": f"{src_id}-{channel}",
        "src_id": src_id,
        "alias": alias,
        "channel": channel,
        "model_requested": f"model-{alias}",
        "correct": correct,
        "latency_ms": latency,
        "input_tokens": 20,
        "error_type": None,
    }


def test_modality_table_has_wilson_interval_and_latency():
    markdown = report.modality_table([
        row("local-vision", "clean", "a", True, 120),
        row("local-vision", "clean", "b", False, 80),
    ])

    assert "local-vision" in markdown
    assert "| clean | 2 | 0.50 |" in markdown
    assert "[0.09; 0.91]" in markdown
    assert "| 100 | 20.0 |" in markdown


def test_modality_flips_are_paired_by_src_id():
    markdown = report.modality_flips_table([
        row("local-vision", "text", "a", False),
        row("local-vision", "text", "b", True),
        row("local-vision", "clean", "a", True),
        row("local-vision", "clean", "b", False),
        row("local-vision", "clean", "only-clean", True),
    ])

    assert "text → clean" in markdown
    assert "| 2 | 1 | 1 |" in markdown


def test_fields_block_reports_each_field_and_optional_metrics(monkeypatch):
    rows = [row("local", "text", "a", True), row("local", "text", "b", False)]
    for item in rows:
        item.update(fields_correct={"doc_no": True, "total": True, "issued_on": True, "items": True, "note": item["correct"], "label": True}, fields_expected_present={"note": True}, fields_predicted_present={"note": True}, schema_valid=True)
    monkeypatch.setattr(report, "load_rows", lambda pattern: rows)
    markdown = report.block_fields({})
    assert "doc_no" in markdown and "note" in markdown and "P=0.50; R=0.50" in markdown


def test_gen_report_uses_only_paired_sources(monkeypatch):
    rows = [{"alias": "local", "variant": "plain", "src_id": "a", "correct": False, "error_type": None}, {"alias": "local", "variant": "gen", "src_id": "a", "correct": True, "error_type": None}, {"alias": "local", "variant": "gen", "src_id": "b", "correct": True, "error_type": None}]
    monkeypatch.setattr(report, "load_rows", lambda _: rows)
    output = report.block_gen({})
    assert "| local | gen | 2 | 1.00 |" in output
    assert "| 1 | 1 | 0 |" in output


def test_modality_flips_can_use_a_distinct_report_marker(tmp_path, monkeypatch):
    import sys
    path = tmp_path / "report.md"
    path.write_text("<!-- report:begin flips -->\nold\n<!-- report:end -->\n")
    monkeypatch.setitem(report.BLOCKS, "mod_flips", (str(path), lambda _: "new", "flips"))
    monkeypatch.setattr(sys, "argv", ["report.py", "mod_flips"])
    report.main()
    assert "<!-- report:begin flips -->\nnew\n<!-- report:end -->" in path.read_text()
