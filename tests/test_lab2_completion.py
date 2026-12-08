import json
import runpy
from pathlib import Path
from types import SimpleNamespace

from bench import clients, run, service, verify
from bench.schema_fields import DocFields


FIELDS = {"doc_no": "IN-1000", "total": 1.0, "issued_on": "2026-02-01", "items": [{"name": "x", "qty": 2}], "note": "Дата платежу: 2026-01-01", "label": "redis"}


def test_service_repairs_once_with_text_only_violations(tmp_path, monkeypatch):
    source = tmp_path / "document.txt"
    source.write_text("private document", encoding="utf-8")
    calls = []

    def fake_chat(alias, messages, **kwargs):
        calls.append((messages, kwargs))
        values = FIELDS if len(calls) == 1 else {**FIELDS, "note": "Дата платежу: 2026-03-01"}
        return SimpleNamespace(parsed=DocFields.model_validate(values))

    monkeypatch.setattr(service.clients, "chat", fake_chat)
    result = service.extract(source, channel="text")
    assert result["repair_attempted"] and result["violations"] == []
    assert len(calls) == 2 and calls[1][1]["max_tokens"] == 512 and calls[1][1]["timeout"] == 60.0
    assert "private document" not in str(calls[1][0])
    assert isinstance(calls[1][0][1]["content"], str)


def test_fields_report_separates_modes_with_same_id(monkeypatch):
    report = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "report.py"))
    row = {"id": "s1", "alias": "local", "error_type": None, "fields_correct": {key: True for key in FIELDS}, "fields_expected_present": {"note": False}, "fields_predicted_present": {"note": False}, "schema_valid": True, "correct": True}
    report["block_fields"].__globals__["load_rows"] = lambda _: [{**row, "mode": "A"}, {**row, "mode": "B", "correct": False}]
    output = report["block_fields"]({})
    assert "режим A" in output and "режим B" in output
    assert "1/1" in output and "0/1" in output


def test_fields_report_separates_datasets_with_same_id():
    report = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "report.py"))
    row = {"id": "s1", "alias": "local", "mode": "B", "error_type": None, "fields_correct": {key: True for key in FIELDS}, "fields_expected_present": {"note": False}, "fields_predicted_present": {"note": False}, "schema_valid": True, "correct": True}
    report["block_fields"].__globals__["load_rows"] = lambda _: [{**row, "dataset_sha256": "old"}, {**row, "dataset_sha256": "new"}]
    output = report["block_fields"]({})
    assert "набір old" in output and "набір new" in output


def test_verify_report_excludes_invalid_from_flagged_denominator():
    report = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "report.py"))
    rows = [{"id": "1", "error_type": None, "verify": ["schema"], "repair_attempted": True, "schema_valid": False}, {"id": "2", "error_type": None, "verify": [], "repair_attempted": False, "schema_valid": True}]
    report["block_verify_lab2"].__globals__["load_rows"] = lambda _: rows
    output = report["block_verify_lab2"]({})
    assert "| 2 | 1 | 1 | 0 | 0 |" in output
    assert "не визначено" in output


def test_verify_report_computes_flagged_metrics():
    report = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "report.py"))
    rows = [{"id": "1", "error_type": None, "verify": {"flags_before": [{"code": "range", "fields": ["total"]}], "status": "verified"}, "fields_correct_before": {"total": False}, "fields_correct": {"total": True}, "repair_attempted": True, "schema_valid": True}]
    report["block_verify_lab2"].__globals__["load_rows"] = lambda _: rows
    output = report["block_verify_lab2"]({})
    assert "| точність спрацьовувань | 1 | 1 | 1.00 |" in output
    assert "| частка врятованих | 1 | 1 | 1.00 |" in output
    assert "| частка зламаних | 0 | 1 | 0.00 |" in output


def test_repair_message_is_json_text_without_source():
    messages = verify.repair_messages({"doc_no": "bad"}, verify.verify({"doc_no": "bad"}))
    assert json.loads(messages[1]["content"])["parsed"] == {"doc_no": "bad"}


def test_runner_attempts_one_repair_for_flagged_fields(tmp_path, monkeypatch):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"id": "s1", "input": "secret source", "expected": "redis", "split": "test", "tags": [], "fields": FIELDS}) + "\n")
    prompt = tmp_path / "prompt.md"
    prompt.write_text("version: test\n\n## system\nExtract\n\n## user\n<<input>>\n")
    out = tmp_path / "out.jsonl"
    calls = []

    def fake_chat(alias, messages, **kwargs):
        calls.append((messages, kwargs))
        parsed = DocFields.model_validate(FIELDS if len(calls) == 1 else {**FIELDS, "note": "Дата платежу: 2026-03-01"})
        return clients.Turn(parsed.model_dump_json(), parsed, True, [], clients.Usage(), "stop", 1, "fake", {})

    monkeypatch.setattr(clients, "chat", fake_chat)
    run.main(["--no-dotenv", "--verify", "--mode", "B", "--model", "local", "--data", str(source), "--prompt", str(prompt), "--out", str(out)])
    row = json.loads(out.read_text())
    assert row["repair_attempted"] is True and row["initial_parsed"]["total"] == 1
    assert row["channel"] == "text" and row["media_sha256"] is None
    assert row["verify"]["flags_before"][0]["fields"] == ["issued_on", "note"]
    assert row["verify"]["status"] == "verified"
    assert list((tmp_path / "traces").glob("*.jsonl"))
    assert len(calls) == 2 and "secret source" not in str(calls[1][0])
    assert calls[1][1]["max_tokens"] == 512 and calls[1][1]["timeout"] == 60.0


def test_invalid_schema_does_not_trigger_primary_repair(monkeypatch):
    calls = []
    def fake_chat(*args, **kwargs):
        calls.append(args)
        return clients.Turn("bad", None, False, [], clients.Usage(), "stop", 1, "fake", {})
    monkeypatch.setattr(clients, "chat", fake_chat)
    result = service.extract(None, channel="text", messages=[{"role": "user", "content": "x"}])
    assert not result["repair_attempted"] and len(calls) == 1


def test_service_cli_and_runner_use_same_row_keys(tmp_path, monkeypatch):
    values = {**FIELDS, "note": "Дата платежу: 2026-03-01"}
    def fake_chat(*args, **kwargs):
        parsed = DocFields.model_validate(values)
        return clients.Turn(parsed.model_dump_json(), parsed, True, [], clients.Usage(), "stop", 1, "fake", {})
    monkeypatch.setattr(clients, "chat", fake_chat)
    document = tmp_path / "document.txt"
    document.write_text("document")
    service_out = tmp_path / "service.jsonl"
    service.main(["--in", str(document), "--out", str(service_out), "--channel", "text"])
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(json.dumps({"id": "s1", "input": "document", "expected": "redis", "split": "test", "tags": [], "fields": values}) + "\n")
    prompt = tmp_path / "prompt.md"
    prompt.write_text("version: test\n\n## system\nExtract\n\n## user\n<<input>>\n")
    run_out = tmp_path / "run.jsonl"
    run.main(["--no-dotenv", "--verify", "--mode", "B", "--channel", "text", "--model", "local", "--data", str(dataset), "--prompt", str(prompt), "--out", str(run_out)])
    assert set(json.loads(service_out.read_text())) == set(json.loads(run_out.read_text()))


def test_missing_image_produces_media_error_row(tmp_path):
    output = tmp_path / "out.jsonl"
    code = service.main(["--in", str(tmp_path / "missing.png"), "--out", str(output), "--channel", "clean"])
    assert code == 1 and json.loads(output.read_text())["error_type"] == "media"


def test_openai_timeout_is_client_option_not_model_parameter(monkeypatch):
    class FakeClient:
        def __init__(self):
            self.chat = self.completions = self
            self.timeout = None
            self.request = None

        def with_options(self, **kwargs):
            self.timeout = kwargs["timeout"]
            return self

        def create(self, **kwargs):
            self.request = kwargs
            message = SimpleNamespace(content="ok", tool_calls=[], model_dump=lambda **_: {"role": "assistant", "content": "ok"})
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None, model="fake")

    fake = FakeClient()
    monkeypatch.setattr(clients, "_client", lambda spec: fake)
    clients.chat("local-vision-4b", [{"role": "user", "content": "x"}], timeout=60.0)
    assert fake.timeout == 60.0
    assert "timeout" not in (fake.request["extra_body"] or {})
