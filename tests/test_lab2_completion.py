import json
import runpy
from pathlib import Path
from types import SimpleNamespace

from bench import clients, run, service, verify
from bench.schema_fields import DocFields


FIELDS = {"doc_no": "IN-1000", "total": 1.0, "issued_on": "2026-01-01", "items": [{"name": "x", "qty": 2}], "note": None, "label": "redis"}


def test_service_repairs_once_with_text_only_violations(tmp_path, monkeypatch):
    source = tmp_path / "document.txt"
    source.write_text("private document", encoding="utf-8")
    calls = []

    def fake_chat(alias, messages, **kwargs):
        calls.append((messages, kwargs))
        values = FIELDS if len(calls) == 1 else {**FIELDS, "total": 3.0}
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


def test_repair_message_is_json_text_without_source():
    messages = verify.repair_messages({"doc_no": "bad"}, verify.verify({"doc_no": "bad"}))
    assert json.loads(messages[1]["content"])["parsed"] == {"doc_no": "bad"}


def test_runner_attempts_one_repair_for_invalid_schema(tmp_path, monkeypatch):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"id": "s1", "input": "secret source", "expected": "redis", "split": "test", "tags": [], "fields": FIELDS}) + "\n")
    prompt = tmp_path / "prompt.md"
    prompt.write_text("version: test\n\n## system\nExtract\n\n## user\n<<input>>\n")
    out = tmp_path / "out.jsonl"
    calls = []

    def fake_chat(alias, messages, **kwargs):
        calls.append((messages, kwargs))
        parsed = None if len(calls) == 1 else DocFields.model_validate(FIELDS)
        return clients.Turn("bad" if parsed is None else parsed.model_dump_json(), parsed, parsed is not None, [], clients.Usage(), "stop", 1, "fake", {})

    monkeypatch.setattr(clients, "chat", fake_chat)
    run.main(["--no-dotenv", "--verify", "--mode", "B", "--model", "local", "--data", str(source), "--prompt", str(prompt), "--out", str(out)])
    row = json.loads(out.read_text())
    assert row["repair_attempted"] is True and row["initial_output_raw"] == "bad"
    assert len(calls) == 2 and "secret source" not in str(calls[1][0])
    assert calls[1][1]["max_tokens"] == 512 and calls[1][1]["timeout"] == 60.0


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
