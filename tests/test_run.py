import json
from pathlib import Path

from bench import agent_loop, clients, run

PROMPT = "version: v0\n\n## system\nТест.\n\n## user\n<<input>>\n"


def make_files(tmp_path: Path) -> tuple[str, str]:
    rows = [{"id": f"t{i:02d}", "input": f"вхід {i}", "expected": "postgresql", "split": "test", "tags": []} for i in range(1, 5)]
    data_path, prompt_path = tmp_path / "golden.jsonl", tmp_path / "v0.md"
    data_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    prompt_path.write_text(PROMPT, encoding="utf-8")
    return str(data_path), str(prompt_path)


def fake_chat(alias, messages, schema=None, **params):
    text = '{"label": "postgresql"}'
    parsed = schema.model_validate_json(text) if schema else None
    return clients.Turn(
        text=text,
        parsed=parsed,
        schema_valid=True if schema else None,
        tool_calls=[],
        usage=clients.Usage(input=100, output=5),
        finish_reason="stop",
        latency_ms=12,
        model_reported="fake-model",
        raw_assistant_message={"role": "assistant", "content": text},
    )


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def test_resume_only_appends(tmp_path, monkeypatch):
    data_path, prompt_path = make_files(tmp_path)
    monkeypatch.setattr(clients, "chat", fake_chat)
    out = tmp_path / "03.jsonl"
    args = ["--prompt", prompt_path, "--model", "local", "--data", data_path, "--split", "test", "--out", str(out)]
    run.main(args + ["--limit", "2"])
    before = out.read_bytes()
    run.main(args + ["--limit", "4", "--resume"])
    assert out.read_bytes().startswith(before)
    assert [row["id"] for row in rows(out)] == ["t01", "t02", "t03", "t04"]
    assert rows(out)[0]["correct"] is True and rows(out)[0]["attempt"] == 1


def test_rate_limit_becomes_error_row_then_resume(tmp_path, monkeypatch):
    class RateLimited(Exception):
        status_code = 429

    def failing(alias, messages, **params):
        raise RateLimited("429 Too Many Requests")

    data_path, prompt_path = make_files(tmp_path)
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(clients, "chat", failing)
    out = tmp_path / "03.jsonl"
    args = ["--prompt", prompt_path, "--model", "local", "--data", data_path, "--ids", "t03", "--out", str(out)]
    run.main(args)
    assert rows(out)[0]["error_type"] == "rate_limit" and rows(out)[0]["correct"] is None
    monkeypatch.setattr(clients, "chat", fake_chat)
    run.main(args + ["--resume"])
    second = rows(out)[1]
    assert second["id"] == "t03" and second["attempt"] == 2 and second["error_type"] is None


def test_daily_quota_is_not_retried(tmp_path, monkeypatch):
    class DailyQuota(Exception):
        status_code = 429

    calls = 0

    def failing(alias, messages, **params):
        nonlocal calls
        calls += 1
        raise DailyQuota("free tier requests per day limit exceeded")

    data_path, prompt_path = make_files(tmp_path)
    monkeypatch.setattr(clients, "chat", failing)
    out = tmp_path / "03.jsonl"
    run.main(["--prompt", prompt_path, "--model", "local", "--data", data_path,
              "--split", "test", "--out", str(out)])
    assert calls == 1
    assert len(rows(out)) == 1
    assert rows(out)[0]["error_type"] == "rate_limit"


def test_retry_attempts_one_avoids_hidden_server_retries(tmp_path, monkeypatch):
    class Unavailable(Exception):
        status_code = 503

    calls = 0

    def failing(alias, messages, **params):
        nonlocal calls
        calls += 1
        raise Unavailable("model is currently experiencing high demand")

    data_path, prompt_path = make_files(tmp_path)
    monkeypatch.setattr(clients, "chat", failing)
    out = tmp_path / "03.jsonl"
    run.main(["--prompt", prompt_path, "--model", "local", "--data", data_path,
              "--ids", "t01", "--out", str(out), "--retry-attempts", "1"])
    assert calls == 1
    assert rows(out)[0]["error_type"] == "server"


def test_modes_a_and_b_validate_same_schema(tmp_path, monkeypatch):
    data_path, prompt_path = make_files(tmp_path)
    monkeypatch.setattr(clients, "chat", fake_chat)
    for mode in ("A", "B"):
        out = tmp_path / f"04-{mode}.jsonl"
        run.main(["--prompt", prompt_path, "--model", "local", "--data", data_path,
                  "--ids", "t01", "--mode", mode, "--out", str(out)])
        row = rows(out)[0]
        assert row["schema_valid"] is True
        assert row["parsed"] == {"label": "postgresql"}
        assert row["correct"] is True


def test_modes_a_and_b_use_document_schema_when_fields_exist(tmp_path, monkeypatch):
    data_path, prompt_path = make_files(tmp_path)
    row = json.loads(Path(data_path).read_text().splitlines()[0])
    row["fields"] = {"doc_no": "IN-1000", "total": 1.0, "issued_on": "2026-10-20", "items": [{"name": "x", "qty": 1}], "note": None, "label": "postgresql"}
    Path(data_path).write_text(json.dumps(row) + "\n")

    def field_chat(alias, messages, schema=None, **params):
        return fake_chat(alias, messages, schema=schema, **params)._replace() if False else clients.Turn(json.dumps(row["fields"]), schema.model_validate(row["fields"]), True, [], clients.Usage(), "stop", 1, "fake", {})
    monkeypatch.setattr(clients, "chat", field_chat)
    out = tmp_path / "fields.jsonl"
    run.main(["--prompt", prompt_path, "--model", "local", "--data", data_path, "--mode", "B", "--out", str(out)])
    assert rows(out)[0]["correct"] is True and rows(out)[0]["parsed"]["doc_no"] == "IN-1000"
    assert all(rows(out)[0]["fields_correct"].values())


def test_tool_mode_writes_agent_fields_and_trace_path(tmp_path, monkeypatch):
    data_path, prompt_path = make_files(tmp_path)
    captured = {}

    def fake_agent(alias, messages, tool_names, **kwargs):
        captured.update(kwargs)
        return agent_loop.AgentResult(
            final_text='{"label":"postgresql"}',
            stop_reason="final",
            steps=2,
            usage_total=clients.Usage(input=20, output=4, reasoning=1, cached=0),
            failures=[],
            tools_called=["lookup_workload"],
        )

    monkeypatch.setattr(agent_loop, "run_agent", fake_agent)
    out = tmp_path / "05.jsonl"
    run.main([
        "--prompt", prompt_path,
        "--model", "local",
        "--data", data_path,
        "--ids", "t01",
        "--tools", "lookup_workload",
        "--run-id", "test_tools",
        "--out", str(out),
    ])
    row = rows(out)[0]
    assert row["tools_enabled"] is True and row["tools_called"] == ["lookup_workload"]
    assert row["stop_reason"] == "final" and row["steps"] == 2 and row["correct"] is True
    assert captured["trace_path"] == str(tmp_path / "traces" / "test_tools.jsonl")
