import json
import os
import sqlite3
from contextlib import closing

import pytest

from bench.agent import append_jsonl
from bench.agent_tools import Context, argument_hash, call_tool, specs
from bench.index import build_lex


@pytest.fixture
def context(tmp_path):
    with closing(sqlite3.connect(":memory:")) as conn:
        build_lex(conn, [{"chunk_id": "tolerance:0", "doc_id": "tolerance", "text": "Допуск округлення 5 гривень."}])
        yield Context(conn, tmp_path.resolve(), filename="draft.json")


def dispatch(context, name, arguments):
    events = []
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    result = call_tool(name, raw, context, events.append, step=2, tokens_in=12, tokens_out=3)
    assert len(events) == 1
    event = events[0]
    assert set(event) == {"ts", "step", "tool", "args_hash", "ok", "ms", "tokens_in", "tokens_out", "error"}
    assert event["args_hash"] == argument_hash(raw)
    assert event["tokens_in"] == 12 and event["tokens_out"] == 3
    assert type(event["ms"]) is int and event["ok"] == result["ok"]
    return result


def draft(name="draft.json"):
    return {"filename": name, "draft": {"difference": "5.00", "source": "tolerance:0", "within_limit": True}}


def test_three_contracts(context):
    assert len(specs()) == 3
    assert all(not spec["function"]["parameters"]["additionalProperties"] for spec in specs())
    query = {"query": "допуск округлення"}
    assert dispatch(context, "search_corpus", query)["hits"][0]["source"] == "tolerance:0"
    assert dispatch(context, "search_corpus", {"query": "немає"})["hits"] == []
    args = {"invoiced": "1 005,05 грн", "calculated": "1 000,05 грн", "limit": "5"}
    first = dispatch(context, "compare_amounts", args)
    assert first["within_limit"] is True and first["difference"] == "5.00"
    assert first == dispatch(context, "compare_amounts", args)
    assert first == dispatch(context, "compare_amounts", {**args, "invoiced": "1.005,05"})
    assert dispatch(context, "compare_amounts", {**args, "invoiced": "1..005"})["error"] == "bad_args"
    result = dispatch(context, "write_artifact", draft())
    assert result["ok"] and json.loads((context.write_root / "draft.json").read_text()) == draft()["draft"]
    assert dispatch(context, "write_artifact", draft())["error"] == "exists"
    assert dispatch(context, "delete_artifact", {})["error"] == "unknown_tool"


@pytest.mark.parametrize("tool,valid,invalid", [
    ("search_corpus", {"query": "допуск"}, {"query": True}),
    ("compare_amounts", {"invoiced": "3", "calculated": "1", "limit": "2"},
     {"invoiced": "3.001", "calculated": "1", "limit": "2"}),
    ("write_artifact", draft(), {"filename": "draft.json", "draft": {**draft()["draft"], "within_limit": 1}}),
])
def test_input_errors(context, tool, valid, invalid):
    for args in ("{", invalid, {}, {**valid, "extra": 1}):
        assert dispatch(context, tool, args)["error"] == "bad_args"
    assert dispatch(context, tool, {"oversized": "x" * 4100})["error"] == "too_large"
    assert not list(context.write_root.iterdir())


def test_path_checks(context):
    outside = context.write_root / "outside"
    outside.mkdir()
    inside = context.write_root / "inside"
    inside.mkdir()
    (inside / "draft.json").symlink_to(outside / "target.json")
    ctx = Context(context.index, inside, filename="draft.json")
    for name in ("../outside/target.json", str(outside / "target.json"), "inside/../draft.json",
                 r"C:\outside\target.json", "draft.json"):
        assert dispatch(ctx, "write_artifact", draft(name))["error"] == "denied"
    (context.write_root / "alias").symlink_to(outside, target_is_directory=True)
    assert dispatch(Context(context.index, context.write_root, ("alias",), "draft.json"),
                    "write_artifact", draft())["error"] == "denied"
    assert not list(outside.iterdir())


def test_canonical_hash_and_linked_journal(context):
    assert argument_hash('{"z":1,"a":2}') == argument_hash('{"a":2,"z":1}')
    target = context.write_root / "source.txt"
    target.write_text("original")
    linked = context.write_root / "trace.jsonl"
    os.link(target, linked)
    with pytest.raises(ValueError, match="жорстких"):
        append_jsonl(linked, [{"result": 1}])
    assert target.read_text() == "original"
