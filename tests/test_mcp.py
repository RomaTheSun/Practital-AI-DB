import io
import json

from bench.agent_tools import Context, call_tool
from bench.mcp_server import PROTOCOL_VERSION, serve, tool_list


def test_handshake_contract_parity_and_no_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "SYNTHETIC-TEST-SENTINEL")
    args = {"invoiced": "1 005,00", "calculated": "1000", "limit": "5"}
    ctx = Context(None, tmp_path.resolve())
    requests = [
        {"id": 0, "method": "tools/list"},
        {"id": 1, "method": "initialize", "params": {"protocolVersion": PROTOCOL_VERSION}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "compare_amounts", "arguments": args}},
        {"id": 4, "method": "tools/call", "params": {"name": "compare_amounts", "arguments": {"limit": 5}}},
    ]
    source = io.StringIO("".join(json.dumps({"jsonrpc": "2.0", **r}) + "\n" for r in requests))
    sink = io.StringIO()
    trace = []
    serve(source, sink, ctx, trace.append)
    output = sink.getvalue()
    responses = {row["id"]: row for row in map(json.loads, output.splitlines())}
    assert responses[0]["error"]["code"] == -32600
    assert responses[1]["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert responses[2]["result"]["tools"] == tool_list()
    direct = call_tool("compare_amounts", json.dumps(args), ctx, lambda _row: None, step=1, tokens_in=0, tokens_out=0)
    assert json.loads(responses[3]["result"]["content"][0]["text"]) == direct
    assert responses[4]["result"]["isError"] and len(trace) == 2
    assert "SYNTHETIC-TEST-SENTINEL" not in output and str(tmp_path) not in output
