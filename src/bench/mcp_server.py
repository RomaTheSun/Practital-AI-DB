"""Локальний MCP stdio поверх контрактів Л4."""
import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

from .agent import append_jsonl, open_index
from .agent_config import CHUNKS, WRITE_ROOT
from .agent_tools import Context, call_tool, encode, specs

PROTOCOL_VERSION = "2025-11-25"
SERVER_INFO = {"name": "bench-lab4", "version": "0.1.0"}
MAX_MESSAGE = 65_536


def tool_list() -> list[dict]:
    return [
        {"name": fn["name"], "description": fn["description"], "inputSchema": fn["parameters"]}
        for spec in specs() for fn in [spec["function"]]
    ]


def serve(source, sink, ctx: Context, trace) -> None:
    state = "new"
    for line in source:
        request_id = None
        try:
            if len(line) > MAX_MESSAGE:
                raise ValueError("Завелике повідомлення.")
            request = json.loads(line)
        except (ValueError, RecursionError):
            response = {"error": {"code": -32700, "message": "Невалідний JSON."}}
        else:
            if isinstance(request, dict):
                request_id = request.get("id")
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
                response = {"error": {"code": -32600, "message": "Невалідний запит JSON-RPC."}}
            else:
                method = request["method"]
                if "id" not in request:
                    if method == "notifications/initialized" and state == "negotiated":
                        state = "ready"
                    continue
                params = request.get("params", {})
                if method == "initialize" and state == "new":
                    if not isinstance(params, dict) or not isinstance(params.get("protocolVersion"), str):
                        response = {"error": {"code": -32602, "message": "Потрібна версія протоколу."}}
                    else:
                        state = "negotiated"
                        response = {"result": {"protocolVersion": PROTOCOL_VERSION,
                                               "serverInfo": SERVER_INFO, "capabilities": {"tools": {}}}}
                elif method == "ping":
                    response = {"result": {}}
                elif state != "ready":
                    response = {"error": {"code": -32600, "message": "Спочатку виконайте MCP handshake."}}
                elif method == "tools/list":
                    response = {"result": {"tools": tool_list()}}
                elif method == "tools/call":
                    if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                        response = {"error": {"code": -32602, "message": "Потрібна назва інструмента."}}
                    else:
                        try:
                            raw = encode(params.get("arguments", {}))
                        except (ValueError, RecursionError):
                            raw = ""
                        value = call_tool(params["name"], raw, ctx, trace, step=1, tokens_in=0, tokens_out=0)
                        response = {"result": {"content": [{"type": "text", "text": encode(value)}],
                                               "isError": not value["ok"]}}
                else:
                    response = {"error": {"code": -32601, "message": "Метод відсутній."}}
        sink.write(encode({"jsonrpc": "2.0", "id": request_id, **response}) + "\n")
        sink.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=CHUNKS)
    args = parser.parse_args()
    conn = open_index(args.chunks) if args.chunks.is_file() else None
    run_id = uuid4().hex
    ctx = Context(conn, WRITE_ROOT, ("artifacts", "mcp", run_id), "mcp.json")
    trace_path = WRITE_ROOT / "mcp" / f"trace-{run_id}.jsonl"
    try:
        serve(sys.stdin, sys.stdout, ctx, lambda row: append_jsonl(trace_path, [row]))
    finally:
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    main()
