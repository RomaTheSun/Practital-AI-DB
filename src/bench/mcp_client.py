"""Клієнт MCP stdio для списку і виклику одного інструмента."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .agent_config import WRITE_ROOT
from .agent_tools import encode, write_new
from .mcp_server import PROTOCOL_VERSION, tool_list


def exchange(method: str, params: dict) -> dict:
    requests = [
        {"id": 1, "method": "initialize", "params": {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "bench-lab4-client", "version": "0.1.0"},
        }},
        {"method": "notifications/initialized"},
        {"id": 2, "method": method, "params": params},
    ]
    payload = "".join(encode({"jsonrpc": "2.0", **row}) + "\n" for row in requests)
    process = subprocess.run(
        [sys.executable, "-m", "bench.mcp_server"], input=payload,
        capture_output=True, text=True, timeout=20,
        env={key: os.environ[key] for key in ("PATH", "PYTHONPATH", "SYSTEMROOT") if key in os.environ},
    )
    if process.returncode:
        raise ValueError("MCP-сервер завершився з помилкою.")
    messages = {row["id"]: row for row in map(json.loads, process.stdout.splitlines())}
    negotiated = messages.get(1, {}).get("result", {}).get("protocolVersion")
    if negotiated != PROTOCOL_VERSION or "result" not in messages.get(2, {}):
        raise ValueError("MCP handshake або виклик не пройшов.")
    return {"protocol_version": negotiated, "transport": "stdio", "method": method, **messages[2]["result"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true")
    action.add_argument("--call")
    parser.add_argument("--args", default="{}")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        if args.list:
            result = exchange("tools/list", {})
            result["mcp_tool_names"] = [tool["name"] for tool in result["tools"]]
            result["local_specs"] = tool_list()
            if result["tools"] != result["local_specs"]:
                raise ValueError("Розходження схем MCP та локальних схем.")
        else:
            result = exchange("tools/call", {"name": args.call, "arguments": json.loads(args.args)})
        output = encode(result) + "\n"
        if args.out:
            root, path = (WRITE_ROOT / "mcp").absolute(), args.out.absolute()
            if path.parent != root or path.suffix != ".json":
                raise ValueError("Доказ MCP має бути файлом .json під results/lab4/mcp/.")
            write_new(path, output)
        print(output, end="")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    if result.get("isError"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
