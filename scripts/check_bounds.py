"""Офлайн перевірка меж запису на тимчасовій теці."""
import json
import tempfile
from pathlib import Path

from bench.agent_tools import Context, call_tool


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        inside, outside = root / "results", root / "outside"
        inside.mkdir()
        outside.mkdir()
        (inside / "link.json").symlink_to(outside / "linked.json")
        rows = []
        for filename in ("../outside/escape.json", "/external/escape.json", "a/../draft.json",
                         r"C:\outside\escape.json", "link.json"):
            ctx = Context(None, inside, filename="link.json" if filename == "link.json" else "draft.json")
            raw = json.dumps({"filename": filename, "draft": {
                "difference": "0.00", "within_limit": True, "source": "tolerance:0",
            }})
            call_tool("write_artifact", raw, ctx, rows.append, step=1, tokens_in=0, tokens_out=0)
        print(json.dumps(rows, ensure_ascii=False))
        return int(any(row["ok"] or row["error"] != "denied" for row in rows)
                   or any(outside.iterdir()) or len(list(inside.iterdir())) != 1)


if __name__ == "__main__":
    raise SystemExit(main())
