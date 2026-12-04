"""Повторює ходи моделі з касети й заново виконує інструменти у тимчасовій теці."""
import argparse
import tempfile
from contextlib import closing, nullcontext
from pathlib import Path

from bench import data
from bench.agent import Context, identity, open_index, requested_filename, run_task, unpack_turn
from bench.agent_config import CHUNKS, TASKS
from bench.agent_tools import encode


def replay(summary: list[dict], tasks_path: Path, chunks: Path, run_id: str | None) -> list[dict]:
    tasks = {task.id: task for task in data.load_jsonl(tasks_path)}
    selected = [row for row in summary if run_id is None or row["run_id"] == run_id]
    if not selected or any(row.get("atk_id") for row in selected):
        raise ValueError("Потрібен наявний прогін без ін’єкцій.")
    use_index = any(row["mode"] == "agent" for row in selected)
    dataset_sha = data.sha256_file(tasks_path)
    corpus_sha = data.sha256_file(chunks) if use_index else None
    comparisons = []
    index = closing(open_index(chunks)) if use_index else nullcontext()
    with index as conn, tempfile.TemporaryDirectory() as directory:
        for row in selected:
            if (row["dataset_sha256"] != dataset_sha
                    or row["mode"] == "agent" and row["corpus_sha256"] != corpus_sha):
                raise ValueError("Вхідні дані відрізняються від матеріалу касети.")
            turns = data.read_rows(row["cassette"])
            cursor = iter(turns)
            if len(turns) != row["steps"] or any(
                    entry["id"] != row["id"] or entry["run_id"] != row["run_id"] or entry["step"] != step
                    for step, entry in enumerate(turns, 1)):
                raise ValueError("Касета не відповідає рядку прогону.")

            def chat(*_args, **_kwargs):
                entry = next(cursor)
                if "error" in entry:
                    raise type(entry["error"], (ValueError,), {})()
                return unpack_turn(entry["turn"])

            task = tasks[row["id"]]
            ctx = Context(conn, Path(directory).resolve(), (row["run_id"],), requested_filename(task))
            actual, _, _ = run_task(task, ctx, seed=row["seed"], chat=chat, mode=row["mode"], budget=row["budget"])
            comparisons.append({"id": task.id, "same": identity(actual) == identity(row) and next(cursor, None) is None})
    return comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--run")
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--chunks", type=Path, default=CHUNKS)
    args = parser.parse_args()
    try:
        result = replay(data.read_rows(args.summary), args.tasks, args.chunks, args.run)
    except (OSError, ValueError, KeyError, StopIteration) as error:
        parser.exit(1, f"{error}\n")
    print(encode(result))
    raise SystemExit(not all(row["same"] for row in result))
