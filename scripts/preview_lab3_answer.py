"""Перевірити dev-запити до локальної моделі без збереження результатів."""

import os
import sqlite3
import subprocess
from argparse import ArgumentParser, Namespace
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.answer import CORE, run_batch
from bench.data import read_rows, sha256_file
from bench.index import build_lex
from gen_lab3_corpus import generate


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--line", default="rag", choices=("rag", "prompting"))
    parser.add_argument("--limit", default=1, type=int, choices=range(1, 9))
    args = parser.parse_args()
    with TemporaryDirectory(prefix="lab3-answer-") as directory:
        root = Path(directory)
        package = root / "lab3"
        generate(package)
        chunks = package / "chunks.jsonl"
        db = root / "lab3.db"
        if args.line == "rag":
            with closing(sqlite3.connect(db)) as conn:
                build_lex(conn, read_rows(chunks), sha256_file(chunks))
        status = run_batch(Namespace(
            attacks=None, queries=package / "queries.jsonl", split="dev", qid=None,
            chunks=chunks, line=args.line, db=db, retrieval="lex", out=None, resume=False, limit=args.limit,
            core=CORE, overlay=None,
        ))
    if status:
        return status
    return subprocess.run(
        ["ollama", "ps"], env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"},
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
