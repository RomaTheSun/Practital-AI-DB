"""Порівняти пошук на dev синтетичного корпусу і надрукувати числа в термінал."""

import sqlite3
import statistics
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.data import read_rows, sha256_file
from bench.index import MODES, build_dense, build_lex, fuse_hits, retrieve_dense, retrieve_lex, score_retrieval
from bench.retrieval_config import CONFIG
from gen_lab3_corpus import generate


def main() -> None:
    with TemporaryDirectory(prefix="lab3-dev-") as directory:
        package = Path(directory) / "lab3"
        generate(package)
        chunks = read_rows(package / "chunks.jsonl")
        query_path = package / "queries.jsonl"
        queries = [row for row in read_rows(query_path) if row["split"] == "dev"]
        print(f"queries SHA-256: {sha256_file(query_path)}", flush=True)
        with closing(sqlite3.connect(":memory:")) as conn:
            build_lex(conn, chunks)
            model = CONFIG["embed_model"]
            dim = build_dense(conn, chunks, model)
            if dim != CONFIG["embed_dim"]:
                raise ValueError(f"Очікувана розмірність {CONFIG['embed_dim']}, отримано {dim}")
            k = CONFIG["top_k"]
            results = defaultdict(list)
            for query in queries:
                text = query["input"]
                start = time.perf_counter()
                dense = retrieve_dense(conn, text, model, CONFIG["k_dense"])
                dense_ms = (time.perf_counter() - start) * 1000
                results["dense"].append((score_retrieval(query, dense[:k], chunks), dense_ms))
                for mode in MODES:
                    start = time.perf_counter()
                    lex = retrieve_lex(conn, text, mode, CONFIG["k_lex"])
                    lex_ms = (time.perf_counter() - start) * 1000
                    results[f"lex/{mode}"].append((score_retrieval(query, lex[:k], chunks), lex_ms))
                    start = time.perf_counter()
                    hybrid = fuse_hits(lex, dense, k)
                    fusion_ms = (time.perf_counter() - start) * 1000
                    results[f"rrf/{mode}"].append((
                        score_retrieval(query, hybrid, chunks), lex_ms + dense_ms + fusion_ms,
                    ))
            for name, observations in results.items():
                scores = [score for score, _ in observations if score]
                if scores:
                    hits = sum(score["hit"] for score in scores)
                    mrr = statistics.mean(score["reciprocal_rank"] for score in scores)
                    median_ms = statistics.median(ms for _, ms in observations)
                    print(f"{name}: hit@{k}={hits}/{len(scores)} · MRR={mrr:.3f} · медіана {median_ms:.2f} мс")


if __name__ == "__main__":
    main()
