"""Індексація й оцінювання лексичного та щільного пошуку Л3."""

import argparse
import hashlib
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.error import URLError

from . import data
from .embed import EmbeddingError, embed
from .retrieval_config import CONFIG
from .rrf import rrf

LAB = Path("data/lab3")
DB = Path(".index/lab3.db")
MODES = ("exact", "prefix", "trigram")
WORDS = re.compile(r"[^\W_]+")
MORPH_QUERIES = {"exact": "погодження", "prefix": "погоджен", "trigram": "годжен"}


def build_lex(conn: sqlite3.Connection, chunks: list[dict], digest: str = "") -> None:
    values = [(row["chunk_id"], row["doc_id"], row["text"]) for row in chunks]
    with conn:
        conn.execute("BEGIN")
        for table, tokenizer in (("words", "unicode61"), ("trigrams", "trigram")):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
            conn.execute(f"CREATE VIRTUAL TABLE {table} USING fts5(chunk_id UNINDEXED, doc_id UNINDEXED, text, tokenize='{tokenizer}')")
            conn.executemany(f"INSERT INTO {table} VALUES (?, ?, ?)", values)
        conn.execute("CREATE TABLE IF NOT EXISTS lex_meta (digest TEXT)")
        conn.execute("DELETE FROM lex_meta")
        conn.execute("INSERT INTO lex_meta VALUES (?)", (digest,))


def lex_expression(query: str, mode: str, *, literal: bool = False) -> str:
    terms = WORDS.findall(query.casefold())
    if mode == "trigram":
        terms = [term for term in terms if len(term) >= 3]
    if mode == "prefix" and not literal:
        # Просте скорочення для змінних закінчень українських слів.
        terms = [term[:-2] if len(term) >= 5 else term for term in terms]
    suffix = "*" if mode == "prefix" else ""
    return " OR ".join(f'"{term}"{suffix}' for term in dict.fromkeys(terms))


def ranked(rows) -> list[dict]:
    return [
        {"chunk_id": chunk_id, "doc_id": doc_id, "text": text, "score": score, "rank": rank}
        for rank, (chunk_id, doc_id, text, score) in enumerate(rows, 1)
    ]


def retrieve_lex(conn: sqlite3.Connection, query: str, mode: str, k: int, *, literal=False) -> list[dict]:
    if mode not in MODES:
        raise ValueError(f"невідомий лексичний режим {mode}")
    expression = lex_expression(query, mode, literal=literal)
    if not expression:
        return []
    table = "trigrams" if mode == "trigram" else "words"
    return ranked(conn.execute(
        f"SELECT chunk_id, doc_id, text, bm25({table}) AS score FROM {table} "
        f"WHERE {table} MATCH ? ORDER BY score, chunk_id LIMIT ?", (expression, k),
    ))


def load_vec(conn: sqlite3.Connection):
    try:
        import sqlite_vec
    except ImportError as error:
        raise ValueError("щільний пошук потребує sqlite-vec; виконайте uv sync --locked") from error
    try:
        conn.execute("SELECT vec_version()").fetchone()
        return sqlite_vec
    except sqlite3.OperationalError:
        pass
    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)
    return sqlite_vec


def checked_vectors(vectors, count: int, dim: int | None = None) -> int:
    if len(vectors) != count or not vectors or not vectors[0]:
        raise ValueError("embedder повернув неправильну кількість або порожні вектори")
    if dim is None:
        dim = len(vectors[0])
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != dim:
            raise ValueError(f"очікується вектор розмірності {dim}")
        if not all(type(value) in {int, float} and math.isfinite(value) for value in vector):
            raise ValueError("вектор містить нечислове або нескінченне значення")
    return dim


def build_dense(conn: sqlite3.Connection, chunks: list[dict], model: str, digest: str = "", *, embedder=embed) -> int:
    sqlite_vec = load_vec(conn)
    dim = None
    data_rows, vectors = [], []
    for start in range(0, len(chunks), 32):
        batch = chunks[start:start + 32]
        embedded = embedder([row["text"] for row in batch], model)
        dim = checked_vectors(embedded, len(batch), dim)
        for row, vector in zip(batch, embedded, strict=True):
            data_rows.append((row["chunk_id"], row["doc_id"], row["text"]))
            vectors.append((sqlite_vec.serialize_float32(vector),))
    if dim is None:
        raise ValueError("порожній список фрагментів")
    with conn:
        conn.execute("BEGIN")
        conn.execute("DROP TABLE IF EXISTS vectors")
        conn.execute("DROP TABLE IF EXISTS dense_chunks")
        conn.execute(f"CREATE VIRTUAL TABLE vectors USING vec0(emb float[{dim}])")
        conn.execute("CREATE TABLE dense_chunks (chunk_id TEXT UNIQUE, doc_id TEXT, text TEXT)")
        conn.executemany("INSERT INTO dense_chunks VALUES (?, ?, ?)", data_rows)
        conn.executemany("INSERT INTO vectors (emb) VALUES (?)", vectors)
        conn.execute("CREATE TABLE IF NOT EXISTS dense_meta (model TEXT, dim INTEGER, digest TEXT)")
        conn.execute("DELETE FROM dense_meta")
        conn.execute("INSERT INTO dense_meta VALUES (?, ?, ?)", (model, dim, digest))
    return dim


def retrieve_dense(conn: sqlite3.Connection, query: str, model: str, k: int, *, embedder=embed) -> list[dict]:
    indexed_model, dim, _ = conn.execute("SELECT model, dim, digest FROM dense_meta").fetchone()
    if model != indexed_model:
        raise ValueError(f"індекс побудовано для {indexed_model}; спочатку перебудуйте його")
    sqlite_vec = load_vec(conn)
    vectors = embedder([query], model)
    checked_vectors(vectors, 1, dim)
    return ranked(conn.execute(
        "WITH nearest AS (SELECT rowid, distance FROM vectors "
        "WHERE emb MATCH ? AND k = ? ORDER BY distance) "
        "SELECT chunk_id, doc_id, text, distance FROM nearest "
        "JOIN dense_chunks ON dense_chunks.rowid = nearest.rowid ORDER BY distance, chunk_id",
        (sqlite_vec.serialize_float32(vectors[0]), k),
    ))


def fuse_hits(lex: list[dict], dense: list[dict], top_k: int) -> list[dict]:
    by_id = {row["chunk_id"]: row for row in lex + dense}
    rankings = [[row["chunk_id"] for row in matches] for matches in (lex, dense)]
    return [
        {**by_id[chunk_id], "rank": rank, "score": score}
        for rank, (chunk_id, score) in enumerate(rrf(rankings, CONFIG["rrf_k"], top_k), 1)
    ]


def score_retrieval(query: dict, candidates: list[dict], corpus: list[dict]) -> dict:
    if "absent" in query["tags"]:
        return {}
    spans = query["gold_spans"]

    def covers(span, candidate):
        return span["doc_id"] == candidate["doc_id"] and span["text"] in candidate["text"]

    matched = sum(any(covers(span, candidate) for candidate in candidates) for span in spans)
    def relevant_chunk(candidate):
        return any(covers(span, candidate) for span in spans)

    relevant = [relevant_chunk(candidate) for candidate in candidates]
    first = next((rank for rank, hit in enumerate(relevant, 1) if hit), None)
    gains = [1 / math.log2(rank + 1) for rank in range(1, 11)]
    ideal = sum(gains[:sum(relevant_chunk(chunk) for chunk in corpus)])
    dcg = sum(gain for gain, hit in zip(gains, relevant) if hit)
    return {
        "hit": bool(matched),
        "all_spans": matched == len(spans),
        "recall": matched / len(spans),
        "reciprocal_rank": 1 / first if first is not None else 0.0,
        "ndcg10": dcg / ideal if ideal else 0.0,
    }


def morph_row(conn: sqlite3.Connection, mode: str) -> dict:
    term = MORPH_QUERIES[mode]
    count = conn.execute("SELECT count(*) FROM words").fetchone()[0]
    hits = retrieve_lex(conn, term, mode, count, literal=True)
    matches = {"exact": lambda word: word == term, "prefix": lambda word: word.startswith(term),
               "trigram": lambda word: term in word}[mode]
    forms = sorted({word for hit in hits for word in WORDS.findall(hit["text"].casefold()) if matches(word)})
    table = "trigrams" if mode == "trigram" else "words"
    size = conn.execute(
        "SELECT sum(pgsize) FROM dbstat WHERE name GLOB ?", (f"{table}_*",),
    ).fetchone()[0]
    return {
        "term": lex_expression(term, mode, literal=True), "matches": len(hits), "forms": forms,
        "bm25": hits[0]["score"] if hits else None, "index_bytes": size,
    }


def run_queries(conn: sqlite3.Connection, args, backend: str, digest: str, chunks: list[dict]) -> None:
    dim = None
    if backend in {"lex", "both"}:
        lex_digest, = conn.execute("SELECT digest FROM lex_meta").fetchone()
        if digest != lex_digest:
            raise ValueError("лексичний індекс побудовано на іншому корпусі")
    if backend in {"dense", "both"}:
        model, dim, stored = conn.execute("SELECT model, dim, digest FROM dense_meta").fetchone()
        if model != args.embed_model:
            raise ValueError(f"індекс побудовано для {model}; спочатку перебудуйте його")
        if digest != stored:
            raise ValueError("щільний індекс побудовано на іншому корпусі")
        if args.split == "test" and dim != CONFIG["embed_dim"]:
            raise ValueError(f"зафіксована розмірність — {CONFIG['embed_dim']}, в індексі — {dim}")
    params = {
        "backend": backend, "mode": args.mode if backend != "dense" else None, "k": args.k,
        "embed_model": args.embed_model if backend != "lex" else None, "dim": dim,
        "chunks_sha256": digest,
        "fuse": args.fuse, "k_lex": CONFIG["k_lex"], "k_dense": CONFIG["k_dense"],
        "rrf_k": CONFIG["rrf_k"], "qid": args.qid,
    }
    effective = CONFIG if args.split == "test" else {
        **CONFIG, "top_k": args.k, "rrf_lex_mode" if args.fuse else "lex_mode": args.mode,
        "embed_model": args.embed_model,
    }
    config_digest = hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()
    provenance = {
        "git_sha": data.git_sha(), "dataset_sha256": None,
        "run_id": f"{data.utc_now()}-{backend}-{args.mode}", "params": params,
        "config_sha256": config_digest,
    }
    if args.morph:
        row = data.new_row(**provenance, mode="morph", ts=data.utc_now(), **morph_row(conn, args.mode))
        emit(args.out, row)
        return
    provenance["dataset_sha256"] = data.sha256_file(args.queries)
    queries = [row for row in data.read_rows(args.queries) if row["split"] == args.split]
    if args.qid:
        wanted = set(args.qid.split(","))
        queries = [row for row in queries if row["id"] in wanted]
        if wanted != {row["id"] for row in queries}:
            raise ValueError("принаймні один qid відсутній у вибраному split")
    if not queries:
        raise ValueError("у вибраному split немає запитів")
    for query in queries:
        start = time.perf_counter()
        try:
            if backend == "lex":
                hits = retrieve_lex(conn, query["input"], args.mode, args.k)
            elif backend == "dense":
                hits = retrieve_dense(conn, query["input"], args.embed_model, args.k)
            else:
                lex = retrieve_lex(conn, query["input"], args.mode, max(args.k, CONFIG["k_lex"]))
                dense = retrieve_dense(conn, query["input"], args.embed_model, max(args.k, CONFIG["k_dense"]))
                hits = fuse_hits(lex, dense, args.k)
            outcome = {"retrieved": hits, **score_retrieval(query, hits, chunks)}
        except (ValueError, sqlite3.Error, EmbeddingError, URLError) as error:
            outcome = {"error_type": type(error).__name__, "error": str(error)}
            emit(args.out, result_row(provenance, query, outcome, start))
            raise
        emit(args.out, result_row(provenance, query, outcome, start))


def result_row(provenance: dict, query: dict, outcome: dict, start: float) -> dict:
    return data.new_row(
        **provenance, id=query["id"], split=query["split"], tags=query["tags"], ts=data.utc_now(),
        mode="retrieval", latency_ms=round((time.perf_counter() - start) * 1000, 3), **outcome,
    )


def emit(path: Path | None, row: dict) -> None:
    if path is not None:
        data.append_row(path, row)
    elif row["mode"] == "morph":
        print(f'{row["term"]} · {row["matches"]} · {", ".join(row["forms"])} · {row["bm25"]} · {row["index_bytes"]} Б')
    else:
        print(f'{row["id"]} · {row["params"]["backend"]} · hit={row.get("hit")} · {row.get("error") or ""}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("lex", "dense", "both"), required=True)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--db", type=Path, default=DB)
    parser.add_argument("--chunks", type=Path, default=LAB / "chunks.jsonl")
    parser.add_argument("--queries", type=Path, default=LAB / "queries.jsonl")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--embed-model")
    parser.add_argument("--k", type=int)
    parser.add_argument("--fuse", choices=("rrf",))
    parser.add_argument("--qid")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--morph", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.fuse and (args.backend != "both" or args.rebuild):
        parser.error("--fuse rrf вимагає --backend both і вже побудованого індексу")
    if args.split == "test" and not (args.rebuild or args.morph):
        if any(value is not None for value in (args.mode, args.k, args.embed_model)):
            parser.error("перевизначення --mode, --k і --embed-model доступні лише на dev")
        if args.backend == "both" and not args.fuse:
            parser.error("для test із --backend both потрібен --fuse rrf")
    args.mode = args.mode or CONFIG["rrf_lex_mode" if args.fuse else "lex_mode"]
    args.k = CONFIG["top_k"] if args.k is None else args.k
    args.embed_model = args.embed_model or CONFIG["embed_model"]
    if args.k < 1 or args.k > 4096:
        parser.error("--k має бути від 1 до 4096")
    if args.morph and (args.backend != "lex" or args.rebuild):
        parser.error("--morph працює зі збудованим --backend lex")
    if args.rebuild and args.out:
        parser.error("--out використовується під час прогону запитів")
    if args.out:
        path = args.out.resolve()
        if not path.is_relative_to(Path("results/lab3").resolve()) or path.suffix != ".jsonl":
            parser.error("--out має бути файлом JSONL у results/lab3")
    try:
        digest = data.sha256_file(args.chunks)
        chunks = data.read_rows(args.chunks)
        if not chunks:
            raise ValueError("файл фрагментів порожній")
        backends = ("lex", "dense") if args.backend == "both" and not args.fuse else (args.backend,)
        if args.rebuild:
            args.db.parent.mkdir(parents=True, exist_ok=True)
        elif not args.db.is_file():
            raise ValueError("індекс відсутній; спочатку виконайте --rebuild")
        with closing(sqlite3.connect(args.db)) as conn:
            for backend in backends:
                if not args.rebuild:
                    run_queries(conn, args, backend, digest, chunks)
                elif backend == "lex":
                    build_lex(conn, chunks, digest)
                    print(f"lex · фрагментів: {len(chunks)}")
                else:
                    dim = build_dense(conn, chunks, args.embed_model, digest)
                    print(f"dense · {args.embed_model} · векторів: {len(chunks)} · dim: {dim}")
    except (OSError, ValueError, sqlite3.Error, EmbeddingError, OverflowError) as error:
        print(f"ПОМИЛКА {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
