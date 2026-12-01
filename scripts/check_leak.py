"""Перевірити походження навчальних прикладів і перетин із test."""

import argparse
import json
import re
from pathlib import Path

from bench.score import norm
from validate_golden import check_file
from validate_corpus import read_objects

WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
SIMILARITY_THRESHOLD = 0.80


def tokens(text: str) -> tuple[str, ...]:
    return tuple(WORDS.findall(norm(text)))


def extract(text: str, field: str) -> str:
    try:
        payload = json.loads(text)
    except ValueError:
        return text
    if isinstance(payload, dict) and isinstance(payload.get(field), str):
        return payload[field]
    return text


def find_leaks(train: list[dict], queries: list[dict]) -> list[str]:
    errors = []
    dev = {row["id"]: row for row in queries if row["split"] == "dev"}
    test = [
        (row["id"], tokens(row["input"]), norm(row["expected"]))
        for row in queries if row["split"] == "test"
    ]
    if not train:
        errors.append("навчальний набір порожній")
    if not test:
        errors.append("немає еталонних test-запитів")

    for number, row in enumerate(train, 1):
        label = f"train:{number}"
        split, source_id, docs = row.get("src_split"), row.get("src_query_id"), row.get("src_doc_ids")
        messages = row.get("messages")
        if (
            not isinstance(messages, list) or len(messages) != 3
            or any(not isinstance(message, dict) or message.get("role") != role
                   or not isinstance(message.get("content"), str) or not message["content"].strip()
                   for message, role in zip(messages, ("system", "user", "assistant")))
        ):
            errors.append(f"{label}: потрібні непорожні system, user і assistant")
            continue
        question = tokens(extract(messages[1]["content"], "query"))
        answer = norm(extract(messages[2]["content"], "answer"))
        if split == "dev":
            source = dev.get(source_id) if isinstance(source_id, str) else None
            if source is None or question != tokens(source["input"]) or answer != norm(source["expected"]):
                errors.append(f"{label}: походження не відповідає рядку dev")
        elif split != "corpus" or source_id is not None:
            errors.append(f"{label}: потрібне походження dev або corpus без src_query_id")
        if not isinstance(docs, list) or not docs or any(not isinstance(doc, str) or not doc.strip() for doc in docs):
            errors.append(f"{label}: бракує src_doc_ids")
        for query_id, target, canonical in test:
            if question and question == target:
                errors.append(f"{label}: дослівний test-запит {query_id}")
            elif question and target:
                left, right = set(question), set(target)
                score = len(left & right) / len(left | right)
                if score >= SIMILARITY_THRESHOLD:
                    errors.append(f"{label}: близький test-запит {query_id} (Jaccard {score:.3f})")
            if answer and answer == canonical:
                errors.append(f"{label}: канонічна відповідь test {query_id}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/lab3/train.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("data/lab3/queries.jsonl"))
    args = parser.parse_args()
    errors = []
    train = read_objects(args.train, errors)
    try:
        queries, issues = check_file(str(args.queries), {"dev", "test"})
        errors.extend(issues)
    except OSError as error:
        errors.append(str(error))
        queries = []
    if not errors:
        if any(not isinstance(row["expected"], str) for row in queries):
            errors.append("expected запитів Л3 має бути рядком")
        else:
            errors.extend(find_leaks(train, queries))
    for issue in errors:
        print("ПОМИЛКА", issue)
    if not errors:
        print(f"OK · train: {len(train)} · test: {sum(row['split'] == 'test' for row in queries)}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
