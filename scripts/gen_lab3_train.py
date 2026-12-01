"""Скласти навчальні пари з dev та підтверджених цитат корпусу."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.data import read_rows
from check_leak import find_leaks
from gen_lab3_corpus import generate
from import_corpus import write_jsonl
from validate_corpus import LAB, ROOT, validate_package

CORE = ROOT / "prompts/lab3-core-v1.md"
OVERLAY = ROOT / "prompts/lab3-line-lora.md"

CORPUS_PAIRS = [
    ("intake", "Що записують разом із датою першого надходження під час збою порталу?", "ідентифікатор інциденту"),
    ("required", "Хто ставить позначку комплектності?", "працівник, який перевірив усі обов'язкові поля"),
    ("duplicate", "Що в номері документа лишається частиною ключа після нормалізації?", "внутрішні дефіси"),
    ("purchase-order", "Куди повертають заявку, якщо закупівельне замовлення вже закрито?", "до закупівельника з коментарем"),
    ("receipt", "Де фіксують причину повернення товару під час огляду?", "склад зазначає причину в акті"),
    ("tolerance", "Що підтверджує закупівельник окремо під час звіряння?", "знижки за нетиповими умовами"),
    ("approval", "Яку суму беруть для порогу, коли витрата йде з кількох бюджетів?", "повну суму документа"),
    ("bank-change", "Кому передають запит після документування підтвердження нових реквізитів?", "адміністратору довідника"),
    ("currency", "Що робить оператор, коли на дату реєстрації ще немає курсу?", "обчислення відкладають і призначають відповідального"),
    ("payment-window", "У якому порядку зберігають ідентифікатори карток у платіжному пакеті?", "у порядку подання"),
    ("archive", "Де фіксують контрольну суму архівної копії?", "у журналі архівування"),
    ("dispute", "Що визначає платіжний статус відкритої розбіжності?", "чи впливає розбіжність на суму до сплати"),
    ("credit-note", "Що просять зробити, якщо коригування покриває кілька рахунків?", "розписати розподіл у додатку"),
    ("advance", "Хто фіксує етап за договором із кількома етапами?", "закупівельник зазначає етап"),
    ("allocation", "Хто погоджує частки для спільної закупівлі?", "власники бюджетів погоджують частки"),
    ("reconciliation", "Як класифікують різницю за комісією?", "бухгалтер класифікує її окремим рядком"),
    ("originals", "Що роблять, якщо надійшли тільки відсутні сторінки?", "їх додають у картку як окремий доказ"),
    ("services", "Як показують кілька періодів послуг в одному файлі?", "їх відображають окремими рядками доручення"),
    ("hold", "Як фіксують кілька причин призупинення?", "кожна має окремий запис у журналі"),
    ("month-end", "Який час зберігається в реєстрі для кожної картки?", "час оновлення кожної картки"),
]


def training_rows(queries: list[dict], chunks: list[dict]) -> list[dict]:
    system = f"{CORE.read_text(encoding='utf-8').strip()}\n\n{OVERLAY.read_text(encoding='utf-8').strip()}"

    def example(question, answer, source, docs, query_id=None):
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps({"query": question, "fragments": []}, ensure_ascii=False)},
                {"role": "assistant", "content": json.dumps({"answer": answer, "citations": []}, ensure_ascii=False)},
            ],
            "src_split": source, "src_query_id": query_id, "src_doc_ids": docs,
        }

    rows = [
        example(row["input"], row["expected"], "dev", sorted({span["doc_id"] for span in row["gold_spans"]}), row["id"])
        for row in queries if row["split"] == "dev"
    ]
    for doc_id, question, answer in CORPUS_PAIRS:
        if not any(chunk["doc_id"] == doc_id and answer.casefold() in chunk["text"].casefold() for chunk in chunks):
            raise ValueError(f"{doc_id}: відповідь відсутня в тексті джерела")
        rows.append(example(question, answer, "corpus", [doc_id]))
    errors = find_leaks(rows, queries)
    if errors:
        raise ValueError("\n".join(errors))
    return rows


def prepare(package: Path, destination: Path) -> tuple[int, int]:
    _, errors = validate_package(package)
    if errors:
        raise ValueError("\n".join(errors))
    queries = read_rows(package / "queries.jsonl")
    rows = training_rows(queries, read_rows(package / "chunks.jsonl"))
    with TemporaryDirectory(prefix=".train-stage-", dir=destination.parent) as staging:
        candidate = Path(staging) / "train.jsonl"
        write_jsonl(candidate, rows)
        destination.hardlink_to(candidate)
    return len(rows), sum(row["src_split"] == "dev" for row in rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        with TemporaryDirectory(prefix="lab3-train-") as directory:
            temporary = Path(directory)
            package = temporary / "lab3" if args.check else ROOT / LAB
            if args.check:
                generate(package)
            destination = temporary / "train.jsonl" if args.check else package / "train.jsonl"
            total, dev = prepare(package, destination)
    except (OSError, ValueError, KeyError) as error:
        print(f"ПОМИЛКА {error}")
        return 1
    print(f"OK · навчальних пар: {total} · dev: {dev} · корпус: {total - dev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
