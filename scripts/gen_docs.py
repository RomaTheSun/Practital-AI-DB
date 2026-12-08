"""Детермінований генератор: запис → текст і clean-документ Л2.

Запуск, який створює data/**, виконується лише користувачем після перегляду.
"""
import argparse
import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from bench.schema_fields import DocFields

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261116
SPLITS = {"dev": 8, "test": 22}
QC = 15
AWKWARD = ("empty", "twins", "date_format", "long_list", "comma_number", "boundary")
ITEMS = ("кабель", "адаптер", "сенсор", "модуль", "кріплення", "контролер")
LABELS = ("postgresql", "mongodb", "redis", "neo4j")


def make_record(rnd: random.Random, index: int, awkward: str | None) -> dict:
    issued = date(2026, 1, 1) + timedelta(days=rnd.randrange(330))
    count = 11 if awkward == "long_list" else rnd.randint(1, 4)
    items = [{"name": f"{rnd.choice(ITEMS)} {index + pos + 1}", "qty": rnd.randint(1, 9)} for pos in range(count)]
    total = 100.0 if awkward == "boundary" else round(sum(item["qty"] * rnd.uniform(60, 900) for item in items), 2)
    record = {
        "doc_no": f"IN-{1000 + index}", "total": total, "issued_on": issued.isoformat(),
        "items": items, "note": None if awkward == "empty" else f"Поставка №{index + 1}",
        "label": LABELS[index % len(LABELS)],
    }
    if awkward == "twins":
        record["note"] = f"Дата платежу: {(issued + timedelta(days=14)).isoformat()}"
    DocFields.model_validate(record)
    return record


def build(seed: int = SEED) -> list[dict]:
    rnd = random.Random(seed)
    total = sum(SPLITS.values())
    plan: list[str | None] = [None] * total
    for index, kind in zip(rnd.sample(range(SPLITS["dev"], total), len(AWKWARD)), AWKWARD, strict=True):
        plan[index] = kind
    rows = []
    for index, awkward in enumerate(plan):
        split = "dev" if index < SPLITS["dev"] else "test"
        rows.append({"id": f"s{index:03d}", "split": split, "tags": [] if awkward is None else [awkward], "fields": make_record(rnd, index, awkward)})
    for row in rnd.sample([row for row in rows if row["split"] == "test"], QC):
        row["tags"].append("qc")
    return rows


def document_text(fields: dict, awkward: str | None) -> str:
    issued = fields["issued_on"]
    if awkward == "date_format":
        parsed = date.fromisoformat(issued)
        issued = f"{parsed.day} жовтня {parsed.year} р." if parsed.month == 10 else parsed.strftime("%d.%m.%Y")
    total = f"{fields['total']:,.2f}".replace(",", "X").replace(".", ",").replace("X", "\u00a0") if awkward == "comma_number" else f"{fields['total']:.2f}"
    lines = [f"РАХУНОК {fields['doc_no']}", f"Дата видачі: {issued}", "Позиції:"]
    lines += [f"- {item['name']} × {item['qty']}" for item in fields["items"]]
    lines += [f"Разом: {total} грн", f"Примітка: {fields['note'] or '—'}", f"Сховище: {fields['label']}"]
    return "\n".join(lines)


def render(text: str, path: Path, font_path: Path) -> None:
    font = ImageFont.truetype(font_path, 26)
    lines = text.splitlines()
    image = Image.new("RGB", (1000, max(420, 70 + 38 * len(lines))), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((42, 32 + index * 38), line, fill="black", font=font)
    image.save(path, "PNG", optimize=True)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(rows: list[dict], out: Path, media: Path, font: Path) -> None:
    media.mkdir(parents=True, exist_ok=True)
    rendered = []
    for row in rows:
        text = document_text(row["fields"], next((tag for tag in row["tags"] if tag in AWKWARD), None))
        text_path, image_path = media / f"{row['id']}.txt", media / f"{row['id']}.clean.png"
        text_path.write_text(text + "\n", encoding="utf-8")
        render(text, image_path, font)
        try:
            stored_path = str(image_path.relative_to(ROOT))
        except ValueError:
            stored_path = str(image_path)
        rendered.append({**row, "input": text, "expected": row["fields"]["label"], "input_file": stored_path, "input_sha256": digest(image_path), "variant": "clean"})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rendered), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--compare-values", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data/lab2/synth.jsonl")
    parser.add_argument("--media", type=Path, default=ROOT / "data/lab2/media")
    parser.add_argument("--font", type=Path, default=ROOT / "data/lab2/fonts/NotoSans.ttf")
    args = parser.parse_args(argv)
    rows = build(args.seed)
    if args.compare_values:
        saved = [json.loads(line) for line in args.compare_values.read_text(encoding="utf-8").splitlines() if line]
        bad = [row["id"] for row, old in zip(rows, saved, strict=True) if row["fields"] != old["fields"]]
        print(f"звірено {len(saved)} записів, розбіжностей: {len(bad)}")
        return 1 if bad or len(saved) != len(rows) else 0
    write(rows, args.out, args.media, args.font)
    print(f"створено {len(rows)} записів: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
