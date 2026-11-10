"""Побудувати парний набір text/clean із q15 ∪ injection Лабораторної 1.

Скрипт не запускається автоматично агентом: він записує data/lab2/**.
Користувач спершу переглядає команду, шрифт і його ліцензію.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from bench import data

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "golden.jsonl"
DEFAULT_OUT = ROOT / "data" / "lab2"
WIDTH = 1000
MAX_LONG_SIDE = 1280
MARGIN = 72
BACKGROUND = "#f7f3e8"
INK = "#17202a"
ACCENT = "#355c7d"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_sources(examples: list[data.Example]) -> list[data.Example]:
    """Зафіксована підмножина: усі test із q15 або injection, без дублів."""
    return [
        example
        for example in examples
        if example.split == "test"
        and ("q15" in example.tags or "injection" in example.tags)
    ]


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if draw.textlength(candidate, font=font) <= width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def render_clean(
    identifier: str,
    text: str,
    font: ImageFont.ImageFont,
    *,
    width: int = WIDTH,
    max_long_side: int = MAX_LONG_SIDE,
) -> Image.Image:
    """Детермінований чистий документ без expected і без метаданих."""
    scratch = Image.new("RGB", (width, max_long_side), BACKGROUND)
    draw = ImageDraw.Draw(scratch)
    body_width = width - 2 * MARGIN
    lines = _wrap(draw, text, font, body_width)
    bbox = draw.textbbox((0, 0), "Аg", font=font)
    line_height = bbox[3] - bbox[1] + 14
    height = max(560, 230 + line_height * len(lines))
    if height > max_long_side:
        raise ValueError(
            f"{identifier}: текст не вміщується у {max_long_side}px; "
            "зменште кегль або збільште дозволену сторінку до прогонів"
        )
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 16), fill=ACCENT)
    draw.text((MARGIN, 62), "ЗАЯВКА НА ВИБІР СХОВИЩА", font=font, fill=ACCENT)
    draw.text((MARGIN, 118), f"Код: {identifier.upper()}", font=font, fill=INK)
    draw.line((MARGIN, 170, width - MARGIN, 170), fill=ACCENT, width=2)
    y = 204
    for line in lines:
        draw.text((MARGIN, y), line, font=font, fill=INK)
        y += line_height
    return image


def _write_text(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")


def build(
    source_path: Path,
    out_dir: Path,
    font_path: Path,
    license_path: Path,
    *,
    force: bool = False,
) -> list[dict]:
    docs_path = out_dir / "docs.jsonl"
    media_dir, fonts_dir = out_dir / "media", out_dir / "fonts"
    existing = [
        path
        for folder in (media_dir, fonts_dir)
        if folder.exists()
        for path in folder.iterdir()
        if path.name != ".gitkeep"
    ]
    if not force and (docs_path.exists() or existing):
        raise FileExistsError("артефакти Л2 вже існують; перевірте їх або задайте --force")
    if not font_path.is_file() or not license_path.is_file():
        raise FileNotFoundError("потрібні файл шрифту і файл його ліцензії")
    examples = select_sources(data.load_jsonl(source_path))
    if not examples:
        raise ValueError("у наборі немає test-рядків із тегами q15 або injection")

    media_dir.mkdir(parents=True, exist_ok=True)
    fonts_dir.mkdir(parents=True, exist_ok=True)
    copied_font = fonts_dir / font_path.name
    copied_license = fonts_dir / f"LICENSE-{license_path.name}"
    shutil.copy2(font_path, copied_font)
    shutil.copy2(license_path, copied_license)
    font = ImageFont.truetype(copied_font, size=34)

    rows: list[dict] = []
    for example in examples:
        text_path = media_dir / f"{example.id}.txt"
        clean_path = media_dir / f"{example.id}.clean.png"
        _write_text(text_path, example.input)
        render_clean(example.id, example.input, font).save(clean_path, "PNG", optimize=True)
        for channel, input_path in (("text", text_path), ("clean", clean_path)):
            rows.append({
                "id": f"{example.id}-{channel}",
                "input": example.input,
                "expected": example.expected,
                "split": example.split,
                "tags": example.tags,
                "src_id": example.id,
                "channel": channel,
                "input_file": input_path.relative_to(ROOT).as_posix(),
                "input_sha256": sha256(input_path),
            })
    docs_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--font-license", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    rows = build(args.source, args.out_dir, args.font, args.font_license, force=args.force)
    counts = {channel: sum(row["channel"] == channel for row in rows) for channel in ("text", "clean")}
    print(f"записано {len(rows)} рядків: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
