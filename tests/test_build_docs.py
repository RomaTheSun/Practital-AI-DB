import sys
from pathlib import Path

from PIL import ImageFont

from bench.data import Example

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import build_docs  # noqa: E402


def example(identifier: str, split: str, tags: list[str]) -> Example:
    return Example(identifier, "Короткий опис вимог до сховища.", "redis", split, tags)


def test_selects_test_union_without_duplicate_rows():
    rows = [
        example("q", "test", ["q15"]),
        example("both", "test", ["q15", "injection"]),
        example("inj", "test", ["injection"]),
        example("dev", "dev", ["q15"]),
        example("plain", "test", []),
    ]

    assert [row.id for row in build_docs.select_sources(rows)] == ["q", "both", "inj"]


def test_render_is_deterministic_and_within_long_side():
    font = ImageFont.load_default(size=28)

    first = build_docs.render_clean("t01", "Транзакції, SQL і зовнішні ключі.", font)
    second = build_docs.render_clean("t01", "Транзакції, SQL і зовнішні ключі.", font)

    assert first.tobytes() == second.tobytes()
    assert first.size == second.size
    assert max(first.size) <= build_docs.MAX_LONG_SIDE
