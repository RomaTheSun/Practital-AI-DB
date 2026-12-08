from datetime import date
from decimal import Decimal
import runpy
from pathlib import Path

import pytest
from pydantic import ValidationError

from bench.schema_fields import DocFields
from bench.score import norm_date, norm_list, norm_number

GEN_DOCS = runpy.run_path(Path(__file__).parents[1] / "scripts" / "gen_docs.py")


def test_schema_covers_six_required_field_kinds():
    valid = DocFields.model_validate({"doc_no": "IN-1000", "total": 12.5, "issued_on": "2026-10-20", "items": [{"name": "кабель", "qty": 2}], "note": None, "label": "redis"})
    assert valid.issued_on == date(2026, 10, 20)
    with pytest.raises(ValidationError):
        DocFields.model_validate({**valid.model_dump(), "doc_no": "bad"})


def test_field_normalizers_handle_ukrainian_values():
    assert norm_number("12\u00a0345,67 грн") == Decimal("12345.67")
    assert norm_date("20 жовтня 2026 р.") == "2026-10-20"
    assert norm_list([{"name": " Кабель ", "qty": "2"}]) == [("кабель", 2)]


def test_generator_is_deterministic_and_has_required_strata():
    first, second = GEN_DOCS["build"](20261116), GEN_DOCS["build"](20261116)
    assert first == second and len(first) == 30
    assert sum(row["split"] == "dev" for row in first) == 8
    assert sum(row["split"] == "test" for row in first) == 22
    assert sum("qc" in row["tags"] for row in first) == 15
    assert {tag for row in first for tag in row["tags"]} >= set(GEN_DOCS["AWKWARD"])


def test_generated_document_exposes_label_to_extract():
    record = GEN_DOCS["build"](20261116)[0]
    text = GEN_DOCS["document_text"](record["fields"], None)
    assert f"Сховище: {record['fields']['label']}" in text
