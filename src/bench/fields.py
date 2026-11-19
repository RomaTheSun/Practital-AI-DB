"""Порівняння полів синтетичного документа для кроку 04."""
from bench.score import norm, norm_date, norm_list, norm_number


def field_matches(expected: dict, actual: dict | None) -> dict[str, bool]:
    """Повертає збіг по кожному полю; відсутня або невалідна відповідь — хибна."""
    actual = actual or {}
    return {
        "doc_no": norm(str(expected.get("doc_no", ""))) == norm(str(actual.get("doc_no", ""))),
        "total": norm_number(expected.get("total")) == norm_number(actual.get("total")),
        "issued_on": norm_date(expected.get("issued_on")) == norm_date(actual.get("issued_on")),
        "items": norm_list(expected.get("items")) == norm_list(actual.get("items")),
        "note": expected.get("note") == actual.get("note"),
        "label": norm(str(expected.get("label", ""))) == norm(str(actual.get("label", ""))),
    }
