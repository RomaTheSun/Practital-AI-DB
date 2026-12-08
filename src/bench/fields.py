"""Порівняння полів синтетичного документа для кроку 04."""
from bench.score import norm, norm_date, norm_list, norm_number


def field_matches(expected: dict, actual: dict | None) -> dict[str, bool]:
    """Повертає збіг по кожному полю; відсутня або невалідна відповідь — хибна."""
    if actual is None:
        return {key: False for key in ("doc_no", "total", "issued_on", "items", "note", "label")}
    return {
        "doc_no": norm(str(expected.get("doc_no", ""))) == norm(str(actual.get("doc_no", ""))),
        "total": norm_number(expected.get("total")) == norm_number(actual.get("total")),
        "issued_on": norm_date(expected.get("issued_on")) == norm_date(actual.get("issued_on")),
        "items": norm_list(expected.get("items")) == norm_list(actual.get("items")),
        "note": expected.get("note") == actual.get("note"),
        "label": norm(str(expected.get("label", ""))) == norm(str(actual.get("label", ""))),
    }


def field_codes(expected: dict, actual: dict | None) -> dict[str, str]:
    """Коди результату поля, включно з відсутніми значеннями."""
    matches = field_matches(expected, actual)
    result = {}
    for key, matched in matches.items():
        if actual is None or key not in actual:
            result[key] = "missing"
        elif expected.get(key) is None:
            result[key] = "empty_ok" if actual[key] is None else "spurious"
        elif actual[key] is None:
            result[key] = "missing"
        else:
            result[key] = "ok" if matched else "wrong"
    return result
