from bench.fields import field_codes, field_matches


EXPECTED = {"doc_no": "IN-1000", "total": 12345.67, "issued_on": "2026-10-20", "items": [{"name": "Кабель", "qty": 2}], "note": None, "label": "redis"}


def test_invalid_response_is_wrong_even_when_optional_expected_is_null():
    assert not any(field_matches(EXPECTED, None).values())
    assert set(field_codes(EXPECTED, None).values()) == {"missing"}


def test_field_codes_distinguish_empty_missing_and_spurious():
    assert field_codes(EXPECTED, EXPECTED)["note"] == "empty_ok"
    assert field_codes(EXPECTED, {**EXPECTED, "note": "вигадане"})["note"] == "spurious"
    assert field_codes(EXPECTED, {**EXPECTED, "total": None})["total"] == "missing"


def test_field_matches_normalizes_number_date_and_list():
    actual = {**EXPECTED, "total": "12\u00a0345,67 грн", "issued_on": "20 жовтня 2026 р.", "items": [{"name": " кабель ", "qty": "2"}]}
    assert all(field_matches(EXPECTED, actual).values())


def test_field_matches_keeps_optional_presence_separate():
    actual = {**EXPECTED, "note": "вигадане"}
    matches = field_matches(EXPECTED, actual)
    assert matches["note"] is False and all(value for key, value in matches.items() if key != "note")
