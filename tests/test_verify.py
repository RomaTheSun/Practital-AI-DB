from bench.verify import repair_messages, verify


def test_verify_has_three_rules_including_cross_field():
    bad = {"doc_no": "bad", "total": 1, "items": [{"name": "x", "qty": 2}], "issued_on": "2026-02-01", "note": "Дата платежу: 2026-01-01"}
    codes = {item.code for item in verify(bad)}
    assert {"doc_no_format", "payment_before_issue"} <= codes


def test_repair_prompt_excludes_dataset_input_and_expected():
    messages = repair_messages({"doc_no": "bad"}, verify({"doc_no": "bad"}))
    text = str(messages)
    assert "expected" not in text and "Вхід документа" not in text


def test_valid_dates_and_values_do_not_trigger_rules():
    assert verify({"doc_no": "IN-1000", "total": 100, "items": [{"name": "x", "qty": 2}], "issued_on": "2026-01-01", "note": "Дата платежу: 2026-02-01"}) == []


def test_invalid_total_and_empty_list_are_flagged():
    codes = {item.code for item in verify({"doc_no": "IN-1000", "total": -1, "items": []})}
    assert {"total_range", "items_nonempty"} <= codes


def test_invalid_calendar_date_is_flagged():
    codes = {item.code for item in verify({"doc_no": "IN-1000", "total": 1, "items": [{"name": "x", "qty": 1}], "issued_on": "2026-01-01", "note": "Дата платежу: 2026-02-30"})}
    assert "date_format" in codes
