from bench.verify import repair_messages, verify


def test_verify_has_three_rules_including_cross_field():
    bad = {"doc_no": "bad", "total": 1, "items": [{"name": "x", "qty": 2}]}
    codes = {item.code for item in verify(bad)}
    assert {"doc_no_format", "total_vs_items"} <= codes


def test_repair_prompt_excludes_dataset_input_and_expected():
    messages = repair_messages({"doc_no": "bad"}, verify({"doc_no": "bad"}))
    text = str(messages)
    assert "expected" not in text and "Вхід документа" not in text
