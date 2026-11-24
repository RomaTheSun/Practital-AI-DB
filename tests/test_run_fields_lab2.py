from bench import clients, data, run


def test_fill_turn_records_document_field_matches():
    example = data.Example("s001", "x", "postgresql", "test", [], fields={"doc_no": "IN-1000", "total": 1.0, "issued_on": "2026-10-20", "items": [{"name": "x", "qty": 1}], "note": None, "label": "postgresql"})
    turn = clients.Turn('{"doc_no":"IN-1000","total":1,"issued_on":"2026-10-20","items":[{"name":"x","qty":1}],"note":null,"label":"postgresql"}', None, None, [], clients.Usage(), "stop", 1, "fake", {})
    row = data.new_row()
    run.fill_turn(row, example, turn, "A")
    assert row["correct"] is True and all(row["fields_correct"].values())
