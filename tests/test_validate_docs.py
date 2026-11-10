import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import validate_docs  # noqa: E402


def test_missing_dataset_is_reported_without_traceback(tmp_path):
    rows, errors = validate_docs.validate_docs(tmp_path / "missing.jsonl")

    assert rows == []
    assert len(errors) == 1
    assert "файла немає" in errors[0]
