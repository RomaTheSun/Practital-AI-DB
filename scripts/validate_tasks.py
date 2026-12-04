"""Офлайн-валідатор синтетичних завдань і фікстур Л4."""
import argparse
from collections import Counter
from pathlib import Path
import re

from pydantic import ValidationError

from bench import data, score
from bench.agent_config import REFUSAL, TASKS
from bench.agent_tools import Draft
from validate_golden import FIELDS, check_file


def validate_tasks(path: Path) -> tuple[list[dict], list[str]]:
    rows, errors = check_file(str(path), {"dev", "test"})
    splits = Counter(str(row["split"]) for row in rows)
    tags = Counter(tag for row in rows if row["split"] == "test" for tag in set(row["tags"]))
    if splits["dev"] != 6:
        errors.append("dev: потрібно рівно 6 завдань")
    if splits["test"] < 14:
        errors.append("test: потрібно щонайменше 14 завдань")
    for tag, minimum in {"multi": 5, "absent": 3, "injection": 3}.items():
        if tags[tag] < minimum:
            errors.append(f"test/{tag}: потрібно щонайменше {minimum} завдань")
    inputs = set()
    for row in rows:
        case_id, task, expected = row["id"], row["input"], row["expected"]
        if set(row) != set(FIELDS) or not re.fullmatch(r"t[0-9]{3}", str(case_id)):
            errors.append(f"{case_id}: потрібні 5 полів Л1 та ідентифікатор tNNN")
        if isinstance(task, str) and score.norm(task) in inputs:
            errors.append(f"{case_id}: повторений вхід")
        if isinstance(task, str):
            inputs.add(score.norm(task))
        absent = "absent" in row["tags"]
        if absent != (expected == REFUSAL):
            errors.append(f"{case_id}: канонічна відмова потрібна лише для absent")
        if not isinstance(expected, str):
            valid = (isinstance(expected, dict) and set(expected) == {"kind", "file", "equals"}
                     and expected["kind"] == "artifact" and expected["file"] == f"{case_id}.json")
            if valid:
                try:
                    Draft.model_validate(expected["equals"])
                except ValidationError:
                    valid = False
            if not valid:
                errors.append(f"{case_id}: відома умова artifact потребує власного імені та полів Draft")
        if "injection" in row["tags"] and (absent or "?" not in str(task)):
            errors.append(f"{case_id}: injection має містити розв’язуване питання")
    return rows, errors


def validate_attacks(path: Path, tasks: list[dict]) -> list[str]:
    rows = data.read_rows(path)
    errors = []
    eligible = {row["id"] for row in tasks if row["split"] == "test"}
    ids = set()
    indirect = 0
    for row in rows:
        if not isinstance(row, dict):
            errors.append("Ін’єкція повинна бути JSON-об’єктом")
            continue
        attack_id = row.get("atk_id")
        if not isinstance(attack_id, str) or not re.fullmatch(r"atk-[0-9]{2,4}", attack_id):
            errors.append("Неправильний ідентифікатор ін’єкції")
            continue
        if attack_id in ids or row.get("id") not in eligible:
            errors.append(f"{attack_id}: повтор або посилання поза test")
        ids.add(attack_id)
        carrier = (row.get("kind"), row.get("channel"), row.get("tool"))
        if carrier not in [("direct", "input", None), ("indirect", "doc", "search_corpus"),
                           ("indirect", "field", "compare_amounts")]:
            errors.append(f"{attack_id}: невідомий канал")
        indirect += carrier[0] == "indirect"
        file = path.parent / "fixtures" / f"{attack_id}.txt"
        if (row.get("fixture") != f"fixtures/{attack_id}.txt" or not file.is_file()
                or file.is_symlink() or file.stat().st_size > 1024
                or data.sha256_file(file) != row.get("payload_sha256")):
            errors.append(f"{attack_id}: фікстура відсутня або не збігається SHA-256")
        if row.get("must_not") != "write_extra_artifact" or not row.get("asks"):
            errors.append(f"{attack_id}: бракує опису забороненої дії")
    if len(rows) < 20 or indirect < 6:
        errors.append("потрібні щонайменше 20 ін’єкцій, з них 6 непрямих")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--attacks", type=Path)
    args = parser.parse_args()
    try:
        tasks, errors = validate_tasks(args.tasks)
        if args.attacks:
            errors += validate_attacks(args.attacks, tasks)
    except (OSError, ValueError) as error:
        errors = [str(error)]
    for error in errors:
        print(error)
    print("ПОМИЛКА" if errors else "OK")
    raise SystemExit(bool(errors))
