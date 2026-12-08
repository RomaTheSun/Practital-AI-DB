"""Локальна перевірка витягнутих полів і безпечний repair-запит (крок 05)."""
import re
import json
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Violation:
    code: str
    message: str
    fields: tuple[str, ...]


def verify(fields: dict | None) -> list[Violation]:
    fields = fields or {}
    errors: list[Violation] = []
    if not re.fullmatch(r"[A-Z]{2}-\d{4,6}", str(fields.get("doc_no", ""))):
        errors.append(Violation("doc_no_format", "Номер має формат дві великі літери-4..6 цифр.", ("doc_no",)))
    total = fields.get("total")
    if not isinstance(total, (int, float)) or isinstance(total, bool) or not 0 <= total <= 1_000_000:
        errors.append(Violation("total_range", "Сума має бути числом від 0 до 1000000.", ("total",)))
    items = fields.get("items")
    if not isinstance(items, list) or not items:
        errors.append(Violation("items_nonempty", "Потрібна непорожня множина позицій.", ("items",)))
    note = fields.get("note")
    payment = re.search(r"Дата платежу:\s*(\d{4}-\d{2}-\d{2})", note) if isinstance(note, str) else None
    if payment:
        try:
            if date.fromisoformat(payment.group(1)) < date.fromisoformat(str(fields.get("issued_on", ""))):
                errors.append(Violation("payment_before_issue", "Дата платежу не може передувати даті видачі.", ("issued_on", "note")))
        except ValueError:
            errors.append(Violation("date_format", "Дати мають бути дійсними ISO-датами.", ("issued_on", "note")))
    return errors


def repair_messages(parsed: dict | None, violations: list[Violation]) -> list[dict]:
    """Один repair-прохід бачить тільки відповідь моделі та правила, не набір."""
    problems = [{"code": item.code, "message": item.message, "fields": item.fields} for item in violations]
    return [{"role": "system", "content": "Виправ лише JSON за переліченими правилами. Не вигадуй нових фактів."}, {"role": "user", "content": json.dumps({"parsed": parsed, "violations": problems}, ensure_ascii=False)}]
