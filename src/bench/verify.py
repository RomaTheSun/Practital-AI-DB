"""Локальна перевірка витягнутих полів і безпечний repair-запит (крок 05)."""
import re
import json
from dataclasses import dataclass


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
    elif isinstance(total, (int, float)) and total < sum(item.get("qty", 0) for item in items if isinstance(item, dict)):
        errors.append(Violation("total_vs_items", "Сума не може бути меншою за суму кількостей позицій.", ("total", "items")))
    return errors


def repair_messages(parsed: dict | None, violations: list[Violation]) -> list[dict]:
    """Один repair-прохід бачить тільки відповідь моделі та правила, не набір."""
    problems = [{"code": item.code, "message": item.message, "fields": item.fields} for item in violations]
    return [{"role": "system", "content": "Виправ лише JSON за переліченими правилами. Не вигадуй нових фактів."}, {"role": "user", "content": json.dumps({"parsed": parsed, "violations": problems}, ensure_ascii=False)}]
