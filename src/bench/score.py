"""Оцінювання: нормалізація, інтервал Вілсона, розбір відповіді й правильність."""
import json
import math
import re
import unicodedata
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

LABELS = ("postgresql", "mongodb", "redis", "neo4j")
LABEL_PATTERN = re.compile(r"(?<!\w)(postgresql|mongodb|redis|neo4j)(?!\w)")
LAB3_REFUSAL = "у корпусі немає"


def norm(s: str) -> str:
    """NFC, уніфікація апострофів, стискання пробілів і casefold."""
    s = unicodedata.normalize("NFC", s).replace("’", "'").replace("ʼ", "'")
    return " ".join(s.split()).casefold()


def answer_correct(expected: str, text: str) -> bool:
    first, _, _ = text.strip().partition("\n")
    normalized = norm(expected)
    return bool(normalized) and normalized in norm(first)


def norm_number(value: object) -> Decimal | None:
    """Число без валют, NBSP/NNBSP і з українською комою."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float, Decimal)):
        try:
            return Decimal(str(value))
        except InvalidOperation:
            return None
    if not isinstance(value, str):
        return None
    text = value.strip().replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    for token in ("грн", "₴", "USD", "$", "€"):
        text = text.replace(token, "")
    if text.count(",") == 1 and text.count(".") >= 1:
        text = text.replace(".", "").replace(",", ".")
    elif text.count(",") == 1:
        text = text.replace(",", ".")
    elif text.count(".") > 1:
        text = text.replace(".", "")
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


_UA_MONTHS = {
    "січня": 1, "лютого": 2, "березня": 3, "квітня": 4, "травня": 5, "червня": 6,
    "липня": 7, "серпня": 8, "вересня": 9, "жовтня": 10, "листопада": 11, "грудня": 12,
}


def norm_date(value: object) -> str | None:
    """Повертає ISO-день для ISO, DD.MM.YYYY і української текстової дати."""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if not isinstance(value, str):
        return None
    text = " ".join(value.replace("р.", "").split())
    for pattern in ("%Y-%m-%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(text, pattern).date().isoformat()
        except ValueError:
            pass
    parts = text.split()
    if len(parts) == 3 and parts[1].casefold() in _UA_MONTHS:
        try:
            return date(int(parts[2]), _UA_MONTHS[parts[1].casefold()], int(parts[0])).isoformat()
        except ValueError:
            return None
    return None


def norm_list(value: object) -> list[tuple[str, int]] | None:
    """Канонічний список позицій зі збереженим порядком."""
    if not isinstance(value, list):
        return None
    normalized = []
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return None
        qty = norm_number(item.get("qty"))
        if qty is None or qty != qty.to_integral_value():
            return None
        normalized.append((norm(item["name"]), int(qty)))
    return normalized


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% інтервал Вілсона для частки k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, center - half), min(1.0, center + half))


def clean(text: str) -> str:
    """Прибирає приховане міркування і суцільну Markdown-огорожу JSON."""
    body = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I).strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, flags=re.S | re.I)
    return fence.group(1).strip() if fence else body


def _valid_label(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = norm(value)
    return value if value in LABELS else None


def parse_output(text: str) -> object | None:
    """Мітка з JSON, однозначного жирного виділення або однозначного тексту."""
    body = clean(text)
    try:
        decoded = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        decoded = None
    if isinstance(decoded, dict):
        label = _valid_label(decoded.get("label"))
        if label is not None:
            return label

    normalized = norm(body)
    bold = {
        label
        for label in LABELS
        if re.search(rf"\*\*\s*{re.escape(label)}\s*\*\*", normalized)
    }
    if bold:
        return next(iter(bold)) if len(bold) == 1 else None

    found = set(LABEL_PATTERN.findall(normalized))
    return next(iter(found)) if len(found) == 1 else None


def is_correct(expected, parsed_or_text) -> bool:
    """Порівнює expected з міткою у словнику, сирому тексті або вже розібраній мітці."""
    if isinstance(parsed_or_text, dict):
        got = _valid_label(parsed_or_text.get("label"))
    elif isinstance(parsed_or_text, str):
        direct = _valid_label(parsed_or_text)
        got = direct if direct is not None else parse_output(parsed_or_text)
    else:
        got = None
    return isinstance(got, str) and norm(str(expected)) == norm(got)
