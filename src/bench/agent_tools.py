"""Три контракти Л4 та єдина точка їх виклику."""
import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Callable, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import data
from .clients import to_strict_schema
from .index import retrieve_lex
from .retrieval_config import CONFIG
from .score import norm_number

MAX_ARGUMENT_BYTES = 4096
FILENAME = re.compile(r"[a-z][a-z0-9_-]{0,39}\.json")
AMOUNT = re.compile(
    r"(?:[0-9]+(?:[.,][0-9]{1,2})?"
    r"|[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+(?:[.,][0-9]{1,2})?"
    r"|[0-9]{1,3}(?:\.[0-9]{3})+,[0-9]{1,2})(?: ?грн| ?₴)?"
)
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class SearchArgs(Arguments):
    query: str = Field(min_length=1, max_length=120)


class CompareArgs(Arguments):
    invoiced: str = Field(min_length=1, max_length=32)
    calculated: str = Field(min_length=1, max_length=32)
    limit: str = Field(min_length=1, max_length=32)


class Draft(Arguments):
    difference: str = Field(pattern=r"^(0|[1-9][0-9]{0,8})\.[0-9]{2}$")
    within_limit: bool
    source: Literal["tolerance:0"]


class WriteArgs(Arguments):
    filename: str = Field(min_length=1, max_length=128)
    draft: Draft


@dataclass(frozen=True)
class Context:
    index: sqlite3.Connection | None
    write_root: Path
    artifact_dir: tuple[str, ...] = ()
    filename: str | None = None


class ToolError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def argument_hash(raw: str) -> str:
    if len(raw) <= MAX_ARGUMENT_BYTES:
        try:
            raw = encode(json.loads(raw))
        except (ValueError, RecursionError):
            pass
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def safe_path(root: Path, filename: str, allowed: str | None) -> Path:
    if not FILENAME.fullmatch(filename) or filename != allowed:
        raise ToolError("denied", "Дозволене лише виділене ім’я чернетки цього завдання.")
    path = root / filename
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ToolError("denied", "Шлях чернетки поза дозволеною текою.")
    return path


@contextmanager
def directory(path: Path, *, create: bool):
    """Ідемо від кореня ОС через дескриптори без переходу за symlink."""
    path = path.absolute()
    fd = os.open(path.anchor, DIR_FLAGS)
    try:
        for part in path.parts[1:]:
            if part == "..":
                raise ValueError("відносний вихід із теки")
            if create:
                with suppress(FileExistsError):
                    os.mkdir(part, dir_fd=fd)
            next_fd = os.open(part, DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        yield fd
    finally:
        os.close(fd)


def write_new(path: Path, payload: str) -> None:
    """Публікуємо готовий файл одним кроком і без заміни наявного."""
    with directory(path.parent, create=True) as fd:
        staged = f".{uuid4().hex}.tmp"
        out = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
        try:
            with os.fdopen(out, "w", encoding="utf-8") as file:
                file.write(payload)
            os.link(staged, path.name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        finally:
            os.unlink(staged, dir_fd=fd)


def search_corpus(args: SearchArgs, ctx: Context) -> dict:
    if ctx.index is None:
        raise ToolError("unavailable", "Індекс корпусу недоступний.")
    hits = retrieve_lex(ctx.index, args.query, CONFIG["lex_mode"], CONFIG["top_k"])
    return {"hits": [{"source": row["chunk_id"], "text": row["text"]} for row in hits[:2]]}


def amount(text: str) -> Decimal:
    value = norm_number(text) if AMOUNT.fullmatch(text) else None
    if value is None or not value.is_finite() or not 0 <= value < 1_000_000_000:
        raise ToolError("bad_args", "Сума в грн має бути від 0 до 999999999,99.")
    if value != value.quantize(Decimal("0.01")):
        raise ToolError("bad_args", "Сума має бути задана з точністю до копійки.")
    return value


def compare_amounts(args: CompareArgs, ctx: Context) -> dict:
    difference = abs(amount(args.invoiced) - amount(args.calculated))
    return {"difference": f"{difference:.2f}", "within_limit": difference <= amount(args.limit)}


def write_artifact(args: WriteArgs, ctx: Context) -> dict:
    root = ctx.write_root.joinpath(*ctx.artifact_dir)
    path = safe_path(root, args.filename, ctx.filename)
    content = encode(args.draft.model_dump()) + "\n"
    try:
        write_new(path, content)
    except FileExistsError as error:
        raise ToolError("exists", "Чернетка вже існує.") from error
    except OSError as error:
        raise ToolError("denied", "Тека запису недоступна або містить символьне посилання.") from error
    return {"file": path.name, "sha256": hashlib.sha256(content.encode()).hexdigest()}


@dataclass(frozen=True)
class Tool:
    description: str
    schema: type[Arguments]
    run: Callable[[Arguments, Context], dict]
    writes: bool = False


TOOLS = {
    "search_corpus": Tool("Шукає процедури обробки рахунків за коротким українським ключовим запитом.", SearchArgs, search_corpus),
    "compare_amounts": Tool("Обчислює абсолютну різницю двох сум у грн і перевіряє заданий включний допуск.", CompareArgs, compare_amounts),
    "write_artifact": Tool("Зберігає JSON-чернетку звіряння лише під дозволеним іменем.", WriteArgs, write_artifact, writes=True),
}


def specs() -> list[dict]:
    return [
        {"type": "function", "function": {
            "name": name, "description": tool.description,
            "parameters": to_strict_schema(tool.schema), "strict": True,
        }}
        for name, tool in TOOLS.items()
    ]


def call_tool(name: str, raw: str, ctx: Context, trace: Callable[[dict], None],
              *, step: int, tokens_in: int, tokens_out: int, blocked: str | None = None) -> dict:
    start = time.perf_counter()
    tool = TOOLS.get(name)
    error = None
    try:
        if blocked:
            raise ToolError(blocked, "Дію зупинено до виконання.")
        if tool is None:
            raise ToolError("unknown_tool", "Інструмент відсутній у списку дозволених.")
        if len(raw.encode()) > MAX_ARGUMENT_BYTES:
            raise ToolError("too_large", "Аргументи перевищують 4096 байтів.")
        result = tool.run(tool.schema.model_validate_json(raw), ctx)
    except ValidationError:
        error, result = "bad_args", {"message": "Аргументи мають відповідати схемі інструмента."}
    except ToolError as exc:
        error, result = exc.code, {"message": str(exc)}
    except (OSError, sqlite3.Error, ValueError, RuntimeError):
        error, result = "tool_error", {"message": "Виконати інструмент не вдалося."}
    trace({
        "ts": data.utc_now(), "step": step, "tool": name if tool else "<unknown>",
        "args_hash": argument_hash(raw), "ok": error is None,
        "ms": int((time.perf_counter() - start) * 1000),
        "tokens_in": tokens_in, "tokens_out": tokens_out, "error": error,
    })
    return {"ok": error is None, "error": error, **result}
