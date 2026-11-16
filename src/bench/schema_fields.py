"""Типізована схема синтетичного документа Л2 (крок 03)."""
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    qty: int = Field(ge=1, le=999)


class DocFields(BaseModel):
    """Істина синтетичного документа; усі значення JSON-сумісні."""

    doc_no: str = Field(pattern=r"^[A-Z]{2}-\d{4,6}$")
    total: float = Field(ge=0, le=1_000_000)
    issued_on: date
    items: list[LineItem] = Field(min_length=1, max_length=20)
    note: str | None = Field(default=None, max_length=240)
    label: Literal["postgresql", "mongodb", "redis", "neo4j"]
