"""The list of model files Dumbledore knows how to download.

Every entry pins a SHA-256, so a changed or tampered file is refused. The list ships
empty until a tuned model is published; `dumbledore model fetch --url ... --sha256 ...`
works with any GGUF file in the meantime.
"""

from __future__ import annotations

import json
import re
from importlib import resources
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

FILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,78}\.gguf$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class CatalogError(Exception):
    pass


class CatalogEntry(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,60}$")
    file: str
    url: str
    sha256: str
    size_bytes: int = Field(gt=0)
    license: str
    description: str = ""

    @field_validator("file")
    @classmethod
    def _file_name(cls, value: str) -> str:
        if not FILE_NAME_RE.match(value):
            raise ValueError(f"bad file name: {value!r}")
        return value

    @field_validator("sha256")
    @classmethod
    def _sha(cls, value: str) -> str:
        if not SHA256_RE.match(value):
            raise ValueError("sha256 must be 64 lowercase hex characters")
        return value


def load_catalog(text: str | None = None) -> list[CatalogEntry]:
    if text is None:
        text = (
            resources.files("dumbledore.models")
            .joinpath("catalog.json")
            .read_text(encoding="utf-8")
        )
    try:
        raw = json.loads(text)
        return [CatalogEntry.model_validate(item) for item in raw.get("models", [])]
    except (ValueError, ValidationError, AttributeError) as exc:
        raise CatalogError(f"The model catalog is not valid: {exc}") from exc


def find_entry(name: str, entries: list[CatalogEntry]) -> CatalogEntry | None:
    for entry in entries:
        if entry.name == name:
            return entry
    return None


def downloaded(models_dir: Path) -> list[Path]:
    if not models_dir.is_dir():
        return []
    return sorted(p for p in models_dir.glob("*.gguf") if p.is_file())
