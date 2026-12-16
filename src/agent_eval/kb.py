"""The knowledge base: one markdown article per file."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    body: str

    @property
    def sentences(self) -> list[str]:
        return [s.strip() for s in _SENTENCE_SPLIT.split(self.body.replace("\n", " ")) if s.strip()]


def load_kb(path: Path | None = None) -> list[Doc]:
    docs = []
    for file in sorted((path or DATA_DIR / "kb").glob("*.md")):
        lines = file.read_text().strip().splitlines()
        title = lines[0].lstrip("# ").strip()
        docs.append(Doc(file.stem, title, "\n".join(lines[1:]).strip()))
    return docs
