"""Build PostgreSQL ``tsvector`` / ``tsquery`` literals from lexemes.

Lexemes are passed to PostgreSQL as literals instead of through
``to_tsvector``. Every text search parser re-splits its input on
punctuation, which would undo the morpheme analysis (``C++`` loses its
pluses, hyphenated words are split again). Literals keep each lexeme exactly
as the tokenizer produced it.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable, List, Sequence

# PostgreSQL limits: lexeme length < 2048 bytes, positions 1..16383,
# at most 256 positions per lexeme.
MAX_LEXEME_BYTES = 2047
MAX_POSITION = 16383
MAX_POSITIONS_PER_LEXEME = 256


def _quote(lexeme: str) -> str:
    return "'" + lexeme.replace("\\", "\\\\").replace("'", "''") + "'"


def _usable(lexeme: str) -> bool:
    return bool(lexeme) and len(lexeme.encode("utf-8")) <= MAX_LEXEME_BYTES


def tsvector_literal(lexemes: Sequence[str]) -> str:
    """Return a ``tsvector`` literal with one position per occurrence.

    >>> tsvector_literal(["서울", "수도", "서울"])
    "'서울':1,3 '수도':2"
    """
    positions: "OrderedDict[str, List[int]]" = OrderedDict()
    for index, lexeme in enumerate(lexemes, start=1):
        if not _usable(lexeme):
            continue
        slots = positions.setdefault(lexeme, [])
        if len(slots) < MAX_POSITIONS_PER_LEXEME:
            slots.append(min(index, MAX_POSITION))
    parts = []
    for lexeme, slots in positions.items():
        # Positions beyond the limit are clamped to the same value; keep them unique.
        unique = sorted(set(slots))
        parts.append(f"{_quote(lexeme)}:{','.join(map(str, unique))}")
    return " ".join(parts)


def tsquery_literal(lexemes: Iterable[str], operator: str = "|") -> str:
    """Return a ``tsquery`` literal joining distinct lexemes with ``operator``.

    ``|`` (the default) matches documents containing any query word and lets
    ranking sort them, which suits retrieval for RAG. Use ``&`` to require
    every word.

    Returns an empty string when there are no usable lexemes.
    """
    if operator not in ("|", "&"):
        raise ValueError("operator must be '|' or '&'")
    seen = OrderedDict((lexeme, None) for lexeme in lexemes if _usable(lexeme))
    return f" {operator} ".join(_quote(lexeme) for lexeme in seen)
