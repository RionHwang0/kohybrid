"""Korean hybrid search (morpheme keyword search + pgvector) for PostgreSQL."""

from typing import TYPE_CHECKING

from .pgtext import tsquery_literal, tsvector_literal
from .tokenizer import KoreanTokenizer

if TYPE_CHECKING:
    from .store import HybridStore, SearchResult

__all__ = [
    "HybridStore",
    "KoreanTokenizer",
    "SearchResult",
    "tsquery_literal",
    "tsvector_literal",
]

__version__ = "0.3.0"


def __getattr__(name):
    # The store needs psycopg, whose import fails on machines without the
    # PostgreSQL client library. Load it only when it is used, so the
    # tokenizer works everywhere.
    if name in ("HybridStore", "SearchResult"):
        from . import store

        return getattr(store, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
