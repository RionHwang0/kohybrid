"""Korean morpheme tokenizer that produces search lexemes.

PostgreSQL's built-in text search parsers split text on whitespace and
punctuation only. Korean attaches particles and endings directly to words
(``대한민국에서``, ``대한민국의``), so the default configurations index each
inflected form as a different word and keyword search misses most matches.

:class:`KoreanTokenizer` runs a morphological analyzer (Kiwi) and keeps only
the content-bearing morphemes, normalized so that the same word always
produces the same lexeme:

* nouns, numbers, foreign words and roots are kept as they are;
* verb and adjective stems get ``다`` appended (``먹었고`` -> ``먹다``);
* particles, endings, suffixes and punctuation are dropped;
* Latin text is lowercased.
"""

from __future__ import annotations

import re
import threading
from typing import Iterable, List, Optional, Sequence

# Kiwi part-of-speech tags whose surface form is kept as a lexeme.
DEFAULT_NOUN_TAGS = frozenset(
    {
        "NNG",  # common noun
        "NNP",  # proper noun
        "NR",  # numeral
        "SL",  # foreign (Latin) text
        "SH",  # Hanja
        "SN",  # number
        "XR",  # root
    }
)

# Predicate tags whose stem is converted to dictionary form (stem + 다).
DEFAULT_PREDICATE_TAGS = frozenset({"VV", "VA"})

# Kiwi marks irregular conjugations with a suffix such as "VA-I" or "VV-R".
_TAG_SUFFIX = re.compile(r"-[IR]$")


class KoreanTokenizer:
    """Turn Korean (and mixed Korean/English) text into search lexemes.

    The analyzer is created lazily and shared across calls; creating a Kiwi
    instance loads its model, which takes a noticeable amount of time.

    Args:
        include_predicates: Keep verbs and adjectives in dictionary form.
            Disable this to index nouns only.
        noun_tags: Kiwi tags kept as-is. Defaults to
            :data:`DEFAULT_NOUN_TAGS`.
        predicate_tags: Kiwi tags converted to dictionary form. Defaults to
            :data:`DEFAULT_PREDICATE_TAGS`.
        stopwords: Lexemes to drop after normalization.
        min_length: Drop lexemes shorter than this many characters. Korean
            single-syllable nouns (``산``, ``꽃``) are meaningful, so the
            default keeps them.
        kiwi: An existing ``kiwipiepy.Kiwi`` instance to reuse, for example
            one with a user dictionary loaded.
    """

    def __init__(
        self,
        *,
        include_predicates: bool = True,
        noun_tags: Optional[Iterable[str]] = None,
        predicate_tags: Optional[Iterable[str]] = None,
        stopwords: Optional[Iterable[str]] = None,
        min_length: int = 1,
        kiwi=None,
    ) -> None:
        self.include_predicates = include_predicates
        self.noun_tags = frozenset(noun_tags) if noun_tags is not None else DEFAULT_NOUN_TAGS
        self.predicate_tags = (
            frozenset(predicate_tags) if predicate_tags is not None else DEFAULT_PREDICATE_TAGS
        )
        self.stopwords = frozenset(stopwords or ())
        self.min_length = min_length
        self._kiwi = kiwi
        self._lock = threading.Lock()

    @property
    def kiwi(self):
        if self._kiwi is None:
            with self._lock:
                if self._kiwi is None:
                    from kiwipiepy import Kiwi

                    self._kiwi = Kiwi()
        return self._kiwi

    def _lexeme(self, form: str, tag: str) -> Optional[str]:
        tag = _TAG_SUFFIX.sub("", tag)
        if tag in self.noun_tags:
            lexeme = form.lower() if tag == "SL" else form
        elif self.include_predicates and tag in self.predicate_tags:
            lexeme = form + "다"
        else:
            return None
        lexeme = lexeme.strip()
        if len(lexeme) < self.min_length or lexeme in self.stopwords:
            return None
        return lexeme

    def tokenize(self, text: str) -> List[str]:
        """Return the lexemes of ``text`` in order, keeping duplicates.

        Duplicates are kept so that term frequency is preserved when the
        result is indexed.
        """
        if not text or not text.strip():
            return []
        lexemes = []
        for token in self.kiwi.tokenize(text):
            lexeme = self._lexeme(token.form, token.tag)
            if lexeme is not None:
                lexemes.append(lexeme)
        return lexemes

    def tokenize_batch(self, texts: Sequence[str]) -> List[List[str]]:
        """Tokenize many texts, using Kiwi's batch mode for speed."""
        results: List[List[str]] = []
        non_empty = [t if t and t.strip() else " " for t in texts]
        for text, tokens in zip(non_empty, self.kiwi.tokenize(non_empty)):
            if not text.strip():
                results.append([])
                continue
            lexemes = []
            for token in tokens:
                lexeme = self._lexeme(token.form, token.tag)
                if lexeme is not None:
                    lexemes.append(lexeme)
            results.append(lexemes)
        return results

    def to_document(self, text: str) -> str:
        """Return a space-separated lexeme string for ``to_tsvector('simple', ...)``."""
        return " ".join(self.tokenize(text))
