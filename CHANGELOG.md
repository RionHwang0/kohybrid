# Changelog

## 0.1.0

- `KoreanTokenizer`: Kiwi-based lexemes (nouns, numbers, foreign words,
  dictionary-form verbs and adjectives) for keyword search.
- `tsvector_literal` / `tsquery_literal`: pass lexemes to PostgreSQL without
  re-parsing.
- `HybridStore`: table and index creation, upsert, delete, and keyword,
  vector or hybrid (RRF) search with metadata filters.
- KorQuAD 1.0 keyword retrieval benchmark.
