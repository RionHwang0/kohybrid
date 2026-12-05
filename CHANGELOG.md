# Changelog

## 0.3.0

- Measure PostgreSQL storage for the documents table, indexes and BM25 helpers with `HybridStore.storage_usage()`. Added a managed-database example and footprint reporting to the KorQuAD benchmark.

## 0.2.1

- `import kohybrid` no longer imports psycopg. `KoreanTokenizer` and the
  literal helpers now work on machines without the PostgreSQL client library;
  `HybridStore` loads psycopg when it is first used.

## 0.2.0

- BM25 keyword ranking, now the default (`ranking="bm25"`). Document
  frequencies, document lengths and an inverted index are kept in helper
  tables by statement-level triggers. KorQuAD 1.0 Recall@1 0.882 -> 0.896.
- `HybridStore.enable_bm25()` upgrades tables created with 0.1;
  `rebuild_bm25_stats()` recomputes statistics after `TRUNCATE` or other
  writes that skip triggers. `ranking="ts_rank"` keeps the 0.1 behavior.
- `kohybrid.langchain.KohybridRetriever` (install with `kohybrid[langchain]`).
- `add()` writes each batch with a single `INSERT ... SELECT FROM unnest(...)`.
- `drop_table()` also removes the BM25 helper objects.

## 0.1.0

- `KoreanTokenizer`: Kiwi-based lexemes (nouns, numbers, foreign words,
  dictionary-form verbs and adjectives) for keyword search.
- `tsvector_literal` / `tsquery_literal`: pass lexemes to PostgreSQL without
  re-parsing.
- `HybridStore`: table and index creation, upsert, delete, and keyword,
  vector or hybrid (RRF) search with metadata filters.
- KorQuAD 1.0 keyword retrieval benchmark.
