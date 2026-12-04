"""SQL for BM25 ranking over a ``tsvector`` column.

PostgreSQL's ``ts_rank`` scores term frequency but has no notion of how rare a
term is across the collection, so a common morpheme such as ``하다`` weighs
as much as a rare proper noun. BM25 needs two collection statistics:

* document frequency per lexeme, kept in ``<table>_bm25_terms``;
* document count and total document length, kept in ``<table>_bm25_stats``.

Scoring also needs each document's term frequencies and length. Reading them
from the ``tsvector`` at query time means unpacking every candidate document,
which gets slow as the collection grows, so they are stored as an inverted
index (``<table>_bm25_postings``: lexeme, document id, term frequency,
document length). A query reads only the postings of its own words.

Statement-level triggers with transition tables keep all three up to date for
any INSERT, UPDATE or DELETE on the table, including writes that bypass
kohybrid. The documents table itself needs no extra columns.
"""

from __future__ import annotations

from psycopg import sql

# Default BM25 parameters (Robertson et al.; also Lucene/Elasticsearch defaults).
DEFAULT_K1 = 1.2
DEFAULT_B = 0.75


class Bm25Names:
    """Identifiers of the helper objects for a documents table."""

    def __init__(self, table: str) -> None:
        parts = table.split(".")
        schema = parts[:-1]
        name = parts[-1]
        self.terms = sql.Identifier(*schema, f"{name}_bm25_terms")
        self.stats = sql.Identifier(*schema, f"{name}_bm25_stats")
        self.postings = sql.Identifier(*schema, f"{name}_bm25_postings")
        self.postings_doc_index = sql.Identifier(f"{name}_bm25_postings_doc_idx")
        self.function = sql.Identifier(*schema, f"{name}_bm25_maintain")
        self.trigger_insert = sql.Identifier(f"{name}_bm25_insert")
        self.trigger_update = sql.Identifier(f"{name}_bm25_update")
        self.trigger_delete = sql.Identifier(f"{name}_bm25_delete")


# Total number of positions in a tsvector = token count of the document.
_DOC_LENGTH = "(SELECT COALESCE(sum(GREATEST(cardinality(u.positions), 1)), 0) FROM unnest({col}) u)"

# Postings rows (lexeme, doc_id, tf, dl) for every document in {rows} aliased {alias}.
_POSTINGS = (
    "SELECT x.lexeme, {alias}.id, GREATEST(cardinality(x.positions), 1), dl.len "
    "FROM {rows} {alias} CROSS JOIN LATERAL ({doc_len}) AS dl(len) "
    "CROSS JOIN LATERAL unnest({alias}.tsv) AS x"
)


def _postings_select(rows: str, alias: str) -> str:
    doc_len = _DOC_LENGTH.format(col=f"{alias}.tsv").strip("()")
    return _POSTINGS.format(rows=rows, alias=alias, doc_len=doc_len)


def setup_statements(table: sql.Composable, names: Bm25Names) -> list:
    """Statements that create the statistics tables, function and triggers."""
    old_len = sql.SQL(_DOC_LENGTH.format(col="o.tsv"))
    new_len = sql.SQL(_DOC_LENGTH.format(col="n.tsv"))
    function_body = sql.SQL(
        """
CREATE OR REPLACE FUNCTION {function}() RETURNS trigger LANGUAGE plpgsql AS $kohybrid$
BEGIN
  IF TG_OP IN ('UPDATE', 'DELETE') THEN
    DELETE FROM {postings} p USING old_rows o WHERE p.doc_id = o.id;
    UPDATE {terms} AS t SET df = t.df - d.c
      FROM (SELECT l AS lexeme, count(*) AS c
              FROM old_rows o, unnest(tsvector_to_array(o.tsv)) AS l
             GROUP BY l ORDER BY l) AS d
     WHERE t.lexeme = d.lexeme;
    UPDATE {stats} SET
      n_docs = n_docs - (SELECT count(*) FROM old_rows),
      total_len = total_len - (SELECT COALESCE(sum({old_len}), 0) FROM old_rows o);
  END IF;
  IF TG_OP IN ('INSERT', 'UPDATE') THEN
    INSERT INTO {postings} (lexeme, doc_id, tf, dl) {new_postings};
    INSERT INTO {terms} AS t (lexeme, df)
      SELECT l, count(*) FROM new_rows n, unnest(tsvector_to_array(n.tsv)) AS l
       GROUP BY l ORDER BY l
    ON CONFLICT (lexeme) DO UPDATE SET df = t.df + EXCLUDED.df;
    UPDATE {stats} SET
      n_docs = n_docs + (SELECT count(*) FROM new_rows),
      total_len = total_len + (SELECT COALESCE(sum({new_len}), 0) FROM new_rows n);
  END IF;
  RETURN NULL;
END
$kohybrid$
"""
    ).format(
        function=names.function,
        terms=names.terms,
        stats=names.stats,
        postings=names.postings,
        old_len=old_len,
        new_len=new_len,
        new_postings=sql.SQL(_postings_select("new_rows", "n")),
    )

    return [
        sql.SQL("CREATE TABLE IF NOT EXISTS {} (lexeme text PRIMARY KEY, df bigint NOT NULL)").format(names.terms),
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS {} (id boolean PRIMARY KEY DEFAULT true CHECK (id), "
            "n_docs bigint NOT NULL, total_len bigint NOT NULL)"
        ).format(names.stats),
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS {} (lexeme text NOT NULL, doc_id text NOT NULL, "
            "tf integer NOT NULL, dl integer NOT NULL, PRIMARY KEY (lexeme, doc_id))"
        ).format(names.postings),
        sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (doc_id)").format(names.postings_doc_index, names.postings),
        function_body,
        sql.SQL("DROP TRIGGER IF EXISTS {} ON {}").format(names.trigger_insert, table),
        sql.SQL("DROP TRIGGER IF EXISTS {} ON {}").format(names.trigger_update, table),
        sql.SQL("DROP TRIGGER IF EXISTS {} ON {}").format(names.trigger_delete, table),
        sql.SQL(
            "CREATE TRIGGER {} AFTER INSERT ON {} REFERENCING NEW TABLE AS new_rows "
            "FOR EACH STATEMENT EXECUTE FUNCTION {}()"
        ).format(names.trigger_insert, table, names.function),
        sql.SQL(
            "CREATE TRIGGER {} AFTER UPDATE ON {} REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows "
            "FOR EACH STATEMENT EXECUTE FUNCTION {}()"
        ).format(names.trigger_update, table, names.function),
        sql.SQL(
            "CREATE TRIGGER {} AFTER DELETE ON {} REFERENCING OLD TABLE AS old_rows "
            "FOR EACH STATEMENT EXECUTE FUNCTION {}()"
        ).format(names.trigger_delete, table, names.function),
    ]


def rebuild_statements(table: sql.Composable, names: Bm25Names) -> list:
    """Statements that recompute the statistics from the documents table."""
    doc_len = sql.SQL(_DOC_LENGTH.format(col="d.tsv"))
    return [
        sql.SQL("LOCK TABLE {} IN SHARE MODE").format(table),
        sql.SQL("TRUNCATE {}, {}").format(names.terms, names.postings),
        sql.SQL("INSERT INTO {} (lexeme, doc_id, tf, dl) {}").format(
            names.postings, sql.SQL(_postings_select("{}", "d")).format(table)
        ),
        sql.SQL(
            "INSERT INTO {} (lexeme, df) SELECT l, count(*) FROM {} d, unnest(tsvector_to_array(d.tsv)) AS l GROUP BY l"
        ).format(names.terms, table),
        sql.SQL("DELETE FROM {}").format(names.stats),
        sql.SQL("INSERT INTO {} (n_docs, total_len) SELECT count(*), COALESCE(sum({}), 0) FROM {} d").format(
            names.stats, doc_len, table
        ),
        sql.SQL("ANALYZE {}").format(names.postings),
    ]


def drop_statements(table: sql.Composable, names: Bm25Names, *, table_exists: bool = True) -> list:
    statements = []
    if table_exists:
        statements += [
            sql.SQL("DROP TRIGGER IF EXISTS {} ON {}").format(trigger, table)
            for trigger in (names.trigger_insert, names.trigger_update, names.trigger_delete)
        ]
    statements += [
        sql.SQL("DROP FUNCTION IF EXISTS {}()").format(names.function),
        sql.SQL("DROP TABLE IF EXISTS {}").format(names.terms),
        sql.SQL("DROP TABLE IF EXISTS {}").format(names.stats),
        sql.SQL("DROP TABLE IF EXISTS {}").format(names.postings),
    ]
    return statements


def keyword_cte(table: sql.Composable, names: Bm25Names, where: sql.Composable) -> sql.Composable:
    """``kw`` CTE ranking matches by BM25.

    Expects parameters ``tsquery`` (match condition), ``lexemes`` (distinct
    query lexemes, text[]), ``k1``, ``b`` and ``n`` (candidate limit).
    """
    return sql.SQL(
        "kw AS ("
        " SELECT scored.id, row_number() OVER (ORDER BY scored.score DESC, scored.id) AS rank FROM ("
        "  SELECT p.doc_id AS id, sum("
        "    ln(1 + (s.n_docs - tm.df + 0.5) / (tm.df + 0.5))"
        "    * p.tf * (%(k1)s + 1) / (p.tf + %(k1)s * (1 - %(b)s + %(b)s * p.dl / s.avgdl))"
        "  ) AS score"
        "  FROM {terms} tm"
        "  JOIN {postings} p ON p.lexeme = tm.lexeme"
        "  CROSS JOIN (SELECT n_docs::float8 AS n_docs,"
        "                     GREATEST(total_len::float8 / NULLIF(n_docs, 0), 1) AS avgdl FROM {stats}) AS s"
        "  WHERE tm.lexeme = ANY(%(lexemes)s::text[])"
        "  GROUP BY p.doc_id"
        " ) AS scored"
        " JOIN {table} t ON t.id = scored.id,"
        " (SELECT CAST(%(tsquery)s AS tsquery) AS q) AS qq"
        " WHERE t.tsv @@ qq.q AND {where}"
        " ORDER BY scored.score DESC, scored.id LIMIT %(n)s)"
    ).format(table=table, where=where, terms=names.terms, postings=names.postings, stats=names.stats)
