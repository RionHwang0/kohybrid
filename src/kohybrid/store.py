"""Hybrid (keyword + vector) search over a PostgreSQL table with pgvector."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from psycopg import sql

from . import bm25
from .pgtext import tsquery_literal, tsvector_literal
from .tokenizer import KoreanTokenizer

Embedding = Sequence[float]
EmbedFn = Callable[[List[str]], Sequence[Embedding]]

_DISTANCE_OPERATORS = {
    "cosine": ("<=>", "vector_cosine_ops"),
    "l2": ("<->", "vector_l2_ops"),
    "inner_product": ("<#>", "vector_ip_ops"),
}

SEARCH_MODES = ("hybrid", "keyword", "vector")
RANKINGS = ("bm25", "ts_rank")


@dataclass
class SearchResult:
    """One search hit.

    ``score`` is the fused RRF score in hybrid mode, the keyword rank score
    in keyword mode, and the similarity-ordered RRF score in vector mode.
    ``vector_rank`` and ``keyword_rank`` are 1-based ranks in each
    candidate list, or ``None`` when the document was not a candidate there.
    """

    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    vector_rank: Optional[int] = None
    keyword_rank: Optional[int] = None


def _vector_literal(embedding: Embedding) -> str:
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"


def _table_identifier(table: str) -> sql.Composable:
    parts = table.split(".")
    if len(parts) > 2 or not all(parts):
        raise ValueError(f"invalid table name: {table!r}")
    return sql.Identifier(*parts)


class HybridStore:
    """Store and search Korean documents with keyword and vector retrieval.

    Keyword search uses morpheme lexemes from :class:`KoreanTokenizer`
    stored in a ``tsvector`` column with a GIN index. Vector search uses a
    pgvector column with an HNSW index. Hybrid search fuses the two ranked
    lists with Reciprocal Rank Fusion inside a single SQL query.

    Args:
        conn: An open ``psycopg`` (version 3) connection.
        table: Table name, optionally schema-qualified (``"rag.docs"``).
        dimensions: Embedding size. Required for vector and hybrid search.
        embed: Function that embeds a list of texts. Used for documents and,
            unless ``embed_query`` is given, for queries.
        embed_query: Optional separate function for a single query, for
            models that embed queries differently from passages.
        tokenizer: Tokenizer to use. Defaults to ``KoreanTokenizer()``.
        distance: ``"cosine"`` (default), ``"l2"`` or ``"inner_product"``.
        ranking: Keyword ranking. ``"bm25"`` (default) weighs rare words
            higher using collection statistics kept by triggers;
            ``"ts_rank"`` uses PostgreSQL's built-in ranking and needs no
            helper tables. Tables created with kohybrid 0.1 need
            :meth:`enable_bm25` once before using ``"bm25"``.
        bm25_k1, bm25_b: BM25 term-frequency saturation and length
            normalization parameters.
    """

    def __init__(
        self,
        conn,
        table: str,
        *,
        dimensions: Optional[int] = None,
        embed: Optional[EmbedFn] = None,
        embed_query: Optional[Callable[[str], Embedding]] = None,
        tokenizer: Optional[KoreanTokenizer] = None,
        distance: str = "cosine",
        ranking: str = "bm25",
        bm25_k1: float = bm25.DEFAULT_K1,
        bm25_b: float = bm25.DEFAULT_B,
    ) -> None:
        if distance not in _DISTANCE_OPERATORS:
            raise ValueError(f"distance must be one of {sorted(_DISTANCE_OPERATORS)}")
        if ranking not in RANKINGS:
            raise ValueError(f"ranking must be one of {RANKINGS}")
        self.conn = conn
        self.table = table
        self._table = _table_identifier(table)
        self.dimensions = dimensions
        self.embed = embed
        self.embed_query = embed_query
        self.tokenizer = tokenizer or KoreanTokenizer()
        self.distance = distance
        self.ranking = ranking
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self._bm25 = bm25.Bm25Names(table)

    # ------------------------------------------------------------------ schema

    def create_table(self, *, if_not_exists: bool = True, hnsw: bool = True) -> None:
        """Create the table and its indexes.

        The vector column and HNSW index are created only when
        ``dimensions`` is set, so keyword-only stores need no pgvector.
        """
        exists = sql.SQL("IF NOT EXISTS ") if if_not_exists else sql.SQL("")
        name = self.table.split(".")[-1]
        columns = [
            sql.SQL("id text PRIMARY KEY"),
            sql.SQL("content text NOT NULL"),
            sql.SQL("metadata jsonb NOT NULL DEFAULT '{}'::jsonb"),
            sql.SQL("tsv tsvector NOT NULL"),
        ]
        if self.dimensions:
            columns.append(sql.SQL("embedding vector({})").format(sql.Literal(int(self.dimensions))))
        with self.conn.cursor() as cur:
            if self.dimensions:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                sql.SQL("CREATE TABLE {}{} ({})").format(exists, self._table, sql.SQL(", ").join(columns))
            )
            cur.execute(
                sql.SQL("CREATE INDEX {}{} ON {} USING gin (tsv)").format(
                    exists, sql.Identifier(f"{name}_tsv_idx"), self._table
                )
            )
            cur.execute(
                sql.SQL("CREATE INDEX {}{} ON {} USING gin (metadata jsonb_path_ops)").format(
                    exists, sql.Identifier(f"{name}_metadata_idx"), self._table
                )
            )
            if self.dimensions and hnsw:
                opclass = _DISTANCE_OPERATORS[self.distance][1]
                cur.execute(
                    sql.SQL("CREATE INDEX {}{} ON {} USING hnsw (embedding {})").format(
                        exists, sql.Identifier(f"{name}_embedding_idx"), self._table, sql.SQL(opclass)
                    )
                )
            if self.ranking == "bm25":
                self._setup_bm25(cur, rebuild=False)
        self.conn.commit()

    def _setup_bm25(self, cur, *, rebuild: bool) -> None:
        for statement in bm25.setup_statements(self._table, self._bm25):
            cur.execute(statement)
        if not rebuild:
            cur.execute(sql.SQL("SELECT count(*) FROM {}").format(self._bm25.stats))
            rebuild = cur.fetchone()[0] == 0
        if rebuild:
            for statement in bm25.rebuild_statements(self._table, self._bm25):
                cur.execute(statement)

    def enable_bm25(self) -> None:
        """Create BM25 statistics and triggers for an existing table.

        Safe to run more than once. Use it to upgrade a table created with
        kohybrid 0.1 or with ``ranking="ts_rank"``. It scans the whole table
        once and briefly blocks writes while it does.
        """
        with self.conn.cursor() as cur:
            self._setup_bm25(cur, rebuild=True)
        self.conn.commit()

    def rebuild_bm25_stats(self) -> None:
        """Recompute BM25 statistics from the table.

        Triggers keep the statistics current, so this is only needed after
        bulk operations that skip triggers (``TRUNCATE``,
        ``session_replication_role = replica``).
        """
        with self.conn.cursor() as cur:
            for statement in bm25.rebuild_statements(self._table, self._bm25):
                cur.execute(statement)
        self.conn.commit()

    def storage_usage(self) -> Dict[str, int]:
        """Return bytes allocated to each store relation, including indexes and TOAST.

        Works with keyword-only and vector stores, including older tables that
        have no BM25 helpers. Sizes are PostgreSQL's current physical allocation.
        """
        relations = {"documents": self._table, "terms": self._bm25.terms,
                     "postings": self._bm25.postings, "stats": self._bm25.stats}
        names = [identifier.as_string(self.conn) for identifier in relations.values()]
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT pg_total_relation_size(to_regclass(name)) "
                "FROM unnest(%s::text[]) WITH ORDINALITY AS r(name, ord) ORDER BY ord",
                (names,),
            )
            sizes = [row[0] for row in cur.fetchall()]
        if sizes[0] is None:
            raise ValueError(f"Documents table {self.table!r} does not exist")
        return {role: size for role, size in zip(relations, sizes) if size is not None}

    def drop_table(self) -> None:
        """Drop the table and kohybrid's BM25 helper objects."""
        with self.conn.cursor() as cur:
            cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._table))
            for statement in bm25.drop_statements(self._table, self._bm25, table_exists=False):
                cur.execute(statement)
        self.conn.commit()

    # ------------------------------------------------------------------ write

    def add(
        self,
        texts: Sequence[str],
        metadatas: Optional[Sequence[Mapping[str, Any]]] = None,
        ids: Optional[Sequence[str]] = None,
        embeddings: Optional[Sequence[Embedding]] = None,
        *,
        batch_size: int = 500,
    ) -> List[str]:
        """Insert or update documents and return their ids.

        Embeddings are computed with ``embed`` when not given. Every input
        sequence must have the same length as ``texts``; a mismatch raises
        ``ValueError`` before anything is written.
        """
        texts = list(texts)
        n = len(texts)
        metadatas = list(metadatas) if metadatas is not None else [{} for _ in texts]
        ids = [str(i) for i in ids] if ids is not None else [str(uuid.uuid4()) for _ in texts]
        if len(metadatas) != n or len(ids) != n:
            raise ValueError(
                f"got {n} texts, {len(metadatas)} metadatas and {len(ids)} ids; lengths must match"
            )
        if len(set(ids)) != n:
            raise ValueError("ids must be unique within one call")

        use_vectors = bool(self.dimensions)
        if use_vectors and embeddings is None:
            if self.embed is None:
                raise ValueError("pass embeddings or configure an embed function")
            embeddings = [list(e) for e in self.embed(texts)]
        if use_vectors:
            embeddings = list(embeddings)
            if len(embeddings) != n:
                raise ValueError(f"got {n} texts but {len(embeddings)} embeddings")
            for e in embeddings:
                if len(e) != self.dimensions:
                    raise ValueError(f"expected embeddings of size {self.dimensions}, got {len(e)}")

        lexemes = self.tokenizer.tokenize_batch(texts)
        tsvectors = [tsvector_literal(lx) for lx in lexemes]
        metadata_json = [json.dumps(m, ensure_ascii=False) for m in metadatas]
        if use_vectors:
            statement = sql.SQL(
                "INSERT INTO {} (id, content, metadata, tsv, embedding) "
                "SELECT i, c, m::jsonb, t::tsvector, e::vector "
                "FROM unnest(%s::text[], %s::text[], %s::text[], %s::text[], %s::text[]) AS r(i, c, m, t, e) "
                "ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content, "
                "metadata = EXCLUDED.metadata, tsv = EXCLUDED.tsv, embedding = EXCLUDED.embedding"
            ).format(self._table)
            columns = [ids, texts, metadata_json, tsvectors, [_vector_literal(e) for e in embeddings]]
        else:
            statement = sql.SQL(
                "INSERT INTO {} (id, content, metadata, tsv) "
                "SELECT i, c, m::jsonb, t::tsvector "
                "FROM unnest(%s::text[], %s::text[], %s::text[], %s::text[]) AS r(i, c, m, t) "
                "ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content, "
                "metadata = EXCLUDED.metadata, tsv = EXCLUDED.tsv"
            ).format(self._table)
            columns = [ids, texts, metadata_json, tsvectors]
        with self.conn.cursor() as cur:
            for start in range(0, n, batch_size):
                cur.execute(statement, [column[start : start + batch_size] for column in columns])
        self.conn.commit()
        return ids

    def delete(self, ids: Sequence[str]) -> int:
        """Delete documents by id and return how many were removed."""
        with self.conn.cursor() as cur:
            cur.execute(
                sql.SQL("DELETE FROM {} WHERE id = ANY(%s)").format(self._table),
                ([str(i) for i in ids],),
            )
            count = cur.rowcount
        self.conn.commit()
        return count

    # ------------------------------------------------------------------ search

    def _query_embedding(self, query: str) -> Embedding:
        if self.embed_query is not None:
            return self.embed_query(query)
        if self.embed is not None:
            return list(self.embed([query]))[0]
        raise ValueError("pass query_embedding or configure an embed function")

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        mode: str = "hybrid",
        query_embedding: Optional[Embedding] = None,
        filter: Optional[Mapping[str, Any]] = None,
        candidates: Optional[int] = None,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        keyword_weight: float = 1.0,
        match: str = "any",
    ) -> List[SearchResult]:
        """Search the table.

        Args:
            query: Natural-language query.
            k: Number of results.
            mode: ``"hybrid"``, ``"keyword"`` or ``"vector"``.
            query_embedding: Precomputed query embedding.
            filter: Metadata that results must contain (JSON containment,
                ``metadata @> filter``).
            candidates: How many results each retriever contributes before
                fusion. Defaults to ``max(4 * k, 20)``.
            rrf_k: RRF smoothing constant (60 is the value from the
                original RRF paper).
            vector_weight, keyword_weight: Multipliers for each retriever's
                RRF contribution.
            match: ``"any"`` matches documents containing any query word,
                ``"all"`` requires every word.
        """
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}")
        if match not in ("any", "all"):
            raise ValueError("match must be 'any' or 'all'")
        if k <= 0:
            return []
        n = candidates or max(4 * k, 20)

        use_keyword = mode in ("hybrid", "keyword")
        use_vector = mode in ("hybrid", "vector")
        if use_vector and not self.dimensions:
            raise ValueError(f"mode {mode!r} needs a store created with dimensions")

        query_lexemes = list(dict.fromkeys(self.tokenizer.tokenize(query)))
        tsquery = tsquery_literal(query_lexemes, "|" if match == "any" else "&")
        if use_keyword and not tsquery:
            if mode == "keyword":
                return []
            use_keyword = False  # query has no searchable words; fall back to vectors

        params: Dict[str, Any] = {
            "n": n,
            "k": k,
            "rrf_k": rrf_k,
            "vw": vector_weight if use_vector else 0.0,
            "kw": keyword_weight if use_keyword else 0.0,
            "filter": json.dumps(dict(filter), ensure_ascii=False) if filter else None,
        }
        where_filter = sql.SQL("(%(filter)s::jsonb IS NULL OR metadata @> %(filter)s::jsonb)")

        ctes = []
        if use_vector:
            embedding = query_embedding if query_embedding is not None else self._query_embedding(query)
            if len(embedding) != self.dimensions:
                raise ValueError(f"expected a query embedding of size {self.dimensions}")
            params["embedding"] = _vector_literal(embedding)
            op = sql.SQL(_DISTANCE_OPERATORS[self.distance][0])
            ctes.append(
                sql.SQL(
                    "vec AS (SELECT id, row_number() OVER (ORDER BY embedding {op} %(embedding)s::vector) AS rank "
                    "FROM {table} WHERE embedding IS NOT NULL AND {where} "
                    "ORDER BY embedding {op} %(embedding)s::vector LIMIT %(n)s)"
                ).format(op=op, table=self._table, where=where_filter)
            )
        else:
            ctes.append(sql.SQL("vec AS (SELECT NULL::text AS id, NULL::bigint AS rank WHERE false)"))
        if use_keyword:
            params["tsquery"] = tsquery
            if self.ranking == "bm25":
                params.update(lexemes=query_lexemes, k1=self.bm25_k1, b=self.bm25_b)
                ctes.append(bm25.keyword_cte(self._table, self._bm25, where_filter))
            else:
                ctes.append(
                    sql.SQL(
                        "kw AS (SELECT id, row_number() OVER (ORDER BY ts_rank(tsv, qq.q, 1) DESC, id) AS rank "
                        "FROM {table}, (SELECT CAST(%(tsquery)s AS tsquery) AS q) AS qq "
                        "WHERE tsv @@ qq.q AND {where} "
                        "ORDER BY ts_rank(tsv, qq.q, 1) DESC, id LIMIT %(n)s)"
                    ).format(table=self._table, where=where_filter)
                )
        else:
            ctes.append(sql.SQL("kw AS (SELECT NULL::text AS id, NULL::bigint AS rank WHERE false)"))

        query_sql = sql.SQL(
            "WITH {ctes}, fused AS ("
            " SELECT COALESCE(vec.id, kw.id) AS id, vec.rank AS vector_rank, kw.rank AS keyword_rank,"
            " COALESCE(%(vw)s / (%(rrf_k)s + vec.rank), 0) + COALESCE(%(kw)s / (%(rrf_k)s + kw.rank), 0) AS score"
            " FROM vec FULL OUTER JOIN kw ON vec.id = kw.id)"
            " SELECT t.id, t.content, t.metadata, f.score, f.vector_rank, f.keyword_rank"
            " FROM fused f JOIN {table} t ON t.id = f.id"
            " ORDER BY f.score DESC, t.id LIMIT %(k)s"
        ).format(ctes=sql.SQL(", ").join(ctes), table=self._table)

        with self.conn.cursor() as cur:
            cur.execute(query_sql, params)
            rows = cur.fetchall()
        return [
            SearchResult(
                id=row[0],
                content=row[1],
                metadata=row[2] or {},
                score=float(row[3]),
                vector_rank=row[4],
                keyword_rank=row[5],
            )
            for row in rows
        ]
