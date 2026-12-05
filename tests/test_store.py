"""Integration tests. Set KOHYBRID_TEST_DSN to a PostgreSQL database with pgvector.

Example:
    KOHYBRID_TEST_DSN=postgresql://user:pass@localhost/kohybrid pytest
"""

import math
import os
import uuid

import pytest

from kohybrid import HybridStore, KoreanTokenizer

psycopg = pytest.importorskip("psycopg")

DSN = os.environ.get("KOHYBRID_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="KOHYBRID_TEST_DSN is not set")

DOCS = [
    ("seoul", "대한민국의 수도는 서울이다.", {"topic": "geo"}),
    ("halla", "한라산은 대한민국에서 가장 높은 산이다.", {"topic": "geo"}),
    ("kimchi", "김치는 배추를 소금에 절여 만든 한국의 전통 음식이다.", {"topic": "food"}),
    ("pg", "PostgreSQL은 오픈소스 관계형 데이터베이스이다.", {"topic": "tech"}),
    ("vector", "pgvector를 쓰면 PostgreSQL에서 벡터 검색을 할 수 있다.", {"topic": "tech"}),
]

VOCAB = ["수도", "서울", "산", "높다", "김치", "음식", "postgresql", "데이터베이스", "벡터", "검색"]


_TOKENIZER = KoreanTokenizer()


def fake_embed(texts):
    """Deterministic bag-of-lexemes embedding, good enough to rank by topic."""
    vectors = []
    for lexemes in _TOKENIZER.tokenize_batch(list(texts)):
        v = [float(lexemes.count(w)) for w in VOCAB]
        v.append(0.01)  # avoid zero vectors for cosine distance
        norm = math.sqrt(sum(x * x for x in v))
        vectors.append([x / norm for x in v])
    return vectors


@pytest.fixture(scope="module")
def conn():
    with psycopg.connect(DSN) as connection:
        yield connection


@pytest.fixture
def store(conn):
    table = f"kohybrid_test_{uuid.uuid4().hex[:8]}"
    s = HybridStore(conn, table, dimensions=len(VOCAB) + 1, embed=fake_embed)
    s.create_table()
    s.add([d[1] for d in DOCS], metadatas=[d[2] for d in DOCS], ids=[d[0] for d in DOCS])
    yield s
    s.drop_table()


def ids(results):
    return [r.id for r in results]


def test_keyword_search_matches_inflected_forms(store):
    # "대한민국에서" in the document and "대한민국의" in the query share no
    # whitespace token; the morpheme lexeme 대한민국 matches both.
    results = store.search("대한민국의 가장 높은 산은?", k=3, mode="keyword")
    assert ids(results)[0] == "halla"


def test_default_simple_config_misses_the_same_query(store, conn):
    # Baseline: PostgreSQL's 'simple' configuration on raw text finds nothing.
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT count(*) FROM {store.table} "
            "WHERE to_tsvector('simple', content) @@ plainto_tsquery('simple', '높은 산은')"
        )
        assert cur.fetchone()[0] == 0
    assert "halla" in ids(store.search("높은 산은", mode="keyword"))


def test_vector_search(store):
    assert ids(store.search("김치 음식", k=1, mode="vector")) == ["kimchi"]


def test_hybrid_fuses_both_lists(store):
    results = store.search("PostgreSQL 벡터 검색", k=3)
    assert results[0].id == "vector"
    assert results[0].vector_rank is not None and results[0].keyword_rank is not None
    assert results[0].score > results[-1].score


def test_hybrid_falls_back_to_vectors_without_keywords(store):
    # Punctuation only: no lexemes, but vector search still answers.
    results = store.search("?!", k=2)
    assert len(results) == 2
    assert all(r.keyword_rank is None for r in results)


def test_keyword_mode_without_lexemes_returns_empty(store):
    assert store.search("?!", mode="keyword") == []


def test_metadata_filter(store):
    results = store.search("대한민국", k=5, mode="keyword", filter={"topic": "geo"})
    assert set(ids(results)) == {"seoul", "halla"}
    assert store.search("김치", mode="keyword", filter={"topic": "tech"}) == []


def test_match_all(store):
    assert ids(store.search("서울 김치", mode="keyword", match="all")) == []
    assert set(ids(store.search("서울 김치", mode="keyword"))) == {"seoul", "kimchi"}


def test_upsert_replaces_document(store):
    store.add(["부산은 대한민국 제2의 도시이다."], ids=["seoul"], metadatas=[{"topic": "geo"}])
    assert ids(store.search("부산", mode="keyword")) == ["seoul"]
    assert store.search("수도 서울", mode="keyword", match="all") == []


def test_delete(store):
    assert store.delete(["kimchi", "missing"]) == 1
    assert store.search("김치", mode="keyword") == []


def test_length_mismatch_writes_nothing(store, conn):
    with pytest.raises(ValueError):
        store.add(["a", "b"], embeddings=fake_embed(["a"]))
    with pytest.raises(ValueError):
        store.add(["a", "b"], ids=["x"])
    with pytest.raises(ValueError):
        store.add(["a", "b"], ids=["x", "x"])
    with conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM {store.table}")
        assert cur.fetchone()[0] == len(DOCS)


def test_wrong_embedding_size(store):
    with pytest.raises(ValueError):
        store.add(["a"], embeddings=[[1.0, 2.0]])
    with pytest.raises(ValueError):
        store.search("서울", query_embedding=[1.0])


def test_keyword_only_store_needs_no_vectors(conn):
    table = f"kohybrid_test_{uuid.uuid4().hex[:8]}"
    s = HybridStore(conn, table)
    s.create_table()
    try:
        s.add(["한라산은 대한민국에서 가장 높은 산이다."], ids=["halla"])
        assert ids(s.search("높은 산", mode="keyword")) == ["halla"]
        with pytest.raises(ValueError):
            s.search("높은 산")  # hybrid needs vectors
    finally:
        s.drop_table()


def test_schema_qualified_table_and_quotes(conn):
    with conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS kohybrid_rag")
    conn.commit()
    s = HybridStore(conn, f"kohybrid_rag.t_{uuid.uuid4().hex[:8]}")
    s.create_table()
    try:
        s.add(["it's O'Reilly의 C++ 책"], ids=["q"])
        assert ids(s.search("o'reilly", mode="keyword")) == ["q"]
    finally:
        s.drop_table()


def test_invalid_arguments(conn):
    with pytest.raises(ValueError):
        HybridStore(conn, "a.b.c")
    with pytest.raises(ValueError):
        HybridStore(conn, "t", distance="dot")


# ---------------------------------------------------------------- BM25


def bm25_state(conn, store):
    with conn.cursor() as cur:
        cur.execute(f"SELECT lexeme, df FROM {store.table}_bm25_terms WHERE df > 0 ORDER BY lexeme")
        terms = dict(cur.fetchall())
        cur.execute(f"SELECT n_docs, total_len FROM {store.table}_bm25_stats")
        stats = cur.fetchone()
        cur.execute(f"SELECT doc_id, lexeme, tf, dl FROM {store.table}_bm25_postings ORDER BY 1, 2")
        postings = cur.fetchall()
        cur.execute(
            f"SELECT d.id, x.lexeme, GREATEST(cardinality(x.positions), 1), "
            f"(SELECT sum(GREATEST(cardinality(u.positions), 1)) FROM unnest(d.tsv) u) "
            f"FROM {store.table} d, unnest(d.tsv) x ORDER BY 1, 2"
        )
        assert postings == cur.fetchall()
    return terms, stats


def expected_state(store, texts):
    lexemes = store.tokenizer.tokenize_batch(texts)
    terms = {}
    for doc in lexemes:
        for lexeme in set(doc):
            terms[lexeme] = terms.get(lexeme, 0) + 1
    return terms, (len(texts), sum(len(doc) for doc in lexemes))


def test_bm25_stats_follow_writes(store, conn):
    texts = {d[0]: d[1] for d in DOCS}
    assert bm25_state(conn, store) == expected_state(store, list(texts.values()))

    store.add(["부산은 대한민국 제2의 도시이다."], ids=["seoul"])  # upsert
    texts["seoul"] = "부산은 대한민국 제2의 도시이다."
    store.add(["서울 서울 서울"], ids=["new"])  # insert
    texts["new"] = "서울 서울 서울"
    store.delete(["kimchi"])
    del texts["kimchi"]
    assert bm25_state(conn, store) == expected_state(store, list(texts.values()))

    # Writes that bypass kohybrid are tracked too.
    with conn.cursor() as cur:
        cur.execute(f"DELETE FROM {store.table} WHERE id = 'pg'")
    conn.commit()
    del texts["pg"]
    assert bm25_state(conn, store) == expected_state(store, list(texts.values()))

    store.rebuild_bm25_stats()
    assert bm25_state(conn, store) == expected_state(store, list(texts.values()))


def test_bm25_prefers_rare_terms(conn):
    table = f"kohybrid_test_{uuid.uuid4().hex[:8]}"
    docs = [
        ("common", "검색 검색 검색 데이터베이스"),
        ("rare", "검색 형태소분석기"),
    ] + [(f"filler{i}", f"검색 문서 {i}") for i in range(8)]
    results = {}
    for ranking in ("bm25", "ts_rank"):
        s = HybridStore(conn, f"{table}_{ranking}", ranking=ranking)
        s.create_table()
        try:
            s.add([d[1] for d in docs], ids=[d[0] for d in docs])
            results[ranking] = ids(s.search("검색 형태소분석기", k=2, mode="keyword"))
        finally:
            s.drop_table()
    # "검색" appears everywhere; the rare word decides under BM25.
    assert results["bm25"][0] == "rare"


def test_enable_bm25_on_existing_table(conn):
    table = f"kohybrid_test_{uuid.uuid4().hex[:8]}"
    legacy = HybridStore(conn, table, ranking="ts_rank")
    legacy.create_table()
    try:
        legacy.add(["한라산은 대한민국에서 가장 높은 산이다.", "서울은 수도이다."], ids=["halla", "seoul"])
        upgraded = HybridStore(conn, table)
        upgraded.enable_bm25()
        upgraded.enable_bm25()  # idempotent
        assert bm25_state(conn, upgraded) == expected_state(
            upgraded, ["한라산은 대한민국에서 가장 높은 산이다.", "서울은 수도이다."]
        )
        assert ids(upgraded.search("높은 산", mode="keyword")) == ["halla"]
    finally:
        legacy.drop_table()
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (f"{table}_bm25_terms",))
        assert cur.fetchone()[0] is None


def test_bm25_on_empty_table(conn):
    s = HybridStore(conn, f"kohybrid_test_{uuid.uuid4().hex[:8]}")
    s.create_table()
    try:
        assert s.search("서울", mode="keyword") == []
    finally:
        s.drop_table()


def test_invalid_ranking(conn):
    with pytest.raises(ValueError):
        HybridStore(conn, "t", ranking="tfidf")


@pytest.mark.parametrize("ranking", ["ts_rank", "bm25"])
def test_storage_measures_physical_relations(conn, ranking):
    table = "kh_storage_" + uuid.uuid4().hex[:10]
    store = HybridStore(conn, table, ranking=ranking)
    with pytest.raises(ValueError, match="does not exist"):
        store.storage_usage()
    store.create_table()
    try:
        store.add(["한국어 검색"], ids=["doc"])
        sizes = store.storage_usage()
        expected = {"documents"} if ranking == "ts_rank" else {"documents", "terms", "postings", "stats"}
        assert set(sizes) == expected
        assert all(size > 0 for size in sizes.values())
        with conn.cursor() as cur:
            cur.execute("SELECT pg_total_relation_size(%s::regclass)", (table,))
            assert sizes["documents"] == cur.fetchone()[0]
    finally:
        store.drop_table()
