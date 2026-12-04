import os
import uuid

import pytest

pytest.importorskip("langchain_core")
psycopg = pytest.importorskip("psycopg")

from langchain_core.documents import Document  # noqa: E402

from kohybrid import HybridStore  # noqa: E402
from kohybrid.langchain import KohybridRetriever, result_to_document  # noqa: E402
from kohybrid.store import SearchResult  # noqa: E402

from .test_store import DOCS, VOCAB, fake_embed  # noqa: E402

DSN = os.environ.get("KOHYBRID_TEST_DSN")


def test_result_to_document():
    doc = result_to_document(
        SearchResult(id="a", content="본문", metadata={"source": "wiki"}, score=0.5, vector_rank=1, keyword_rank=None)
    )
    assert doc.id == "a"
    assert doc.page_content == "본문"
    assert doc.metadata == {
        "source": "wiki",
        "kohybrid_score": 0.5,
        "kohybrid_vector_rank": 1,
        "kohybrid_keyword_rank": None,
    }


@pytest.fixture
def retriever():
    if not DSN:
        pytest.skip("KOHYBRID_TEST_DSN is not set")
    with psycopg.connect(DSN) as conn:
        store = HybridStore(conn, f"kohybrid_test_{uuid.uuid4().hex[:8]}", dimensions=len(VOCAB) + 1, embed=fake_embed)
        store.create_table()
        try:
            yield KohybridRetriever(store=store, k=2)
        finally:
            store.drop_table()


def test_add_documents_and_invoke(retriever):
    docs = [Document(id=i, page_content=text, metadata=meta) for i, text, meta in DOCS]
    assert retriever.add_documents(docs) == [d[0] for d in DOCS]

    results = retriever.invoke("대한민국에서 제일 높은 산")
    assert len(results) == 2
    assert results[0].id == "halla"
    assert results[0].metadata["topic"] == "geo"
    assert results[0].metadata["kohybrid_keyword_rank"] == 1


def test_invoke_overrides(retriever):
    retriever.add_documents([Document(id=i, page_content=t, metadata=m) for i, t, m in DOCS])
    results = retriever.invoke("대한민국", k=5, mode="keyword", filter={"topic": "geo"})
    assert {d.id for d in results} == {"seoul", "halla"}
    assert all(d.metadata["kohybrid_vector_rank"] is None for d in results)


def test_documents_without_ids_get_generated_ids(retriever):
    ids = retriever.add_documents([Document(page_content="김치는 한국 음식이다.")])
    assert len(ids) == 1 and len(ids[0]) == 36
    assert retriever.invoke("김치", mode="keyword")[0].id == ids[0]


def test_ainvoke(retriever):
    import asyncio

    retriever.add_documents([Document(id=i, page_content=t, metadata=m) for i, t, m in DOCS])
    results = asyncio.run(retriever.ainvoke("김치 음식"))
    assert results[0].id == "kimchi"
