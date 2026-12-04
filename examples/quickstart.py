"""Minimal end-to-end example.

    pip install "kohybrid[binary]" openai
    export DATABASE_URL=postgresql://user:pass@localhost/db
    export OPENAI_API_KEY=...
    python examples/quickstart.py

Any embedding model works; replace ``embed`` with your own function.
"""

import os

import psycopg
from openai import OpenAI

from kohybrid import HybridStore

client = OpenAI()


def embed(texts):
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [item.embedding for item in response.data]


DOCS = [
    "대한민국의 수도는 서울이다.",
    "한라산은 대한민국에서 가장 높은 산이다.",
    "김치는 배추를 소금에 절여 만든 한국의 전통 음식이다.",
    "pgvector를 쓰면 PostgreSQL에서 벡터 검색을 할 수 있다.",
]

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    store = HybridStore(conn, "kohybrid_quickstart", dimensions=1536, embed=embed)
    store.create_table()
    store.add(DOCS, ids=[str(i) for i in range(len(DOCS))])

    for query in ["제일 높은 산이 어디야?", "포스트그레스 벡터 검색"]:
        print(f"\n{query}")
        for hit in store.search(query, k=2):
            print(f"  {hit.score:.4f} vec={hit.vector_rank} kw={hit.keyword_rank} {hit.content}")

    store.drop_table()
