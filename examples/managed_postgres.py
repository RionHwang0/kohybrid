"""Search a temporary sample corpus on the PostgreSQL server in DATABASE_URL."""
import os
import uuid

import psycopg
from kohybrid import HybridStore


def main():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        store = HybridStore(conn, "kh_demo_" + uuid.uuid4().hex[:12])
        store.create_table(if_not_exists=False)
        try:
            store.add(["서울시의 주거 지원 예산", "제주의 감귤 생산량"], ids=["budget", "fruit"])
            print([r.id for r in store.search("주거 예산", mode="keyword")])
            print("Allocated bytes, including indexes:", store.storage_usage())
        finally:
            store.drop_table()


if __name__ == "__main__":
    main()
