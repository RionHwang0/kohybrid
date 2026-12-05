"""Compare three HybridStore retrieval modes on Korean policy titles and paraphrased queries."""
import argparse
import html
import json
import math
import os
import statistics
import time
import uuid
from pathlib import Path

import psycopg
from fastembed import TextEmbedding
from psycopg import sql

from kohybrid import HybridStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="hwp-parser-bench/corpus/public/manifest.json")
    parser.add_argument("--dsn", default=os.environ.get("DATABASE_URL"))
    parser.add_argument("--cache", help="Optional fastembed model cache directory")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if not args.dsn or args.rounds < 1:
        parser.error("Set a DSN and a positive number of rounds")

    questions = json.loads(Path(__file__).with_name("paraphrase_queries.json").read_text(encoding="utf8"))
    records = json.loads(args.manifest.read_text(encoding="utf8"))["documents"]
    titles = {r["news_id"]: html.unescape(r["title"].split(" - 보도자료")[0]) for r in records}
    assert all(gold in titles for _, gold in questions)
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    model = TextEmbedding(model_name, cache_dir=args.cache, threads=2)
    def embed(texts):
        return list(model.embed(texts))

    table = "kh_eval_" + uuid.uuid4().hex[:12]
    with psycopg.connect(args.dsn) as conn:
        store = HybridStore(conn, table, dimensions=384, embed=embed)
        store.create_table(if_not_exists=False)
        try:
            store.add(list(titles.values()), ids=list(titles))
            with conn.cursor() as cur:
                cur.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(table)))
                cur.execute("SELECT pg_indexes_size(to_regclass(%s))", (table,))
                index_bytes = cur.fetchone()[0]
                cur.execute(
                    "SELECT c.relname, pg_relation_size(c.oid) FROM pg_index i "
                    "JOIN pg_class c ON c.oid=i.indexrelid WHERE i.indrelid=to_regclass(%s)", (table,))
                by_index = {name.removeprefix(table + "_"): size for name, size in cur.fetchall()}
            # Rotate modes between rounds. First round warms model and database caches.
            modes = ["keyword", "vector", "hybrid"]
            timings = {m: [] for m in modes}
            ranks = {m: {} for m in modes}
            for turn in range(args.rounds + 1):
                for query, gold in questions:
                    for mode in modes[turn % 3:] + modes[:turn % 3]:
                        start = time.perf_counter()
                        hits = [r.id for r in store.search(query, mode=mode, k=5)]
                        elapsed = 1000 * (time.perf_counter() - start)
                        if turn:
                            timings[mode].append(elapsed)
                            ranks[mode][gold] = hits.index(gold) + 1 if gold in hits else None
            metrics = {}
            for mode in modes:
                samples = sorted(timings[mode])
                metrics[mode] = {"recall_at_5": statistics.mean(v is not None for v in ranks[mode].values()),
                                 "p95_ms": round(samples[math.ceil(.95 * len(samples)) - 1], 2),
                                 "samples": len(samples)}
            print(json.dumps({"titles":len(titles), "questions":len(questions), "model":model_name,
                              "postgres_version":conn.info.server_version, "main_index_bytes":index_bytes,
                              "main_indexes":by_index, "relation_bytes":store.storage_usage(),
                              "modes":metrics, "ranks_at_5":ranks},
                             ensure_ascii=False, indent=2))
        finally:
            conn.rollback()
            store.drop_table()


if __name__ == "__main__":
    main()
