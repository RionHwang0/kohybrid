"""Keyword retrieval benchmark on KorQuAD 1.0 (dev).

Task: for each question, find the paragraph it was written from among all
964 dev paragraphs. All methods run inside the same PostgreSQL instance,
use OR-matching of query terms and rank with ts_rank (normalization 1).

Methods
  simple   PostgreSQL's built-in 'simple' configuration on raw text
  bigram   character bigrams per word (the idea behind pg_bigm-style search)
  kohybrid morpheme lexemes from kohybrid.KoreanTokenizer (ts_rank)
  kohybrid BM25  HybridStore keyword search with BM25 ranking (end to end)

Usage
  git clone --depth 1 https://github.com/korquad/korquad.github.io
  python benchmarks/korquad_keyword.py \
      --data korquad.github.io/dataset/KorQuAD_v1.0_dev.json \
      --dsn postgresql://user:pass@localhost/db

KorQuAD 1.0 is licensed CC BY-ND 2.0 KR; it is downloaded, not redistributed.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid

import psycopg

from kohybrid import HybridStore, KoreanTokenizer, tsquery_literal, tsvector_literal


def bigrams(text: str):
    grams = []
    for word in text.lower().split():
        if len(word) == 1:
            grams.append(word)
        grams.extend(word[i : i + 2] for i in range(len(word) - 1))
    return grams


def load(path):
    data = json.load(open(path, encoding="utf-8"))["data"]
    paragraphs, questions = [], []
    for article in data:
        for paragraph in article["paragraphs"]:
            pid = len(paragraphs)
            paragraphs.append(paragraph["context"])
            questions.extend((qa["question"], pid) for qa in paragraph["qas"])
    return paragraphs, questions


def evaluate(cur, table, query_sql, query_params, gold, k=10):
    hits = {1: 0, 5: 0, 10: 0}
    mrr = 0.0
    started = time.perf_counter()
    for params, pid in zip(query_params, gold):
        cur.execute(query_sql.format(table=table), (*params, k))
        ranked = [row[0] for row in cur.fetchall()]
        if pid in ranked:
            rank = ranked.index(pid) + 1
            mrr += 1.0 / rank
            for cutoff in hits:
                if rank <= cutoff:
                    hits[cutoff] += 1
    elapsed = time.perf_counter() - started
    n = len(gold)
    return {
        "R@1": hits[1] / n,
        "R@5": hits[5] / n,
        "R@10": hits[10] / n,
        "MRR@10": mrr / n,
        "ms/query": 1000 * elapsed / n,
    }


def evaluate_store(store, texts, gold, k=10):
    hits = {1: 0, 5: 0, 10: 0}
    mrr = 0.0
    started = time.perf_counter()
    for text, pid in zip(texts, gold):
        ranked = [int(r.id) for r in store.search(text, k=k, mode="keyword")]
        if pid in ranked:
            rank = ranked.index(pid) + 1
            mrr += 1.0 / rank
            for cutoff in hits:
                if rank <= cutoff:
                    hits[cutoff] += 1
    elapsed = time.perf_counter() - started
    n = len(gold)
    return {
        "R@1": hits[1] / n,
        "R@5": hits[5] / n,
        "R@10": hits[10] / n,
        "MRR@10": mrr / n,
        "ms/query": 1000 * elapsed / n,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--dsn", required=True)
    args = parser.parse_args()

    paragraphs, questions = load(args.data)
    gold = [pid for _, pid in questions]
    texts = [q for q, _ in questions]
    print(f"{len(paragraphs)} paragraphs, {len(questions)} questions")

    tokenizer = KoreanTokenizer()
    started = time.perf_counter()
    doc_lexemes = tokenizer.tokenize_batch(paragraphs)
    query_lexemes = tokenizer.tokenize_batch(texts)
    print(f"kiwi tokenization: {time.perf_counter() - started:.1f}s")

    with psycopg.connect(args.dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "CREATE TEMP TABLE bench (pid int PRIMARY KEY, content text, "
            "simple tsvector, bigram tsvector, kohybrid tsvector)"
        )
        cur.executemany(
            "INSERT INTO bench VALUES (%s, %s, to_tsvector('simple', %s), %s::tsvector, %s::tsvector)",
            [
                (pid, text, text, tsvector_literal(bigrams(text)), tsvector_literal(lex))
                for pid, (text, lex) in enumerate(zip(paragraphs, doc_lexemes))
            ],
        )
        for column in ("simple", "bigram", "kohybrid"):
            cur.execute(f"CREATE INDEX ON bench USING gin ({column})")
        cur.execute("ANALYZE bench")

        ranked_sql = (
            "SELECT pid FROM {table}, (SELECT %s::tsquery AS q) qq WHERE {col} @@ qq.q "
            "ORDER BY ts_rank({col}, qq.q, 1) DESC, pid LIMIT %s"
        )
        # 'simple' query: OR of the lexemes PostgreSQL itself extracts from the question.
        simple_sql = (
            "SELECT pid FROM {table}, (SELECT COALESCE(string_agg(quote_literal(lexeme), ' | '), '')::tsquery AS q "
            "FROM unnest(to_tsvector('simple', %s))) qq WHERE simple @@ qq.q "
            "ORDER BY ts_rank(simple, qq.q, 1) DESC, pid LIMIT %s"
        )
        results = {
            "simple (PostgreSQL built-in)": evaluate(cur, "bench", simple_sql, [(t,) for t in texts], gold),
            "character bigram": evaluate(
                cur,
                "bench",
                ranked_sql.replace("{col}", "bigram"),
                [(tsquery_literal(bigrams(t)),) for t in texts],
                gold,
            ),
            "kohybrid (morphemes)": evaluate(
                cur,
                "bench",
                ranked_sql.replace("{col}", "kohybrid"),
                [(tsquery_literal(lex),) for lex in query_lexemes],
                gold,
            ),
        }

        store = HybridStore(conn, f"kohybrid_bench_{uuid.uuid4().hex[:12]}", tokenizer=tokenizer)
        store.create_table()
        try:
            store.add(paragraphs, ids=[str(pid) for pid in range(len(paragraphs))])
            print("Allocated bytes including indexes:", store.storage_usage())
            results["kohybrid BM25 (HybridStore)"] = evaluate_store(store, texts, gold)
        finally:
            store.drop_table()

    print()
    print("| Method | R@1 | R@5 | R@10 | MRR@10 | ms/query |")
    print("|---|---|---|---|---|---|")
    for name, m in results.items():
        print(
            f"| {name} | {m['R@1']:.3f} | {m['R@5']:.3f} | {m['R@10']:.3f} | "
            f"{m['MRR@10']:.3f} | {m['ms/query']:.1f} |"
        )


if __name__ == "__main__":
    main()
