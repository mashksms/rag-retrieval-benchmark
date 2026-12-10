"""Evaluate page-level retrieval on one fixed split."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

from build_corpus import OUTPUT
from run_pilot import build_lexical_scorer, metrics, rank


ROOT = Path(__file__).resolve().parent
REPEATS = 5
MEASURES = ("recall_at_1", "recall_at_3", "recall_at_5", "mrr", "ndcg_at_3")


def load_questions(path: Path, documents: list[dict]) -> list[dict]:
    pages = {
        doc["id"]: " ".join(doc["text"].casefold().split())
        for doc in documents
    }
    questions = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    for item in questions:
        question_id = item["id"]
        if question_id in seen or not item["question"].strip():
            raise ValueError(f"{question_id}: duplicate ID or blank question")
        seen.add(question_id)
        evidence = item["evidence"]
        if not evidence:
            raise ValueError(f"{question_id}: missing relevance labels")
        for page, marker in evidence.items():
            normalized = " ".join(marker.casefold().split())
            if not normalized or normalized not in pages.get(page, ""):
                message = f"{question_id}: evidence missing from {page}"
                raise ValueError(message)
    if not questions:
        raise ValueError(f"No questions in {path}")
    return questions


def rank_query(question, method, doc_ids, lexical, dense) -> list[str]:
    if not question.strip():
        return []
    if method == "MiniLM":
        return rank(doc_ids, dense(question))

    scores = lexical(question, method)
    candidates = [
        (doc_id, score)
        for doc_id, score in zip(doc_ids, scores, strict=True)
        if score > 0
    ]
    if not candidates:
        return []
    ids, values = zip(*candidates)
    return rank(ids, values)


def evaluate(ranking: list[str], relevant: set[str]) -> dict[str, float]:
    recall_3, mrr, ndcg = metrics(ranking, relevant, 3)
    values = (
        metrics(ranking, relevant, 1)[0],
        recall_3,
        metrics(ranking, relevant, 5)[0],
        mrr,
        ndcg,
    )
    return dict(zip(MEASURES, values, strict=True))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def run(split: str) -> None:
    from dense import build_dense_scorer

    corpus = OUTPUT / "documents.jsonl"
    lines = corpus.read_text(encoding="utf-8").splitlines()
    documents = [json.loads(line) for line in lines]
    doc_ids = [doc["id"] for doc in documents]
    questions_path = ROOT / "data" / f"questions_{split}.json"
    questions = load_questions(questions_path, documents)
    lexical = build_lexical_scorer(documents)
    dense = build_dense_scorer(documents)
    methods = ("TF-IDF", "BM25", "MiniLM")
    warmup = "documentation lookup"
    for method in methods:
        for _ in range(3):
            rank_query(warmup, method, doc_ids, lexical, dense)

    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    details = []
    summaries = []
    for method in methods:
        rows = []
        all_times = []
        for item in questions:
            durations = []
            for _ in range(REPEATS):
                start = perf_counter_ns()
                ranking = rank_query(
                    item["question"], method, doc_ids, lexical, dense
                )
                durations.append((perf_counter_ns() - start) / 1e6)
            relevant = set(item["evidence"])
            rows.append({
                "split": split,
                "method": method,
                "query_id": item["id"],
                **evaluate(ranking, relevant),
                "latency_median_ms": round(median(durations), 6),
                "top_5": " ".join(ranking[:5]),
                "relevant": " ".join(sorted(relevant)),
            })
            all_times.extend(durations)
        details.extend(rows)
        averages = {
            key: round(sum(row[key] for row in rows) / len(rows), 6)
            for key in MEASURES
        }
        summaries.append({
            "split": split,
            "method": method,
            "queries": len(rows),
            **averages,
            "latency_p50_ms": round(median(all_times), 6),
            "latency_p95_ms": round(
                quantiles(all_times, n=100, method="inclusive")[94], 6
            ),
        })
    write_csv(output / f"{split}_queries.csv", details)
    write_csv(output / f"{split}_summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    run(parser.parse_args().split)
