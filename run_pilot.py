"""Compare lexical retrieval methods on a small development set."""

import json
import re
from collections import Counter
from math import log, log2, sqrt

from build_corpus import OUTPUT


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def tfidf(counts, idf):
    weights = {term: count * idf[term] for term, count in counts.items()}
    norm = sqrt(sum(weight**2 for weight in weights.values()))
    return {term: weight / norm for term, weight in weights.items()}


def bm25(query, counts, idf, length_ratio):
    k1, b = 1.2, 0.75
    length_penalty = k1 * (1 - b + b * length_ratio)
    return sum(
        idf[term] * counts[term] * (k1 + 1) / (counts[term] + length_penalty)
        for term in query
    )


def rank(doc_ids: list[str], scores: list[float]) -> list[str]:
    scored = zip(doc_ids, scores, strict=True)
    ordered = sorted(scored, key=lambda item: (-item[1], item[0]))
    return [doc_id for doc_id, _ in ordered]


def metrics(
    ranking: list[str], relevant: set[str], k: int
) -> tuple[float, float, float]:
    if k < 1:
        raise ValueError("k must be positive")
    if not relevant:
        return 0.0, 0.0, 0.0
    unique_ranking = dict.fromkeys(ranking)
    hits = [
        i for i, doc_id in enumerate(unique_ranking, 1) if doc_id in relevant
    ]
    top_hits = [i for i in hits if i <= k]
    dcg = sum(1 / log2(i + 1) for i in top_hits)
    ideal_hits = min(k, len(relevant))
    ideal_dcg = sum(1 / log2(i + 1) for i in range(1, ideal_hits + 1))
    recall = len(top_hits) / len(relevant)
    reciprocal_rank = 1 / hits[0] if hits else 0.0
    return recall, reciprocal_rank, dcg / ideal_dcg


def build_lexical_scorer(documents):
    counts = [Counter(tokenize(doc["text"])) for doc in documents]
    lengths = [sum(count.values()) for count in counts]
    size = len(documents)
    mean_length = sum(lengths) / size
    frequencies = Counter(term for count in counts for term in count)
    tfidf_idf = {
        term: 1 + log((size + 1) / (frequency + 1))
        for term, frequency in frequencies.items()
    }
    bm25_idf = {
        term: log(1 + (size - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in frequencies.items()
    }
    vectors = [tfidf(count, tfidf_idf) for count in counts]

    def score_query(question: str, method: str):
        query = Counter(
            term for term in tokenize(question) if term in frequencies
        )
        if method == "TF-IDF":
            query_vector = tfidf(query, tfidf_idf)
            return [
                sum(
                    weight * vector.get(term, 0.0)
                    for term, weight in query_vector.items()
                )
                for vector in vectors
            ]
        if method == "BM25":
            return [
                bm25(query, count, bm25_idf, length / mean_length)
                for count, length in zip(counts, lengths, strict=True)
            ]
        raise ValueError(f"Unknown lexical method: {method}")

    return score_query


def main() -> None:
    corpus_path = OUTPUT / "pilot_documents.jsonl"
    lines = corpus_path.read_text(encoding="utf-8").splitlines()
    documents = [json.loads(line) for line in lines]
    questions_path = OUTPUT.parent / "pilot_questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    doc_ids = [doc["id"] for doc in documents]
    score_query = build_lexical_scorer(documents)
    results = {"TF-IDF": [], "BM25": []}

    for index, item in enumerate(questions, 1):
        relevant = set(item["relevant"])
        if not relevant or not relevant.issubset(doc_ids):
            raise ValueError(f"Invalid labels for pilot question {index}")
        for method in results:
            values = score_query(item["question"], method)
            ranking = rank(doc_ids, values)
            results[method].append(metrics(ranking, relevant, k=3))
            print(f"{index} {method}: {', '.join(ranking[:3])}")

    print("\nMethod    Recall@3     MRR   NDCG@3")
    for method, rows in results.items():
        recall, mrr, ndcg = (sum(column) / len(rows) for column in zip(*rows))
        print(f"{method:<8}  {recall:8.3f}  {mrr:6.3f}  {ndcg:7.3f}")


if __name__ == "__main__":
    main()
