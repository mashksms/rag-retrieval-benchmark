# rag-retrieval-benchmark

A page-level retrieval benchmark for retrieval-augmented generation using
the scikit-learn User Guide.

## Corpus and questions

Use Python 3.13 and run from the repository root:

```sh
python3 build_corpus.py
```

The builder fetches 27 pages from scikit-learn 1.8.0 at revision
`646da0f072a8afef6a980aa427a710311e67eb9d`. It saves the source URL for each
page and the upstream BSD 3-Clause notice in the local corpus directory.
A lightweight reStructuredText cleaner keeps heading text, paragraphs, and
inline link labels. It removes directive blocks for figures, includes, code,
and display math. The cleaner does not expand Sphinx includes or resolve
cross-references. Some example output and inline notation can remain.

The dataset contains 24 development and 12 test questions, with 42
binary relevance judgments. Question and answer intents are assigned to
one split. Both splits use the same document index, and source pages can
appear in both. The labels include single-source and multi-source questions,
as well as paraphrases written without the names of the expected estimators.

The questions and judgments are assistant-authored drafts. Evidence markers
identify passages in the pinned pages and are checked against the corpus.
Independent human review and exhaustive relevance assessment are pending.

The original eight-page pilot can still be reproduced with
`python3 run_pilot.py` after rebuilding the corpus.

- [Pinned User Guide source](https://github.com/scikit-learn/scikit-learn/tree/646da0f072a8afef6a980aa427a710311e67eb9d/doc/modules)
- [Upstream license](https://github.com/scikit-learn/scikit-learn/blob/646da0f072a8afef6a980aa427a710311e67eb9d/COPYING)


## Reproduce the benchmark

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p models/minilm
model_url=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/826711e54e001c83835913827a843d8dd0a1def9
curl -fL "$model_url/tokenizer.json" -o models/minilm/tokenizer.json
curl -fL "$model_url/onnx/model.onnx" -o models/minilm/model.onnx
.venv/bin/python -m unittest -v
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python benchmark.py --split dev
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python benchmark.py --split test
.venv/bin/python plot_results.py
```

The pinned [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/826711e54e001c83835913827a843d8dd0a1def9)
uses the Apache-2.0 license. Model files and the generated corpus are local
artifacts excluded from Git.

### Protocol

- All methods index the same cleaned pages. TF-IDF uses smoothed IDF and
  cosine similarity. BM25 uses `k1=1.2`, `b=0.75`, and the same lowercase
  word tokenizer. Lexical methods return no hits for out-of-vocabulary
  queries and omit zero-score pages.
- MiniLM encodes non-overlapping windows of up to 256 WordPieces, including
  special tokens. It averages non-padding token vectors and L2-normalizes
  each embedding. The page score is the maximum cosine similarity across
  its windows. The query encoder uses the first 256 tokens if a query is
  longer than the model limit.
- Scores are sorted descending with document ID as the tie-breaker.
  Recall@1/3/5, full-ranking MRR, and binary NDCG@3 are macro-averaged over
  questions. Parameters and ranking rules are fixed before the test run.
- Latency is elapsed wall-clock time for single-query tokenization, scoring,
  and ranking. Three warm-up runs per method precede five timed repetitions
  per question. P50 and P95 pool all repetitions within a split and method.
  Corpus building, model loading, and indexing are outside the timed region.
  MiniLM uses one ONNX Runtime CPU inference thread.

### Limitations

This is a small, single-domain benchmark with draft source judgments. Some
useful pages are likely unjudged. The test split is a fixed holdout for this
run, but the public labels make it unsuitable as a blind benchmark.
Pretraining overlap with the documentation is unknown.

Dense windows keep the evaluation unit at page level, but max pooling across
windows can favor longer pages. Differences may reflect both the scoring
method and how each method represents a long page. Latency is
machine-specific and measures the in-memory implementations on this corpus.

## Results

The recorded runs used an Apple M4 CPU, macOS 15.6.1, and Python 3.13.7.
Two corpus builds produced the same SHA-256 for `documents.jsonl`:
`b65e9348a9972e75a5fe2dc67bb8b2bccf9c7c30d64274efb8b7dac97f499a3d`.

| Split | Method | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@3 | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev | TF-IDF | 0.563 | 0.833 | 0.875 | 0.751 | 0.751 | 0.037 | 0.055 |
| Dev | BM25 | 0.604 | 0.646 | 0.729 | 0.720 | 0.647 | 0.069 | 0.089 |
| Dev | MiniLM | 0.688 | 0.854 | 0.917 | 0.825 | 0.807 | 4.860 | 5.902 |
| Test | TF-IDF | 0.375 | 0.667 | 0.833 | 0.618 | 0.588 | 0.040 | 0.063 |
| Test | BM25 | 0.500 | 0.875 | 0.917 | 0.741 | 0.756 | 0.078 | 0.092 |
| Test | MiniLM | 0.583 | 0.875 | 0.917 | 0.788 | 0.793 | 5.743 | 7.261 |

MiniLM and BM25 had the same test Recall@3 and Recall@5. MiniLM had higher
test MRR and NDCG@3, with higher query latency. The relative ordering of
TF-IDF and BM25 by Recall@3 changed across splits. With 12 test questions,
individual queries and incomplete labels can noticeably move the averages.

- Development [summary](results/dev_summary.csv) and [per-query results](results/dev_queries.csv)
- Test [summary](results/test_summary.csv) and [per-query results](results/test_queries.csv)
- [Quality and latency charts](results/comparison.png)
- [Development error analysis](results/dev_error_analysis.md)
