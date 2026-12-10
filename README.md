# rag-retrieval-benchmark

A research project on retrieval for retrieval-augmented generation (RAG)
using the scikit-learn User Guide. The corpus builder samples eight guide
pages and treats each page as one retrieval document.

## Build the corpus

Use Python 3.13 and run from the repository root:

```sh
python3 build_corpus.py
```

The script downloads reStructuredText source from a fixed revision of
scikit-learn 1.8.0 and writes document IDs, source URLs, and text to
`data/corpus/documents.jsonl`. It saves the upstream BSD 3-Clause notice
as `data/corpus/COPYING`. Generated files are excluded from Git.

The corpus covers eight selected topics and uses raw source, including
markup and unexpanded Sphinx directives. Results on this subset would apply
only to retrieval within the sampled corpus.

## Sources

- [Pinned scikit-learn source](https://github.com/scikit-learn/scikit-learn/tree/646da0f072a8afef6a980aa427a710311e67eb9d/doc/modules)
- [Upstream license](https://github.com/scikit-learn/scikit-learn/blob/646da0f072a8afef6a980aa427a710311e67eb9d/COPYING)

## Lexical retrieval pilot

```sh
python3 run_pilot.py
```

The runner compares cosine similarity over normalized TF-IDF vectors with
BM25 (`k1=1.2`, `b=0.75`). Both methods use the same lowercase word tokenizer
and estimate document frequencies from the corpus. Ties are ordered by
document ID. The runner prints the top three document IDs per query and
macro-averages Recall@3, full-ranking MRR, and binary NDCG@3.

| Method | Recall@3 | MRR | NDCG@3 |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.833 | 0.854 | 0.833 |
| BM25 | 1.000 | 0.917 | 0.938 |

The pilot contains six hand-written development questions with one judged
source each. The limited relevance judgments may miss other useful sources.
The difference in Recall@3 comes from a single question about column-wise
transformations. The pilot has no held-out test set and does not establish
which method performs better on the full User Guide.
