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
