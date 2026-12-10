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
