# Development error analysis

These examples use the draft development labels. Ranks are one-based.

| Development query | Labeled page | TF-IDF rank | BM25 rank | MiniLM rank |
| --- | --- | ---: | ---: | ---: |
| Compare predicted frequencies with observed event frequencies | calibration | 7 | 6 | 1 |
| Fill in a measurement using similar rows | impute | 7 | 6 | 4 |
| Drop columns with almost no variation | feature_selection | 6 | 19 | 8 |
| Shuffle a feature and measure the score drop | permutation_importance | 4 | 6 | 12 |

MiniLM retrieved the calibration guide first for a question that did not
name calibration or reliability diagrams. It was less successful on
permutation importance. Its top pages included model evaluation and
cross-validation, which relate to scoring but do not explain this
procedure. TF-IDF put the target fourth. Semantic similarity helped one
paraphrase and did not reliably resolve another.

All three methods missed the imputation and low-variance feature-selection
guides in the top three. The two lexical methods ranked preprocessing first
for imputation, and MiniLM ranked Gaussian processes first. For the
low-variance question, preprocessing also appeared in every top three.
These are examples of broad topics outranking a specific procedure.

The mixed-type preprocessing question required two sources. MiniLM ranked
`preprocessing` first and `compose` fourth. TF-IDF and BM25 both returned
both pages in the top three. This illustrates why a first-hit metric such
as MRR cannot measure retrieval coverage on its own.

For label review, check whether any high-ranked alternatives independently
answer the question. A page that shares terminology may still be an
insufficient source. Confirm the relevance judgments before testing
changes to tokenization, chunking, or score aggregation.
