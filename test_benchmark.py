"""Hand-calculated checks for ranking metrics and preprocessing."""

from math import log2
import unittest

from benchmark import evaluate, rank_query
from build_corpus import clean_rst
from run_pilot import build_lexical_scorer, metrics, rank


class RankingTests(unittest.TestCase):
    def test_multiple_relevant_documents(self):
        scores = evaluate(["a", "b", "c", "d"], {"b", "d"})
        self.assertEqual(scores["recall_at_1"], 0)
        self.assertEqual(scores["recall_at_3"], 0.5)
        self.assertEqual(scores["recall_at_5"], 1)
        self.assertEqual(scores["mrr"], 0.5)
        self.assertAlmostEqual(
            scores["ndcg_at_3"], (1 / log2(3)) / (1 + 1 / log2(3))
        )

    def test_empty_cases_and_cutoff(self):
        self.assertEqual(metrics([], {"a"}, 3), (0, 0, 0))
        self.assertEqual(metrics(["a"], set(), 3), (0, 0, 0))
        self.assertEqual(metrics(["b", "a"], {"a"}, 1), (0, 0.5, 0))
        with self.assertRaises(ValueError):
            metrics(["a"], {"a"}, 0)

    def test_duplicate_ids_and_ties(self):
        self.assertEqual(metrics(["a", "a", "b"], {"a", "b"}, 2), (1, 1, 1))
        self.assertEqual(rank(["b", "a"], [0.2, 0.2]), ["a", "b"])

    def test_lexical_retrieval_handles_oov_and_zero_scores(self):
        documents = [{"text": "trees"}, {"text": "neighbors"}]
        scorer = build_lexical_scorer(documents)
        for method in ("TF-IDF", "BM25"):
            with self.subTest(method=method):
                self.assertEqual(
                    rank_query("zxqv", method, ["a", "b"], scorer, None), []
                )
                self.assertEqual(
                    rank_query("trees", method, ["a", "b"], scorer, None),
                    ["a"],
                )

    def test_blank_dense_query_does_not_run_the_encoder(self):
        self.assertEqual(rank_query(" \t", "MiniLM", [], None, None), [])


class CorpusTests(unittest.TestCase):
    def test_keep_heading_and_role_at_start_of_line(self):
        rst = (
            ".. _ref:\n\nHeading\n=======\n\n"
            ":class:`Thing` is useful.\n\n"
            ".. note::\n\n   Keep this paragraph.\n\n"
            ".. figure:: image.png\n\n   Ignore this caption.\n\n"
            "Use `this site <https://example.com>`_.\n"
        )
        self.assertEqual(
            clean_rst(rst),
            "Heading\n\nThing is useful.\n\n"
            "Keep this paragraph.\n\nUse this site.",
        )


if __name__ == "__main__":
    unittest.main()
