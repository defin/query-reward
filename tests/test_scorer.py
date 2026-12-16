"""The two required scorer tests.

Run from the repository root:
    python -m unittest discover -s tests
The weights are fetched from the release if weights/ is absent.
"""

import json
import unittest

from query_reward import scorer


class ScorerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = scorer.load()
        with scorer.PUBLISHED_SCORES_PATH.open(encoding="utf-8") as f:
            cls.published = [json.loads(line) for line in f]

    def test_scoring_twice_gives_identical_scores(self):
        row = self.published[0]
        for sql in [row["sql_good"], *row["sql_bad"]]:
            self.assertEqual(
                self.scorer.score(row["question"], sql), self.scorer.score(row["question"], sql)
            )

    def test_shipped_weights_reproduce_the_published_scores(self):
        for row in self.published:
            pairs = [(row["sql_good"], row["score_good"]), *zip(row["sql_bad"], row["scores_bad"])]
            for sql, published in pairs:
                with self.subTest(question=row["question"], sql=sql):
                    self.assertAlmostEqual(
                        self.scorer.score(row["question"], sql), published, delta=0.001
                    )


if __name__ == "__main__":
    unittest.main()
