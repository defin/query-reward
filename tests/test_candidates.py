"""Step 5's check: replay reads the recording and makes no API call.

Run from the repository root:
    python -m unittest discover -s tests -p test_candidates.py
"""

import json
import unittest
from unittest import mock

from query_reward import candidates, cli


class ReplayTest(unittest.TestCase):
    def setUp(self):
        with candidates.RECORDING_PATH.open(encoding="utf-8") as f:
            self.recorded = {row["question"]: row["candidates"] for row in map(json.loads, f)}

    def test_replay_reads_the_recording_and_makes_no_api_call(self):
        no_client = mock.patch.object(candidates, "_client", side_effect=AssertionError("API client made"))
        with no_client:
            for example in cli.held_out_examples():
                question = example["question"]
                self.assertEqual(candidates.get(question), self.recorded[question])
                self.assertEqual(len(candidates.get(question)), candidates.N)
                self.assertEqual(candidates.get(question, n=3), self.recorded[question][:3])

    def test_a_question_without_candidates_is_reported_with_the_live_flag(self):
        with self.assertRaises(candidates.NoCandidates) as missing:
            candidates.get("How many receipts are there on the moon?")
        self.assertIn("--live", str(missing.exception))


if __name__ == "__main__":
    unittest.main()
