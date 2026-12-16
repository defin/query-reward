"""Step 2's check: the generator exits with an error under 200 examples.

Run from the repository root, after build-db:
    python -m unittest discover -s tests
"""

import unittest
from pathlib import Path
from unittest import mock

from query_reward import cli, templates


class MakeDatasetTest(unittest.TestCase):
    def test_exits_with_an_error_under_200_examples(self):
        fills = templates.fills()[:199]
        unwritten = Path("data") / "test-under-200.jsonl"
        self.assertFalse(unwritten.exists())

        with (
            mock.patch.object(templates, "fills", return_value=fills),
            mock.patch.object(cli, "DATASET_PATH", unwritten),
        ):
            with self.assertRaises(SystemExit) as stop:
                cli.make_dataset()

        self.assertIn("only 199 examples survived", str(stop.exception.code))
        self.assertFalse(unwritten.exists())


if __name__ == "__main__":
    unittest.main()
