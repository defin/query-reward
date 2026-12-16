"""The read-only connection: a recursive CTE runs, and a write is still refused.

Run from the repository root, after build-db:
    python -m unittest discover -s tests -p test_db.py
"""

import unittest

from query_reward import db

# A recorded candidate that failed with "not authorized" before recursive
# CTEs were allowed.
RECURSIVE_CANDIDATE = """WITH RECURSIVE hours(h) AS (
    SELECT 0
    UNION ALL
    SELECT h + 1 FROM hours WHERE h < 23
),
counts AS (
    SELECT CAST(strftime('%H', sold_at) AS INTEGER) AS h,
           COUNT(*) AS n
    FROM receipts
    WHERE sold_at >= '2025-03-01' AND sold_at < '2025-04-01'
    GROUP BY h
)
SELECT hours.h AS hour,
       COALESCE(counts.n, 0) AS sales
FROM hours
LEFT JOIN counts ON counts.h = hours.h
ORDER BY hour;"""


class ReadOnlyConnectionTest(unittest.TestCase):
    def setUp(self):
        self.con = db.connect_read_only()

    def tearDown(self):
        self.con.close()

    def test_a_recursive_cte_runs(self):
        columns, rows = db.run_query(self.con, RECURSIVE_CANDIDATE)
        self.assertEqual(columns, 2)
        self.assertEqual([hour for hour, _ in rows], list(range(24)))

    def test_a_write_is_still_refused(self):
        for sql in ("CREATE TABLE t (x)", "DELETE FROM receipts", "UPDATE receipts SET clerk = 1"):
            with self.subTest(sql=sql), self.assertRaises(db.QueryFailed):
                db.run_query(self.con, sql)


if __name__ == "__main__":
    unittest.main()
