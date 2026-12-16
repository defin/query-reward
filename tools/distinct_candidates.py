"""Distinct candidates per held-out question, after unwrapping and canonical
form: the average, and how many questions have only one.

Run from the repository root:
    PYTHONPATH=src python tools/distinct_candidates.py
"""

import json

from query_reward import candidates, scorer

with candidates.RECORDING_PATH.open(encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

distinct = [len({scorer.canonical(candidates.unwrap(c)) for c in row["candidates"]}) for row in rows]
print(f"questions: {len(rows)}")
print(f"distinct candidates per question, average: {sum(distinct) / len(distinct):.2f}")
print(f"questions with only one distinct candidate: {distinct.count(1)}")
