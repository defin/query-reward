import argparse
import json
import random
from collections import Counter
from pathlib import Path

import sqlglot

from . import db, mutations, templates

DATASET_PATH = Path("data") / "dataset.jsonl"
MIN_EXAMPLES = 200
FAILURE_TYPES = (
    ("missing_filter", mutations.missing_filter),
    ("wrong_aggregation", mutations.wrong_aggregation),
    ("unsafe", mutations.unsafe),
    ("misjoined", mutations.misjoined),
    ("wrong_filter", mutations.wrong_filter),
)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m query_reward")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build-db", help="build the seeded SQLite database from the fixed seed")
    commands.add_parser("make-dataset", help="generate the dataset and print kept and dropped counts")
    args = parser.parse_args(argv)

    if args.command == "build-db":
        receipts, lines = db.build()
        print(f"{db.DB_PATH}: {receipts} receipts, {lines} sales lines")
    elif args.command == "make-dataset":
        make_dataset()


def _usable(result):
    """At least one row, and not a single zero or NULL."""
    columns, rows = result
    return bool(rows) and not (len(rows) == 1 and columns == 1 and rows[0][0] in (0, None))


def _first_acceptable(con, alternatives, good, ordered, must_differ):
    """The first alternative that runs and, unless exempt, gives a different
    result from the correct query; None if there is none."""
    for sql in alternatives:
        try:
            result = db.run_query(con, sql)
        except db.QueryFailed:
            return None
        if not must_differ or not db.same_result(good, result, ordered):
            return sql
    return None


def make_dataset():
    rng = random.Random(templates.SEED)
    kept, dropped = Counter(), Counter()
    examples, dropped_examples = [], 0

    con = db.connect_read_only()
    try:
        for fill in templates.fills():
            sql_good = fill.sql()
            try:
                good = db.run_query(con, sql_good)
            except db.QueryFailed:
                good = None
            if good is None or not _usable(good):
                dropped_examples += 1
                continue
            ordered = sqlglot.parse_one(sql_good, read="sqlite").args.get("order") is not None

            sql_bad, sql_bad_types = [], []
            for name, mutate in FAILURE_TYPES:
                for alternatives in mutate(fill, rng):
                    chosen = _first_acceptable(
                        con, alternatives, good, ordered, must_differ=name != "unsafe"
                    )
                    if chosen is None:
                        dropped[name] += 1
                    else:
                        kept[name] += 1
                        sql_bad.append(chosen)
                        sql_bad_types.append(name)
            examples.append(
                {
                    "question": fill.question(),
                    "sql_good": sql_good,
                    "sql_bad": sql_bad,
                    "sql_bad_types": sql_bad_types,
                }
            )
    finally:
        con.close()

    print(f"{'failure type':<18} {'kept':>5} {'dropped':>8}")
    for name, _ in FAILURE_TYPES:
        print(f"{name:<18} {kept[name]:>5} {dropped[name]:>8}")
    print(f"{'examples':<18} {len(examples):>5} {dropped_examples:>8}")

    if len(examples) < MIN_EXAMPLES:
        raise SystemExit(f"only {len(examples)} examples survived; at least {MIN_EXAMPLES} are needed")

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATASET_PATH.open("w", encoding="utf-8") as out:
        for example in examples:
            out.write(json.dumps(example) + "\n")
    print(f"wrote {len(examples)} examples to {DATASET_PATH}")
