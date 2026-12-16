import argparse
import json
import random
from collections import Counter
from pathlib import Path

import sqlglot

from . import db, mutations, templates

DATASET_PATH = Path("data") / "dataset.jsonl"
SPLIT_PATH = Path("data") / "split.json"
MIN_EXAMPLES = 200
HELD_OUT_TEMPLATES = 9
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
    commands.add_parser("make-dataset", help="generate the dataset and the split, and print kept and dropped counts")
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
    examples, example_templates, dropped_examples = [], [], 0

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
            example_templates.append(fill.template.number)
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

    held_out = _split(examples, example_templates)
    test = [e for e, n in zip(examples, example_templates) if n in held_out]
    test_types = Counter(name for e in test for name in e["sql_bad_types"])
    print(f"held-out templates: {held_out}")
    print(f"{'test set':<18} {'queries':>7}")
    for name, _ in FAILURE_TYPES:
        print(f"{name:<18} {test_types[name]:>7}")
    print(f"{'examples':<18} {len(test):>7}")

    with SPLIT_PATH.open("w", encoding="utf-8") as out:
        out.write(json.dumps(held_out) + "\n")
    print(f"wrote {len(held_out)} held-out templates to {SPLIT_PATH}")


def _split(examples, example_templates):
    """Draw nine templates from the fixed seed, again until every failure
    type appears among their examples' wrong queries."""
    wanted = {name for name, _ in FAILURE_TYPES}
    types_by_template = {}
    for example, number in zip(examples, example_templates):
        types_by_template.setdefault(number, set()).update(example["sql_bad_types"])
    if not wanted <= set().union(*types_by_template.values()):
        raise SystemExit("a failure type is missing from the whole dataset, so no split can hold it")

    rng = random.Random(templates.SEED)
    numbers = [template.number for template in templates.TEMPLATES]
    while True:
        held_out = sorted(rng.sample(numbers, HELD_OUT_TEMPLATES))
        if wanted <= set().union(*(types_by_template.get(n, set()) for n in held_out)):
            return held_out
