"""Pairs of a better and a worse query for one question, in two styles.

Template style: the dataset's pairs, the correct query and an edit of it;
the kind is the failure type.

Generator style, from the generator's recorded candidates for a question,
put in canonical form, with duplicates removed:
  natural             a candidate that matches the correct result, and one
                      that does not
  wrong_question      a matching candidate, and a matching candidate from
                      another question of the same template whose result,
                      run, differs from this question's correct result
  edited_select_star  a matching candidate, and the same with its select list
                      replaced by * and GROUP BY and ORDER BY removed
  edited_cross_join   ... with one join condition on the expected keys removed
  edited_misjoin      ... with one such join condition swapped to the wrong
                      key, as in the dataset's misjoined edits
Every edit is run and kept only if it passes the dataset's checks: it runs
within the time limit and, unless it is unsafe (select star, cross join),
gives a different result from the correct query.
"""

import json
import random
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from . import candidates, db, scorer, templates

SEED = 2025
VALIDATION_TEMPLATES = 3
VALIDATION_PATH = Path("data") / "validation.json"
TRAIN_RECORDING_PATH = Path("data") / "candidates-train.jsonl"
FIT_PAIRS_PATH = Path("data") / "pairs-fit.jsonl"
VALIDATION_PAIRS_PATH = Path("data") / "pairs-validation.jsonl"
HELD_OUT_PAIRS_PATH = Path("data") / "pairs-held-out.jsonl"  # generator style, from data/candidates.jsonl
# How many pairs of each (style, kind) are kept, sampled with the seed; None
# keeps all. Template style is given one total, shared among its failure types
# in proportion (largest remainder).
FIT_QUOTAS = {
    ("generator", "natural"): None,
    ("generator", "wrong_question"): 900,
    ("generator", "edited_select_star"): 150,
    ("generator", "edited_cross_join"): 150,
    ("generator", "edited_misjoin"): 150,
}
FIT_TEMPLATE_TOTAL = 600
VALIDATION_QUOTAS = {("generator", "wrong_question"): 150}
VALIDATION_TEMPLATE_TOTAL = None
JOINED_MEASURES = {1, 2, 4, 6, 8, 9}  # measures whose correct query has a join
GENERATOR_KINDS = ("natural", "wrong_question", "edited_select_star", "edited_cross_join", "edited_misjoin")
UNSAFE_EDITS = {"edited_select_star", "edited_cross_join"}

# A join condition on the expected keys, and the wrong key it is swapped to.
_WRONG_KEYS = {
    frozenset({("sales", "receipt_id"), ("receipts", "receipt_id")}): (("sales", "category_id"), ("receipts", "receipt_id")),
    frozenset({("categories", "category_id"), ("sales", "category_id")}): (("categories", "category_id"), ("sales", "receipt_id")),
}


def choose_validation(training_templates):
    """Three training templates drawn with the fixed seed, again until at
    least one has a join in its correct query."""
    rng = random.Random(SEED)
    measure = {t.number: t.measure for t in templates.TEMPLATES}
    numbers = sorted(training_templates)
    while True:
        chosen = sorted(rng.sample(numbers, VALIDATION_TEMPLATES))
        if any(measure[n] in JOINED_MEASURES for n in chosen):
            return chosen


def _ordered(sql):
    return sqlglot.parse_one(sql, read="sqlite").args.get("order") is not None


def extra_columns_only(good, got, ordered):
    """More columns than the correct result, and some choice of them, in some
    order, gives the correct result under the rule."""
    (good_columns, _), (got_columns, got_rows) = good, got
    if got_columns <= good_columns:
        return False
    for chosen in permutations(range(got_columns), good_columns):
        if db.same_result(good, (good_columns, [tuple(row[c] for c in chosen) for row in got_rows]), ordered):
            return True
    return False


def template_pairs(examples):
    return [
        {"style": "template", "kind": kind, "template": e["template"], "question": e["question"],
         "good": e["sql_good"], "bad": bad}
        for e in examples
        for bad, kind in zip(e["sql_bad"], e["sql_bad_types"])
    ]


def _key_joins(tree):
    """The joins on the expected keys, by their index among the tree's joins,
    each with its wrong-key condition in the query's own aliases."""
    tables = {}
    for table in tree.find_all(exp.Table):
        name = table.alias_or_name
        tables[name] = table.name if tables.get(name, table.name) == table.name else None
    found = []
    for index, join in enumerate(tree.find_all(exp.Join)):
        on = join.args.get("on")
        if not (isinstance(on, exp.EQ) and isinstance(on.this, exp.Column) and isinstance(on.expression, exp.Column)):
            continue
        left, right = on.this, on.expression
        left_table, right_table = tables.get(left.table), tables.get(right.table)
        key = frozenset({(left_table, left.name), (right_table, right.name)})
        if None in (left_table, right_table) or left_table == right_table or key not in _WRONG_KEYS:
            continue
        alias = {left_table: left.table, right_table: right.table}
        (t1, c1), (t2, c2) = _WRONG_KEYS[key]
        found.append((index, f"{alias[t1]}.{c1} = {alias[t2]}.{c2}"))
    return found


def _edits(sql, rng):
    """The edits a candidate takes, as (kind, query in canonical form); none if
    it does not parse."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        return []
    if tree is None:
        return []
    edited = []
    if isinstance(tree, exp.Select):
        star = tree.copy()
        star.set("expressions", [exp.Star()])
        star.set("group", None)
        star.set("order", None)
        edited.append(("edited_select_star", star))
    joins = _key_joins(tree)
    if joins:
        index, _ = rng.choice(joins)
        cross = tree.copy()
        list(cross.find_all(exp.Join))[index].set("on", None)
        edited.append(("edited_cross_join", cross))
        index, wrong = rng.choice(joins)
        misjoin = tree.copy()
        list(misjoin.find_all(exp.Join))[index].set("on", sqlglot.condition(wrong, dialect="sqlite"))
        edited.append(("edited_misjoin", misjoin))
    out = []
    for kind, tree in edited:
        try:
            out.append((kind, scorer.canonical(tree.sql(dialect="sqlite"))))
        except SqlglotError:
            continue
    return out


def generator_pairs(examples, recording, con, rng, stats=None):
    """Generator-style pairs for the examples' questions, from the recording.
    If stats is a Counter, every recorded candidate (unwrapped) is counted as
    failed, match, extra_columns_only or other_mismatch."""
    with Path(recording).open(encoding="utf-8") as f:
        recorded = {row["question"]: row["candidates"] for row in map(json.loads, f)}
    results = {}

    def run(sql):
        if sql not in results:
            try:
                results[sql] = db.run_query(con, sql)
            except db.QueryFailed:
                results[sql] = None
        return results[sql]

    info = {}
    for example in examples:
        question = example["question"]
        good = db.run_query(con, example["sql_good"])
        ordered = _ordered(example["sql_good"])
        raw = [candidates.unwrap(response) for response in recorded[question]]
        if stats is not None:
            for sql in raw:
                got = run(sql)
                stats["total"] += 1
                if got is None:
                    stats["failed"] += 1
                elif db.same_result(good, got, ordered):
                    stats["match"] += 1
                elif extra_columns_only(good, got, ordered):
                    stats["extra_columns_only"] += 1
                else:
                    stats["other_mismatch"] += 1
        unique = list(dict.fromkeys(scorer.canonical(sql) for sql in raw))
        matching = [s for s in unique if run(s) is not None and db.same_result(good, run(s), ordered)]
        info[question] = (example, good, ordered, unique, matching)

    by_template = defaultdict(list)
    for question, (example, *_) in info.items():
        by_template[example["template"]].append(question)

    pairs = []
    for question, (example, good, ordered, unique, matching) in info.items():
        base = {"style": "generator", "template": example["template"], "question": question}
        not_matching = [s for s in unique if s not in matching]
        pairs += [{**base, "kind": "natural", "good": g, "bad": b} for g in matching for b in not_matching]

        others = list(dict.fromkeys(
            h for other in by_template[example["template"]] if other != question
            for h in info[other][4] if h not in matching
        ))
        others = [h for h in others if run(h) is not None and not db.same_result(good, run(h), ordered)]
        pairs += [{**base, "kind": "wrong_question", "good": g, "bad": h} for g in matching for h in others]

        for g in matching:
            for kind, edited in _edits(g, rng):
                got = run(edited)
                if edited == g or got is None:
                    continue
                if kind not in UNSAFE_EDITS and db.same_result(good, got, ordered):
                    continue
                pairs.append({**base, "kind": kind, "good": g, "bad": edited})
    return pairs


def sample(pairs, quotas, template_total, rng):
    """The pairs kept under per-kind quotas: each (style, kind) in quotas keeps
    that many (all if None or if it has fewer), any other generator kind keeps
    all, and template style keeps template_total in all (all if None), shared
    among its kinds in proportion by largest remainder. Sampled with rng."""
    strata = defaultdict(list)
    for pair in pairs:
        strata[(pair["style"], pair["kind"])].append(pair)
    template_keys = sorted(k for k in strata if k[0] == "template")
    template_count = sum(len(strata[k]) for k in template_keys)
    allotted = {}
    if template_total is not None and template_count > template_total:
        shares = {k: len(strata[k]) * template_total / template_count for k in template_keys}
        allotted = {k: int(shares[k]) for k in template_keys}
        by_remainder = sorted(template_keys, key=lambda k: (-(shares[k] - allotted[k]), k))
        for k in by_remainder[: template_total - sum(allotted.values())]:
            allotted[k] += 1
    kept = []
    for key in sorted(strata):
        group = strata[key]
        quota = allotted.get(key) if key[0] == "template" else quotas.get(key)
        kept += group if quota is None or quota >= len(group) else rng.sample(group, quota)
    return kept


def counts(pairs):
    return Counter((p["style"], p["kind"]) for p in pairs)


def wrong_filter_edit(good, bad):
    """Whether a wrong-filter query changed the date or the register."""
    def strings(sql):
        return {lit.this for lit in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Literal) if lit.is_string}
    return "date" if strings(good) != strings(bad) else "register"


def accuracy(pairs, score):
    """Pairs in which the better query has the higher four-decimal score, by
    (style, kind) and, for template-style wrong filter, by date or register."""
    cache = {}

    def scored(question, sql):
        if (question, sql) not in cache:
            cache[(question, sql)] = round(score(question, sql), 4)
        return cache[(question, sql)]

    total, wins = Counter(), Counter()
    for pair in pairs:
        keys = [("all", "all"), (pair["style"], "all"), (pair["style"], pair["kind"])]
        if pair["style"] == "template" and pair["kind"] == "wrong_filter":
            keys.append(("template", "wrong_filter_" + wrong_filter_edit(pair["good"], pair["bad"])))
        won = scored(pair["question"], pair["good"]) > scored(pair["question"], pair["bad"])
        for key in keys:
            total[key] += 1
            wins[key] += won
    return total, wins


def report(total, wins, indent="  "):
    for key in sorted(total, key=lambda k: (k[0] != "all", k[0], k[1] != "all", k[1])):
        style, kind = key
        print(f"{indent}{style:<10} {kind:<22} {100 * wins[key] / total[key]:5.1f}% ({wins[key]}/{total[key]})")


def write(pairs, path):
    with Path(path).open("w", encoding="utf-8") as out:
        for pair in pairs:
            out.write(json.dumps(pair) + "\n")


def read(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
