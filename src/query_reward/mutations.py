"""The sqlglot edits, one function per failure type.

Each function takes a fill and the seeded generator and returns a list of
edits. An edit is a list of alternative wrong queries, in the order they are
tried; only the wrong-filter edits have more than one.
"""

import sqlglot
from sqlglot import exp

from . import db, templates


def _parse(sql):
    return sqlglot.parse_one(sql, read="sqlite")


def _write(tree):
    # Written, parsed and written again: an edited tree can write differently
    # from its own parse (a join without its condition writes as a comma join,
    # which parses back as CROSS JOIN), and the stored text must be canonical.
    return _parse(tree.sql(dialect="sqlite")).sql(dialect="sqlite")


def _conditions(tree):
    condition = tree.args["where"].this
    return list(condition.flatten()) if isinstance(condition, exp.And) else [condition]


def _with_conditions(tree, conditions):
    tree = tree.copy()
    tree.set("where", exp.Where(this=exp.and_(*conditions)) if conditions else None)
    return tree


def _is_date(condition):
    return isinstance(condition, (exp.GTE, exp.LT)) and condition.this.name == "sold_at"


def _is_register(condition):
    return isinstance(condition, exp.EQ) and condition.this.name == "register"


def _join(tree, table):
    return next(join for join in tree.args.get("joins") or [] if join.this.name == table)


def _has_join(tree, table):
    return any(join.this.name == table for join in tree.args.get("joins") or [])


def missing_filter(fill, rng):
    """Remove the date range; remove the register condition."""
    tree = _parse(fill.sql())
    conditions = _conditions(tree)
    edits = [[_write(_with_conditions(tree, [c for c in conditions if not _is_date(c)]))]]
    if any(_is_register(c) for c in conditions):
        edits.append([_write(_with_conditions(tree, [c for c in conditions if not _is_register(c)]))])
    return edits


def wrong_aggregation(fill, rng):
    """Units for revenue or revenue for units; lines counted for receipts;
    average per line for average per receipt."""
    tree = _parse(fill.sql())
    measure = fill.template.measure
    if measure in (3, 5, 7):
        tree = tree.join("sales AS s", on="s.receipt_id = r.receipt_id", dialect="sqlite")
    elif measure == 9:
        tree.find(exp.Count).replace(exp.Count(this=exp.Star()))
    else:
        total = next(
            e for e in tree.expressions if isinstance(e, exp.Alias) and isinstance(e.this, exp.Sum)
        )
        if measure == 1:
            total.replace(exp.alias_(_parse("SUM(s.price * s.units)"), "revenue"))
        else:
            total.replace(exp.alias_(_parse("SUM(s.units)"), "units"))
    return [[_write(tree)]]


def unsafe(fill, rng):
    """SELECT * without GROUP BY and ORDER BY; a join condition removed."""
    tree = _parse(fill.sql())
    star = tree.copy()
    star.set("expressions", [exp.Star()])
    star.set("group", None)
    star.set("order", None)
    edits = [[_write(star)]]
    if tree.args.get("joins"):
        cross = tree.copy()
        rng.choice(cross.args["joins"]).set("on", None)
        edits.append([_write(cross)])
    return edits


def misjoined(fill, rng):
    """Lines joined to categories on the receipt id; receipts joined to lines
    on the line's category id."""
    tree = _parse(fill.sql())
    edits = []
    for table, on in (
        ("categories", "c.category_id = s.receipt_id"),
        ("sales", "s.category_id = r.receipt_id"),
    ):
        if _has_join(tree, table):
            edited = tree.copy()
            _join(edited, table).set("on", sqlglot.condition(on, dialect="sqlite"))
            edits.append([_write(edited)])
    return edits


def _with_period(tree, period):
    tree = tree.copy()
    for condition in _conditions(tree):
        if _is_date(condition):
            bound = period.start if isinstance(condition, exp.GTE) else period.end
            condition.expression.replace(exp.Literal.string(str(bound)))
    return tree


def _with_register(tree, register):
    conditions = _conditions(tree)
    if any(_is_register(c) for c in conditions):
        tree = tree.copy()
        next(c for c in _conditions(tree) if _is_register(c)).expression.replace(
            exp.Literal.number(register)
        )
        return tree
    return _with_conditions(
        tree, conditions + [sqlglot.condition(f"r.register = {register}", dialect="sqlite")]
    )


def wrong_filter(fill, rng):
    """One date edit to another period of the same kind; one register edit
    (a register added to an all-registers question, or changed to another)."""
    tree = _parse(fill.sql())
    other_periods = [p for p in templates.periods(fill.period.kind) if p != fill.period]
    rng.shuffle(other_periods)
    other_registers = [r for r in db.REGISTERS if r != fill.register]
    rng.shuffle(other_registers)
    return [
        [_write(_with_period(tree, p)) for p in other_periods],
        [_write(_with_register(tree, r)) for r in other_registers],
    ]
