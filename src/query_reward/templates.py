import random
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import product

from . import db

SEED = 2025
FILLS_PER_TEMPLATE = 6

_JOIN_SALES = "FROM receipts AS r JOIN sales AS s ON s.receipt_id = r.receipt_id"
_JOIN_CATEGORIES = f"{_JOIN_SALES} JOIN categories AS c ON c.category_id = s.category_id"
_HOUR = "CAST(STRFTIME('%H', r.sold_at) AS INTEGER)"

# measure: (question, correct query). {when} and {register} are filled in the
# question, {filter} in the query.
MEASURES = {
    1: (
        "How many units were sold in each category {when}{register}?",
        f"SELECT c.category, SUM(s.units) AS units {_JOIN_CATEGORIES} WHERE {{filter}} GROUP BY c.category",
    ),
    2: (
        "What was the revenue in each category, in cents, {when}{register}?",
        f"SELECT c.category, SUM(s.price * s.units) AS revenue {_JOIN_CATEGORIES} WHERE {{filter}} GROUP BY c.category",
    ),
    3: (
        "How many sales did each clerk ring up {when}{register}?",
        "SELECT r.clerk, COUNT(*) AS sales FROM receipts AS r WHERE {filter} GROUP BY r.clerk",
    ),
    4: (
        "What was the revenue for each clerk, in cents, {when}{register}?",
        f"SELECT r.clerk, SUM(s.price * s.units) AS revenue {_JOIN_SALES} WHERE {{filter}} GROUP BY r.clerk",
    ),
    5: (
        "How many sales were there in each hour of the day (0 to 23) {when}{register}, in order of hour?",
        f"SELECT {_HOUR} AS hour, COUNT(*) AS sales FROM receipts AS r WHERE {{filter}} GROUP BY {_HOUR} ORDER BY hour",
    ),
    6: (
        "What was the revenue, in cents, in each hour of the day (0 to 23) {when}{register}, in order of hour?",
        f"SELECT {_HOUR} AS hour, SUM(s.price * s.units) AS revenue {_JOIN_SALES} WHERE {{filter}} GROUP BY {_HOUR} ORDER BY hour",
    ),
    7: (
        "How many customers (receipts) were there {when}{register}?",
        "SELECT COUNT(*) AS customers FROM receipts AS r WHERE {filter}",
    ),
    8: (
        "What were gross sales, in cents, {when}{register}?",
        f"SELECT SUM(s.price * s.units) AS gross_sales {_JOIN_SALES} WHERE {{filter}}",
    ),
    9: (
        "What was the average sale per customer, in cents, {when}{register}?",
        f"SELECT SUM(s.price * s.units) * 1.0 / COUNT(DISTINCT r.receipt_id) AS average_sale {_JOIN_SALES} WHERE {{filter}}",
    ),
}


@dataclass(frozen=True)
class Period:
    kind: str  # "day" or "month"
    start: date
    end: date  # exclusive

    def words(self):
        if self.kind == "day":
            return f"on {self.start.day} {self.start:%B %Y}"
        return f"in {self.start:%B %Y}"

    def relative_words(self, today):
        """The period as a person would say it on the given today, with no year:
        the day before today is "yesterday", the month before today's is "last
        month"; any other day is month and day, any other month its name."""
        if self.kind == "day":
            return "yesterday" if self.start == today - timedelta(days=1) else f"{self.start:%B} {self.start.day}"
        last_month = (today.replace(day=1) - timedelta(days=1)).replace(day=1)
        return "last month" if self.start == last_month else f"{self.start:%B}"

    def resolves_to(self):
        return f"{self.start:%Y-%m-%d}" if self.kind == "day" else f"{self.start:%Y-%m}"


@dataclass(frozen=True)
class Template:
    number: int
    measure: int
    period: str  # "day" or "month"
    scope: str  # "all" or "one"


@dataclass(frozen=True)
class Fill:
    template: Template
    period: Period
    register: int | None

    def question(self):
        question, _ = MEASURES[self.template.measure]
        register = f" on register {self.register}" if self.register is not None else ""
        return question.format(when=self.period.words(), register=register)

    def sql(self):
        _, query = MEASURES[self.template.measure]
        condition = f"r.sold_at >= '{self.period.start}' AND r.sold_at < '{self.period.end}'"
        if self.register is not None:
            condition += f" AND r.register = {self.register}"
        return query.format(filter=condition)


TEMPLATES = [
    Template(number, measure, period, scope)
    for number, (measure, period, scope) in enumerate(
        product(MEASURES, ("day", "month"), ("all", "one")), start=1
    )
]


def periods(kind):
    """Every day or every month in the data, in order."""
    result = []
    start = db.FIRST_DAY
    while start <= db.LAST_DAY:
        if kind == "day":
            end = start + timedelta(days=1)
        else:
            end = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
        result.append(Period(kind, start, end))
        start = end
    return result


def fills():
    """Six fills of every template, drawn from the fixed seed."""
    rng = random.Random(SEED)
    result = []
    for template in TEMPLATES:
        for period in rng.sample(periods(template.period), FILLS_PER_TEMPLATE):
            register = rng.choice(db.REGISTERS) if template.scope == "one" else None
            result.append(Fill(template, period, register))
    return result
