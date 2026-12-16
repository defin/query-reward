import random
import sqlite3
import time
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

DB_PATH = Path("data") / "register.sqlite"
SEED = 2025

FIRST_DAY = date(2025, 1, 1)
LAST_DAY = date(2025, 8, 31)
OPEN_SECOND = 6 * 3600  # 06:00:00
CLOSE_SECOND = 22 * 3600  # 22:00:00, exclusive

REGISTERS = (1, 2, 3)
CLERKS = (1, 2, 3)
CATEGORIES = ((1, "Snacks"), (2, "Drinks"), (3, "Automotive"))
PRICE_CENTS = {1: (99, 399), 2: (99, 299), 3: (499, 2999)}  # inclusive, per unit

RECEIPTS_PER_DAY = (20, 40)  # inclusive
LINES_PER_RECEIPT = (1, 3)  # inclusive
UNITS_PER_LINE = (1, 3)  # inclusive

SCHEMA = """
CREATE TABLE receipts (
    receipt_id INTEGER PRIMARY KEY,
    sold_at TEXT NOT NULL,
    register INTEGER NOT NULL,
    clerk INTEGER NOT NULL
);
CREATE TABLE sales (
    receipt_id INTEGER NOT NULL,
    category_id INTEGER NOT NULL,
    price INTEGER NOT NULL,
    units INTEGER NOT NULL
);
CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    category TEXT NOT NULL
);
"""


def build(path=DB_PATH):
    """Rebuild the database at path from the fixed seed; return (receipts, sales lines)."""
    rng = random.Random(SEED)
    receipts = []
    sales = []

    day = FIRST_DAY
    while day <= LAST_DAY:
        count = rng.randint(*RECEIPTS_PER_DAY)
        seconds = sorted(rng.randrange(OPEN_SECOND, CLOSE_SECOND) for _ in range(count))
        midnight = datetime(day.year, day.month, day.day)
        for second in seconds:
            receipt_id = len(receipts) + 1
            sold_at = (midnight + timedelta(seconds=second)).strftime("%Y-%m-%d %H:%M:%S")
            receipts.append((receipt_id, sold_at, rng.choice(REGISTERS), rng.choice(CLERKS)))
            for _ in range(rng.randint(*LINES_PER_RECEIPT)):
                category_id = rng.choice(CATEGORIES)[0]
                price = rng.randint(*PRICE_CENTS[category_id])
                units = rng.randint(*UNITS_PER_LINE)
                sales.append((receipt_id, category_id, price, units))
        day += timedelta(days=1)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    try:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO categories VALUES (?, ?)", CATEGORIES)
        con.executemany("INSERT INTO receipts VALUES (?, ?, ?, ?)", receipts)
        con.executemany("INSERT INTO sales VALUES (?, ?, ?, ?)", sales)
        con.commit()
    finally:
        con.close()
    return len(receipts), len(sales)


QUERY_SECONDS = 30
# SQLITE_RECURSIVE is the action a recursive CTE (WITH RECURSIVE) asks for;
# it reads only, and without it such a SELECT fails with "not authorized".
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


class QueryFailed(Exception):
    """A query raised an error, was refused, or ran past the time limit."""


def connect_read_only(path=DB_PATH):
    """Open the database read-only; anything but a SELECT is refused."""
    con = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    con.set_authorizer(
        lambda action, *_: sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY
    )
    return con


def run_query(con, sql, seconds=QUERY_SECONDS):
    """Run one SELECT; return (number of columns, rows)."""
    deadline = time.monotonic() + seconds
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
    try:
        cursor = con.execute(sql)
        rows = cursor.fetchall()
    except sqlite3.Error as error:
        raise QueryFailed(str(error)) from error
    finally:
        con.set_progress_handler(None, 0)
    return len(cursor.description), rows


def _rounded(row):
    return tuple(
        round(value, 2) if isinstance(value, (int, float)) and not isinstance(value, bool) else value
        for value in row
    )


def same_result(a, b, ordered):
    """Same number of columns and same rows, matched by position, numbers to two decimals.
    Row order counts only when ordered is true."""
    (a_columns, a_rows), (b_columns, b_rows) = a, b
    if a_columns != b_columns:
        return False
    a_rows = [_rounded(row) for row in a_rows]
    b_rows = [_rounded(row) for row in b_rows]
    if ordered:
        return a_rows == b_rows
    return Counter(a_rows) == Counter(b_rows)
