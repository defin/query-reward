"""Candidate queries: the Claude API call, saving a recording, and replay."""

import json
import os
import re
from pathlib import Path

from . import db

MODEL = "claude-haiku-5-5"
# The model's temperature cannot be set: the SDK has no temperature parameter,
# and the API rejects every value but 1.0 as deprecated for this model. None
# is saved with the recording to say it was not set.
TEMPERATURE = None
MAX_TOKENS = 1024
N = 8
API_KEY_VARIABLE = "QUERY_REWARD_API_KEY"
RECORDING_PATH = Path("data") / "candidates.jsonl"

PROMPT = f"""You write one SQLite query that answers a question about the sales of a cash register.

The database schema:
{db.SCHEMA}
One row of receipts is one sale rung up. One row of sales is one line on a receipt. One row of categories is one category key on the register.

Prices are in whole cents, and results stay in cents. An hour is an integer from 0 to 23.

Return only groups that have data. Do not add rows for groups with nothing in them, such as hours with no sales.

Answer with one SQLite SELECT statement and nothing else."""


class NoCandidates(Exception):
    """The recording has no candidates for a question."""


# A fenced code block: a line opening with three backticks (and any language
# name), the text, and the closing three backticks.
_FENCED_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def unwrap(response):
    """The candidate query in a response. If the response contains exactly one
    fenced code block, the text inside it, whatever surrounds it; with no fence
    or more than one, the response as is."""
    blocks = _FENCED_BLOCK.findall(response)
    return blocks[0].strip() if len(blocks) == 1 else response


def _client():
    """The API client, with the key passed explicitly; never ANTHROPIC_API_KEY."""
    key = os.environ.get(API_KEY_VARIABLE)
    if not key:
        raise SystemExit(f"{API_KEY_VARIABLE} is not set; live generation needs it")
    import anthropic

    return anthropic.Anthropic(api_key=key)


def _ask(client, question, effort=None, system=PROMPT):
    """One response; effort (low, medium, high, xhigh, max) is sent only when given."""
    extra = {"output_config": {"effort": effort}} if effort is not None else {}
    message = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": question}],
        **extra,
    )
    return "".join(block.text for block in message.content if block.type == "text").strip()


REPHRASE_PROMPT = """Rephrase the question you are given the way a person would ask it in conversation. Keep every fact in it: the measure, the day or month, the register if there is one, and the ordering by hour where the question asks for it. You may drop hints in brackets and the words "in cents".

Answer with the rephrased question and nothing else."""
REPHRASED_PATH = Path("data") / "rephrased_questions.jsonl"

HOURLY_RULE = (
    'Leave out the range of hours (such as "0 to 23"), but keep the request for the result in order of hour.'
)
HOURLY_REPHRASE_PROMPT = REPHRASE_PROMPT.replace(
    "\n\nAnswer with", f" {HOURLY_RULE}\n\nAnswer with"
)


def rephrase_again(templates, path=REPHRASED_PATH):
    """Rephrase again, in place, the rows of the given templates, with the
    hourly rule added to the rephrasing prompt; the rule is saved with each."""
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    client = _client()
    redone = []
    for row in rows:
        if row["template"] in templates:
            row["rephrased"] = _ask(client, row["question"], system=HOURLY_REPHRASE_PROMPT)
            row["rule"] = HOURLY_RULE
            redone.append(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return redone


TODAY = "2025-09-01"
RELATIVE_REPHRASE_PROMPT = """Rephrase the question you are given the way a person would ask it in conversation. The message gives the question and the words to use for its date. Use exactly those words for the date, and mention no year anywhere. Keep every other fact: the measure, the register if there is one, and the ordering by hour where the question asks for it. You may drop hints in brackets and the words "in cents".

Answer with the rephrased question and nothing else."""
RELATIVE_REPHRASED_PATH = Path("data") / "rephrased_relative_questions.jsonl"


def rephrase_relative(entries, path=RELATIVE_REPHRASED_PATH):
    """Rewrite every (template, question, date words, date) with the given date
    words and no year, and save them side by side, one row a question."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} already exists; move it aside to rephrase again")
    client = _client()
    rows = []
    for number, (template, question, words, resolves_to) in enumerate(entries, start=1):
        message = f"Question: {question}\nWords for the date: {words}"
        rows.append(
            {
                "template": template,
                "question": question,
                "today": TODAY,
                "date_words": words,
                "resolves_to": resolves_to,
                "rephrased": _ask(client, message, system=RELATIVE_REPHRASE_PROMPT),
                "model": MODEL,
                "temperature": TEMPERATURE,
                "effort": None,
            }
        )
        print(f"{number}/{len(entries)} rephrased", flush=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    return rows


def rephrase(questions, path=REPHRASED_PATH):
    """Rephrase every (template, question) once and save the original and the
    rephrasing side by side, one row a question."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} already exists; move it aside to rephrase again")
    client = _client()
    rows = []
    for number, (template, question) in enumerate(questions, start=1):
        rows.append(
            {
                "template": template,
                "question": question,
                "rephrased": _ask(client, question, system=REPHRASE_PROMPT),
                "model": MODEL,
                "temperature": TEMPERATURE,
                "effort": None,
            }
        )
        print(f"{number}/{len(questions)} rephrased", flush=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    return rows


def generate(question, n=N):
    """n candidates for the question, from the API, unwrapped."""
    client = _client()
    return [unwrap(_ask(client, question)) for _ in range(n)]


def record(questions, path=RECORDING_PATH, effort=None, asked=None):
    """Generate N candidates for every question and save them, one row a question.
    The recording keeps each response as returned; unwrap() is applied on replay.
    effort is saved with every row; None means it was not set. asked maps a
    question to the wording actually sent; such rows keep the original question,
    so they map to its correct query, and save the wording as "asked"."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} already exists; move it aside to record again")
    client = _client()
    rows = []
    for number, (template, question) in enumerate(questions, start=1):
        sent = asked[question] if asked else question
        candidates = [_ask(client, sent, effort) for _ in range(N)]
        row = {"template": template, "question": question}
        if asked:
            row["asked"] = sent
        row.update(
            {
                "model": MODEL,
                "temperature": TEMPERATURE,
                "effort": effort,
                "candidates": candidates,
            }
        )
        rows.append(row)
        print(f"{number}/{len(questions)} recorded", flush=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    return rows


def _recording(path=RECORDING_PATH):
    with Path(path).open(encoding="utf-8") as f:
        return {row["question"]: row for row in map(json.loads, f)}


def replay(question, n=N, path=RECORDING_PATH):
    """The first n recorded candidates for the question, unwrapped; no API call."""
    row = _recording(path).get(question)
    if row is None:
        raise NoCandidates(f"no recorded candidates for: {question} (generate them live with --live)")
    return [unwrap(response) for response in row["candidates"][:n]]


def asked(question, path=RECORDING_PATH):
    """The wording the recording at path sent for the question: its "asked",
    or the question itself."""
    row = _recording(path).get(question)
    return row.get("asked", question) if row else question


def get(question, n=N, live=False, path=RECORDING_PATH, wording=None):
    """n candidates: replayed from the recording at path, or generated live
    for wording (the question itself if not given)."""
    return generate(wording or question, n) if live else replay(question, n, path)
