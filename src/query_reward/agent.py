"""The five agent steps."""

import json
import os

from . import candidates, db, scorer

ANSWER_PROMPT = "Answer the question in a short sentence or two, using the rows that a SQL query returned for it."


def _answer(question, rows):
    """Step 5: a short answer in words from the question and the returned rows."""
    client = candidates._client()
    message = client.messages.create(
        model=candidates.MODEL,
        max_tokens=candidates.MAX_TOKENS,
        system=ANSWER_PROMPT,
        messages=[{"role": "user", "content": f"Question: {question}\n\nRows: {json.dumps(rows)}"}],
    )
    return "".join(block.text for block in message.content if block.type == "text").strip()


def select_and_run(
    question, n=candidates.N, live=False, the_scorer=None, recording=candidates.RECORDING_PATH, wording=None
):
    """Steps 1 to 4: every candidate with its score, the selected SQL, and its
    result (number of columns and rows) or the reason it failed. wording is the
    question as asked, if it differs; candidates are generated for it and scored
    with it."""
    asked = wording or question
    found = candidates.get(question, n, live, recording, asked)  # 1. get N candidates
    the_scorer = the_scorer or scorer.load()
    scores = [round(the_scorer.score(asked, sql), 4) for sql in found]  # 2. score each
    # 3. select the highest; on equal reported scores, the one generated first
    selected = max(range(len(found)), key=lambda i: (scores[i], -i))
    result = {
        "question": question,
        "candidates": [{"sql": sql, "score": score} for sql, score in zip(found, scores)],
        "selected": selected,
        "sql": found[selected],
        "columns": None,
        "rows": None,
        "error": None,
        "answer": None,
        "note": None,
    }

    con = db.connect_read_only()  # 4. run the selected query
    try:
        result["columns"], result["rows"] = db.run_query(con, found[selected])
    except db.QueryFailed as error:
        result["error"] = f"the selected query failed: {error}"
    finally:
        con.close()
    return result


def ask(question, n=candidates.N, live=False, the_scorer=None):
    """Return the selected SQL, every candidate with its score, the rows, and
    the answer in words, or the reason there is none."""
    result = select_and_run(question, n, live, the_scorer)
    if result["error"]:
        return result
    if not os.environ.get(candidates.API_KEY_VARIABLE):
        result["note"] = f"the answer in words needs {candidates.API_KEY_VARIABLE}"
        return result
    result["answer"] = _answer(question, result["rows"])  # 5. answer in words
    return result
