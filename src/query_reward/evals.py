"""The evaluation: the brief's three results and two reference numbers."""

import argparse
import random
from collections import Counter
from pathlib import Path

import sqlglot

from . import agent, candidates, cli, db, scorer

EVAL_SEED = 2025
QUESTIONS = 50


def _ordered(sql):
    return sqlglot.parse_one(sql, read="sqlite").args.get("order") is not None


def _is_correct(con, sql, good, ordered):
    """The query runs and its rows equal the correct query's under the dataset rule."""
    try:
        got = db.run_query(con, sql)
    except db.QueryFailed:
        return False
    return db.same_result(good, got, ordered)


def evaluate(questions=QUESTIONS, n=candidates.N, live=False, recording=candidates.RECORDING_PATH, weights=None):
    """Evaluate the held-out questions chosen with the fixed seed (all of them
    if there are fewer), replaying candidates from recording, with the shipped
    weights or those in the weights directory. Returns pair counts per failure
    type and one record per question."""
    if not db.DB_PATH.exists():
        db.build()
    if weights is not None and not Path(weights).exists():
        raise SystemExit(f"{weights} does not exist")
    the_scorer = scorer.Scorer(weights) if weights is not None else scorer.load()
    examples = cli.held_out_examples()
    chosen = sorted(random.Random(EVAL_SEED).sample(range(len(examples)), min(questions, len(examples))))

    pairs, wins, records = Counter(), Counter(), []
    con = db.connect_read_only()
    try:
        for index in chosen:
            example = examples[index]
            question = example["question"]
            good = db.run_query(con, example["sql_good"])
            ordered = _ordered(example["sql_good"])

            # A recording made with rephrased questions keeps each one as
            # "asked"; the scorer is given that wording, as the agent is.
            asked = candidates.asked(question, recording)
            good_score = round(the_scorer.score(asked, example["sql_good"]), 4)
            for bad, failure_type in zip(example["sql_bad"], example["sql_bad_types"]):
                pairs[failure_type] += 1
                if good_score > round(the_scorer.score(asked, bad), 4):
                    wins[failure_type] += 1

            result = agent.select_and_run(question, n, live, the_scorer, recording, asked)
            ran = result["error"] is None
            recorded_correct = [
                _is_correct(con, sql, good, ordered) for sql in candidates.replay(question, n, recording)
            ]
            records.append(
                {
                    "template": example["template"],
                    "question": question,
                    "ran": ran,
                    "selected": result["selected"],
                    "selected_correct": ran and db.same_result(good, (result["columns"], result["rows"]), ordered),
                    "recorded_correct": recorded_correct,
                }
            )
    finally:
        con.close()
    return {"pairs": pairs, "wins": wins, "questions": records, "held_out": len(examples), "n": n}


def _share(part, whole):
    return f"{100 * part / whole:.1f}% ({part}/{whole})" if whole else "n/a (0/0)"


def report(result):
    records = result["questions"]
    pairs, wins = result["pairs"], result["wins"]
    print(f"evaluated questions: {len(records)} of {result['held_out']} held-out (seed {EVAL_SEED}), "
          f"{result['n']} candidates each")
    print(f"scorer accuracy: {_share(sum(wins.values()), sum(pairs.values()))} of pairs")
    for name, _ in cli.FAILURE_TYPES:
        print(f"  {name:<18} {_share(wins[name], pairs[name])}")
    ran = sum(r["ran"] for r in records)
    print(f"execution: {ran} ran, {len(records) - ran} failed")
    print(f"end-to-end accuracy: {_share(sum(r['selected_correct'] for r in records), len(records))}")
    print(f"first-candidate accuracy: {_share(sum(r['recorded_correct'][0] for r in records), len(records))}")
    print(f"any-of-{result['n']} accuracy: {_share(sum(any(r['recorded_correct']) for r in records), len(records))}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run_evals.py")
    parser.add_argument("--n", type=int, default=QUESTIONS, help="number of held-out questions to evaluate")
    parser.add_argument("--live", action="store_true", help="generate candidates live instead of replaying")
    parser.add_argument("--recording", type=Path, default=candidates.RECORDING_PATH,
                        help=f"the recorded candidates to replay (default {candidates.RECORDING_PATH})")
    parser.add_argument("--weights", type=Path, default=None,
                        help=f"a weights directory to score with (default the shipped weights, {scorer.WEIGHTS_DIR})")
    args = parser.parse_args(argv)
    report(evaluate(args.n, live=args.live, recording=args.recording, weights=args.weights))
