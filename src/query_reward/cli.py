import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import sqlglot

from . import agent, candidates, db, mutations, scorer, templates
from . import pairs as pairing

DATASET_PATH = Path("data") / "dataset.jsonl"
SPLIT_PATH = Path("data") / "split.json"
MIN_EXAMPLES = 200
HELD_OUT_TEMPLATES = 9

EPOCHS = 6
PAIRS_PER_BATCH = 16
LEARNING_RATE = 2e-5
TRAIN_SEED = 2025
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
    train_command = commands.add_parser(
        "train",
        help="fine-tune the scorer from distilbert-base-uncased, as the published weights were: on "
             f"{pairing.FIT_PAIRS_PATH} (template-style and generator-style pairs), validating on "
             f"{pairing.VALIDATION_PAIRS_PATH} after every epoch and keeping the best epoch; then write the "
             "held-out pairs' scores. With --dataset-pairs, train the first scorer's way instead.",
    )
    train_command.add_argument("--epochs", type=int, default=EPOCHS)
    train_command.add_argument("--weights-dir", type=Path, default=scorer.WEIGHTS_DIR)
    train_command.add_argument("--scores-path", type=Path, default=scorer.PUBLISHED_SCORES_PATH)
    train_command.add_argument("--pairs", type=Path, default=pairing.FIT_PAIRS_PATH,
                               help=f"the pairs to fit on (default {pairing.FIT_PAIRS_PATH})")
    train_command.add_argument("--validation-pairs", type=Path, default=pairing.VALIDATION_PAIRS_PATH,
                               help=f"the pairs to validate on after every epoch (default {pairing.VALIDATION_PAIRS_PATH})")
    train_command.add_argument("--dataset-pairs", action="store_true",
                               help="the first scorer's way (release weights-1): train only on the dataset's pairs "
                                    "from the training templates, with no validation, keeping the last epoch")
    pairs_command = commands.add_parser(
        "pairs",
        help="build the pair files: choose the validation templates and build the fitting and validation pairs "
             "(or, with --held-out, the held-out generator-style pairs). The output can vary with machine load: "
             "every candidate and edit is run, and one that passes the 30-second limit on a quiet machine can "
             "miss it on a busy one. Training and score-pairs read the committed files and never rebuild them; "
             "this refuses to overwrite them.",
    )
    pairs_command.add_argument("--recording", type=Path, default=None,
                               help=f"the recorded candidates (default {pairing.TRAIN_RECORDING_PATH}, "
                                    f"or {candidates.RECORDING_PATH} with --held-out)")
    pairs_command.add_argument("--held-out", action="store_true",
                               help=f"build only the held-out questions' generator-style pairs, {pairing.HELD_OUT_PAIRS_PATH}")
    score_pairs_command = commands.add_parser(
        "score-pairs", help="scorer accuracy on the held-out questions' template-style pairs (from the dataset) "
                            "and generator-style pairs (from the committed pairs file)"
    )
    score_pairs_command.add_argument("--pairs", type=Path, default=pairing.HELD_OUT_PAIRS_PATH,
                                     help=f"the held-out generator-style pairs (default {pairing.HELD_OUT_PAIRS_PATH})")
    score_pairs_command.add_argument("--weights", type=Path, default=None,
                                     help=f"the weights to score with (default the shipped ones, {scorer.WEIGHTS_DIR})")
    record_command = commands.add_parser(
        "record", help="generate and save eight candidates for every held-out question (live API calls)"
    )
    record_command.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default=None,
                                help="the model's effort; not set by default")
    record_command.add_argument("--output", type=Path, default=candidates.RECORDING_PATH,
                                help=f"where to save the recording (default {candidates.RECORDING_PATH})")
    record_command.add_argument("--questions", type=Path, default=None,
                                help="a rephrased-questions file; each question is asked in its rephrased wording")
    record_command.add_argument("--split", choices=["held-out", "train"], default="held-out",
                                help="record for the held-out questions (default) or the training questions")
    rephrase_command = commands.add_parser(
        "rephrase", help="rephrase every held-out question once, conversationally (live API calls)"
    )
    rephrase_command.add_argument("--output", type=Path, default=candidates.REPHRASED_PATH,
                                  help=f"where to save the pairs (default {candidates.REPHRASED_PATH})")
    rephrase_command.add_argument("--redo-hourly", action="store_true",
                                  help="rephrase the hourly questions in --output again, in place, with the hourly rule")
    ask_command = commands.add_parser("ask", help="answer one question: candidates, scores, selected SQL, answer")
    ask_command.add_argument("question")
    ask_command.add_argument("--n", type=int, default=candidates.N, help="number of candidates (default 8)")
    ask_command.add_argument("--live", action="store_true", help="generate candidates live instead of replaying")
    eval_command = commands.add_parser("eval", help="the evaluation, as python run_evals.py")
    eval_command.add_argument("--n", type=int, default=50, help="number of held-out questions to evaluate")
    eval_command.add_argument("--live", action="store_true", help="generate candidates live instead of replaying")
    args = parser.parse_args(argv)

    if args.command == "build-db":
        receipts, lines = db.build()
        print(f"{db.DB_PATH}: {receipts} receipts, {lines} sales lines")
    elif args.command == "make-dataset":
        make_dataset()
    elif args.command == "train" and args.dataset_pairs:
        train(args.epochs, args.weights_dir, args.scores_path)
    elif args.command == "train":
        train_on_pairs(args.epochs, args.weights_dir, args.scores_path, args.pairs, args.validation_pairs)
    elif args.command == "pairs" and args.held_out:
        build_held_out_pairs(args.recording or candidates.RECORDING_PATH)
    elif args.command == "pairs":
        build_pairs(args.recording or pairing.TRAIN_RECORDING_PATH)
    elif args.command == "score-pairs":
        score_pairs(args.pairs, args.weights)
    elif args.command == "record":
        record(args.output, args.effort, args.questions, args.split)
    elif args.command == "rephrase" and args.redo_hourly:
        hourly = {t.number for t in templates.TEMPLATES if t.measure in (5, 6)}
        redone = candidates.rephrase_again(hourly, args.output)
        print(f"rephrased {len(redone)} hourly questions again in {args.output}")
        with_range = [r for r in redone if re.search(r"\b23\b", r["rephrased"])]
        without_order = [r for r in redone if "order" not in r["rephrased"].lower()]
        print(f"check: {len(with_range)} still give the hour range; {len(without_order)} do not say order")
    elif args.command == "rephrase":
        rows = candidates.rephrase([(e["template"], e["question"]) for e in held_out_examples()], args.output)
        print(f"wrote {len(rows)} rephrased questions to {args.output}")
    elif args.command == "ask":
        ask(args.question, args.n, args.live)
    elif args.command == "eval":
        from . import evals  # evals imports this module

        evals.report(evals.evaluate(args.n, live=args.live))


def ask(question, n, live):
    try:
        result = agent.ask(question, n, live)
    except candidates.NoCandidates as missing:
        raise SystemExit(str(missing))
    print(f"question: {question}")
    print("candidates (score, query):")
    for number, candidate in enumerate(result["candidates"], start=1):
        print(f"  {number}  {candidate['score']:.4f}  {' '.join(candidate['sql'].split())}")
    print(f"selected: candidate {result['selected'] + 1}")
    print(result["sql"])
    if result["error"]:
        print(result["error"])
        return
    print(f"rows: {json.dumps(result['rows'])}")
    print(f"answer: {result['answer']}" if result["answer"] else f"note: {result['note']}")


def held_out_examples():
    """The examples of the held-out templates, found by their template field."""
    held_out = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8")))
    with DATASET_PATH.open(encoding="utf-8") as f:
        return [e for e in map(json.loads, f) if e["template"] in held_out]


def training_examples():
    """The examples of the training templates: every template not held out."""
    held_out = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8")))
    with DATASET_PATH.open(encoding="utf-8") as f:
        return [e for e in map(json.loads, f) if e["template"] not in held_out]


def record(path=candidates.RECORDING_PATH, effort=None, questions=None, split="held-out"):
    """Record the candidates, then count those that, with their question,
    are longer than the scorer's input and would be cut."""
    asked = None
    if questions:
        with Path(questions).open(encoding="utf-8") as f:
            asked = {row["question"]: row["rephrased"] for row in map(json.loads, f)}
    examples = training_examples() if split == "train" else held_out_examples()
    rows = candidates.record([(e["template"], e["question"]) for e in examples], path, effort, asked)
    print(f"wrote {sum(len(r['candidates']) for r in rows)} candidates for {len(rows)} questions "
          f"to {path} ({candidates.MODEL}, temperature {candidates.TEMPERATURE}, effort {effort})")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(scorer.WEIGHTS_DIR)
    lengths = [
        (len(tokenizer(r.get("asked", r["question"]), scorer.canonical(c))["input_ids"]), r.get("asked", r["question"]))
        for r in rows
        for c in r["candidates"]
    ]
    over = [(n, q) for n, q in lengths if n > scorer.MAX_TOKENS]
    print(f"candidates longer than {scorer.MAX_TOKENS} tokens with their question: {len(over)} of {len(lengths)}; "
          f"longest {max(n for n, _ in lengths)}")
    for n, q in over:
        print(f"  {n} tokens: {q}")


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
                    "template": fill.template.number,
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

    held_out = _split(examples)
    test = [e for e in examples if e["template"] in held_out]
    test_types = Counter(name for e in test for name in e["sql_bad_types"])
    print(f"held-out templates: {held_out}")
    print(f"{'test set':<18} {'queries':>7}")
    for name, _ in FAILURE_TYPES:
        print(f"{name:<18} {test_types[name]:>7}")
    print(f"{'examples':<18} {len(test):>7}")

    with SPLIT_PATH.open("w", encoding="utf-8") as out:
        out.write(json.dumps(held_out) + "\n")
    print(f"wrote {len(held_out)} held-out templates to {SPLIT_PATH}")


def _split(examples):
    """Draw nine templates from the fixed seed, again until every failure
    type appears among their examples' wrong queries."""
    wanted = {name for name, _ in FAILURE_TYPES}
    types_by_template = {}
    for example in examples:
        types_by_template.setdefault(example["template"], set()).update(example["sql_bad_types"])
    if not wanted <= set().union(*types_by_template.values()):
        raise SystemExit("a failure type is missing from the whole dataset, so no split can hold it")

    rng = random.Random(templates.SEED)
    numbers = [template.number for template in templates.TEMPLATES]
    while True:
        held_out = sorted(rng.sample(numbers, HELD_OUT_TEMPLATES))
        if wanted <= set().union(*(types_by_template.get(n, set()) for n in held_out)):
            return held_out


def train(epochs=EPOCHS, weights_dir=scorer.WEIGHTS_DIR, scores_path=scorer.PUBLISHED_SCORES_PATH):
    """Fine-tune DistilBERT on pairs from the training templates, save the
    weights, and write the held-out pairs' scores from the saved weights."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(TRAIN_SEED)
    rng = random.Random(TRAIN_SEED)

    held_out = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8")))
    with DATASET_PATH.open(encoding="utf-8") as f:
        examples = [json.loads(line) for line in f]
    pairs = [
        (e["question"], scorer.canonical(e["sql_good"]), scorer.canonical(bad))
        for e in examples
        if e["template"] not in held_out
        for bad in e["sql_bad"]
    ]
    batches = (len(pairs) + PAIRS_PER_BATCH - 1) // PAIRS_PER_BATCH
    print(f"{len(pairs)} training pairs, {batches} batches an epoch, {epochs} epochs, "
          f"{torch.get_num_threads()} threads")

    tokenizer = AutoTokenizer.from_pretrained(scorer.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(scorer.BASE_MODEL, num_labels=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        rng.shuffle(pairs)
        total = 0.0
        for number, i in enumerate(range(0, len(pairs), PAIRS_PER_BATCH), start=1):
            batch = pairs[i : i + PAIRS_PER_BATCH]
            inputs = tokenizer(
                [question for question, _, _ in batch] * 2,
                [good for _, good, _ in batch] + [bad for _, _, bad in batch],
                truncation=True,
                max_length=scorer.MAX_TOKENS,
                padding=True,
                return_tensors="pt",
            )
            scores = model(**inputs).logits[:, 0]
            loss = -torch.nn.functional.logsigmoid(scores[: len(batch)] - scores[len(batch) :]).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item() * len(batch)
            if number % 10 == 0 or number == batches:
                print(f"epoch {epoch} batch {number}/{batches}: loss {loss.item():.4f}, "
                      f"{time.monotonic() - start:.0f}s", flush=True)
        print(f"epoch {epoch}: mean loss {total / len(pairs):.4f}", flush=True)

    model.save_pretrained(weights_dir)
    tokenizer.save_pretrained(weights_dir)
    print(f"saved weights to {weights_dir}")

    trained = scorer.Scorer(weights_dir)
    with Path(scores_path).open("w", encoding="utf-8") as out:
        for e in examples:
            if e["template"] not in held_out:
                continue
            row = {
                "template": e["template"],
                "question": e["question"],
                "sql_good": e["sql_good"],
                "score_good": round(trained.score(e["question"], e["sql_good"]), 4),
                "sql_bad": e["sql_bad"],
                "scores_bad": [round(trained.score(e["question"], bad), 4) for bad in e["sql_bad"]],
            }
            out.write(json.dumps(row) + "\n")
    print(f"wrote held-out scores to {scores_path}, {time.monotonic() - start:.0f}s in all")


def build_pairs(recording):
    """Choose the validation templates, build both styles of pairs from the
    training questions, cap the fitting pairs, and write the pair files."""
    from transformers import AutoTokenizer

    for path in (pairing.VALIDATION_PATH, pairing.FIT_PAIRS_PATH, pairing.VALIDATION_PAIRS_PATH):
        if path.exists():
            raise SystemExit(f"{path} already exists; move it aside to build again")
    examples = training_examples()
    validation = pairing.choose_validation({e["template"] for e in examples})
    pairing.VALIDATION_PATH.write_text(json.dumps(validation) + "\n", encoding="utf-8")
    print(f"validation templates: {validation} (written to {pairing.VALIDATION_PATH})")
    fit_examples = [e for e in examples if e["template"] not in validation]
    val_examples = [e for e in examples if e["template"] in validation]

    rng = random.Random(pairing.SEED)
    stats = Counter()
    con = db.connect_read_only()
    try:
        fit = pairing.template_pairs(fit_examples) + pairing.generator_pairs(fit_examples, recording, con, rng, stats)
        val = pairing.template_pairs(val_examples) + pairing.generator_pairs(val_examples, recording, con, rng, stats)
    finally:
        con.close()
    print(f"recorded candidates for the {len(examples)} training questions: {stats['total']}; "
          f"ran {stats['total'] - stats['failed']}, failed {stats['failed']}; match {stats['match']}, "
          f"extra columns only {stats['extra_columns_only']}, other mismatch {stats['other_mismatch']}")

    sampler = random.Random(pairing.SEED)
    capped = pairing.sample(fit, pairing.FIT_QUOTAS, pairing.FIT_TEMPLATE_TOTAL, sampler)
    val_capped = pairing.sample(val, pairing.VALIDATION_QUOTAS, pairing.VALIDATION_TEMPLATE_TOTAL, sampler)
    before, after = pairing.counts(fit), pairing.counts(capped)
    held, held_kept = pairing.counts(val), pairing.counts(val_capped)
    print(f"{'style':<10} {'kind':<22} {'fitting':>8} {'kept':>6} {'validation':>11} {'kept':>6}")
    for key in sorted(set(before) | set(held)):
        print(f"{key[0]:<10} {key[1]:<22} {before[key]:>8} {after[key]:>6} {held[key]:>11} {held_kept[key]:>6}")
    print(f"{'all':<10} {'':<22} {len(fit):>8} {len(capped):>6} {len(val):>11} {len(val_capped):>6}")
    pairing.write(capped, pairing.FIT_PAIRS_PATH)
    pairing.write(val_capped, pairing.VALIDATION_PAIRS_PATH)
    print(f"wrote {pairing.FIT_PAIRS_PATH} and {pairing.VALIDATION_PAIRS_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(scorer.WEIGHTS_DIR)

    def padded_lengths(triples):
        """Batches an epoch, and the mean padded length of a batch, as training shuffles them."""
        triples = list(triples)
        random.Random(TRAIN_SEED).shuffle(triples)
        lengths = [
            max(min(len(tokenizer(q, scorer.canonical(s))["input_ids"]), scorer.MAX_TOKENS)
                for q, g, b in triples[i : i + PAIRS_PER_BATCH] for s in (g, b))
            for i in range(0, len(triples), PAIRS_PER_BATCH)
        ]
        return len(lengths), sum(lengths) / len(lengths)

    new = padded_lengths((p["question"], p["good"], p["bad"]) for p in capped)
    old = padded_lengths((e["question"], e["sql_good"], bad) for e in examples for bad in e["sql_bad"])
    print(f"an epoch: {new[0]} batches, mean padded length {new[1]:.0f} tokens; "
          f"the published run's: {old[0]} batches, {old[1]:.0f} tokens")


def build_held_out_pairs(recording):
    """Build the held-out questions' generator-style pairs from a recording and
    write them to the held-out pairs file."""
    path = pairing.HELD_OUT_PAIRS_PATH
    if path.exists():
        raise SystemExit(f"{path} already exists; move it aside to build again")
    con = db.connect_read_only()
    try:
        held = pairing.generator_pairs(held_out_examples(), recording, con, random.Random(pairing.SEED))
    finally:
        con.close()
    pairing.write(held, path)
    print(f"wrote {len(held)} held-out generator-style pairs from {recording} to {path}")
    for (style, kind), count in sorted(pairing.counts(held).items()):
        print(f"  {style:<10} {kind:<22} {count:>6}")


def score_pairs(pairs_path, weights):
    """Scorer accuracy on the held-out questions' template-style pairs, from
    the dataset, and generator-style pairs, from the committed pairs file."""
    if weights is not None and not Path(weights).exists():
        raise SystemExit(f"{weights} does not exist")
    the_scorer = scorer.Scorer(weights) if weights is not None else scorer.load()
    held = pairing.template_pairs(held_out_examples()) + pairing.read(pairs_path)
    total, wins = pairing.accuracy(held, the_scorer.score)
    print(f"weights {weights or scorer.WEIGHTS_DIR}; held-out pairs; generator style from {pairs_path}")
    pairing.report(total, wins)


def train_on_pairs(epochs, weights_dir, scores_path, fit_path, validation_path):
    """Fine-tune DistilBERT from the base model on a pairs file, validating
    after every epoch, and keep the weights of the epoch with the best overall
    validation accuracy; then write the held-out pairs' scores from them."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(TRAIN_SEED)
    rng = random.Random(TRAIN_SEED)

    fit = [(p["question"], scorer.canonical(p["good"]), scorer.canonical(p["bad"])) for p in pairing.read(fit_path)]
    validation = pairing.read(validation_path)
    batches = (len(fit) + PAIRS_PER_BATCH - 1) // PAIRS_PER_BATCH
    print(f"{len(fit)} training pairs from {fit_path}, {batches} batches an epoch, up to {epochs} epochs, "
          f"{len(validation)} validation pairs, {torch.get_num_threads()} threads")

    tokenizer = AutoTokenizer.from_pretrained(scorer.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(scorer.BASE_MODEL, num_labels=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    def score(question, sql):
        inputs = tokenizer(question, scorer.canonical(sql), truncation=True, max_length=scorer.MAX_TOKENS,
                           return_tensors="pt")
        with torch.no_grad():
            return model(**inputs).logits[0, 0].item()

    best, best_epoch = None, None
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(fit)
        total = 0.0
        for number, i in enumerate(range(0, len(fit), PAIRS_PER_BATCH), start=1):
            batch = fit[i : i + PAIRS_PER_BATCH]
            inputs = tokenizer(
                [question for question, _, _ in batch] * 2,
                [good for _, good, _ in batch] + [bad for _, _, bad in batch],
                truncation=True,
                max_length=scorer.MAX_TOKENS,
                padding=True,
                return_tensors="pt",
            )
            scores = model(**inputs).logits[:, 0]
            loss = -torch.nn.functional.logsigmoid(scores[: len(batch)] - scores[len(batch) :]).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item() * len(batch)
            if number % 10 == 0 or number == batches:
                print(f"epoch {epoch} batch {number}/{batches}: loss {loss.item():.4f}, "
                      f"{time.monotonic() - start:.0f}s", flush=True)
        print(f"epoch {epoch}: mean loss {total / len(fit):.4f}", flush=True)

        model.eval()
        totals, wins = pairing.accuracy(validation, score)
        overall = wins[("all", "all")] / totals[("all", "all")]
        print(f"epoch {epoch}: validation {100 * overall:.1f}% ({wins[('all', 'all')]}/{totals[('all', 'all')]}), "
              f"{time.monotonic() - start:.0f}s", flush=True)
        pairing.report(totals, wins, indent="    ")
        if best is None or overall > best:
            model.save_pretrained(weights_dir)
            tokenizer.save_pretrained(weights_dir)
            best, best_epoch = overall, epoch
            print(f"  best so far: saved epoch {epoch} to {weights_dir}", flush=True)
    print(f"kept epoch {best_epoch}, validation {100 * best:.1f}%")

    held_out = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8")))
    with DATASET_PATH.open(encoding="utf-8") as f:
        examples = [json.loads(line) for line in f]
    trained = scorer.Scorer(weights_dir)
    with Path(scores_path).open("w", encoding="utf-8") as out:
        for e in examples:
            if e["template"] not in held_out:
                continue
            row = {
                "template": e["template"],
                "question": e["question"],
                "sql_good": e["sql_good"],
                "score_good": round(trained.score(e["question"], e["sql_good"]), 4),
                "sql_bad": e["sql_bad"],
                "scores_bad": [round(trained.score(e["question"], bad), 4) for bad in e["sql_bad"]],
            }
            out.write(json.dumps(row) + "\n")
    print(f"wrote held-out scores to {scores_path}, {time.monotonic() - start:.0f}s in all")
