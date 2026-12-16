# query-reward: build spec

Dec 15, 2026 · @Dan

query-reward scores candidate SQL queries for a question about cash-register sales, picks the highest-scoring one, runs it and answers in words. This spec states what to build, in build order. The scorer is a fine-tuned DistilBERT.

## Scope

Four required parts, and nothing beyond them in the first version.

- **Dataset.** 216 examples, each a question, one correct query and a list of wrong queries, with each one's failure type recorded beside it.
- **Scorer.** Gives one score to a question and a query. Trained on pairs of a correct and a wrong query.
- **Agent.** A language model writes N candidate queries, the scorer scores each, the highest is selected and run on the SQLite database. Returns the selected SQL, every candidate's score, and an answer in words.
- **Evaluation.** `python run_evals.py --n 50` prints scorer accuracy, execution pass and fail counts, and end-to-end accuracy with its two reference numbers.

Left out of the first version:

- Baseline models and comparison tables.
- Any filter in front of the scorer, and any fallback to another candidate.
- Rollup tables, and SKU, customer, payment-type or refund data.
- A scorer built on hand-written features.
- Llama or any other local model.
- The bonus items: critique text, critique-then-refine, safety filtering, perplexity scoring, beam search. They are considered only after the required parts work.

The repository, its README and its commit messages do not name the company that set the task.

## Build order

Each step is finished when its check passes. Steps 1 to 3 are built.

| Step | Produces | Check |
| --- | --- | --- |
| 1. Database | A seeded SQLite file, built by a script from a fixed seed | Two builds hold identical rows |
| 2. Dataset | 216 examples in one file, plus printed counts of kept and dropped queries per failure type | Generator exits with an error under 200 examples |
| 3. Split | A file listing the nine held-out templates | Every failure type appears in the test set |
| 4. Scorer | A training script and shipped weights | Scoring twice gives identical scores; shipped weights reproduce the published scores |
| 5. Candidates | Eight recorded candidates for every held-out question | Replay reads the recording and makes no API call |
| 6. Agent | Selected SQL, all scores, answer in words | Selects and runs a query for one question from the recording |
| 7. Evaluation | `run_evals.py` and its five numbers | Two runs with the same `--n` print the same numbers |
| 8. README and release | The repository on GitHub; README with instructions and the evaluation summary; weights attached if they are too large for the repository | A fresh clone reproduces the published numbers |

## Layout

One installable package in a `src/` layout. Every step is a subcommand of one entry point, `python -m query_reward <subcommand>`.

```
query-reward/
  pyproject.toml          metadata, dependencies, entry point
  requirements.txt        pinned versions, generated from pyproject.toml
  README.md
  run_evals.py            shim that calls query_reward.evals.main()
  src/
    query_reward/
      __init__.py
      __main__.py
      cli.py              build-db, make-dataset, train, record, ask, eval
      db.py               schema, seeding, read-only connection, run a query, compare two results
      templates.py        the 36 templates and their fills
      mutations.py        the sqlglot edits, one function per failure type
      scorer.py           canonical form, load weights, score a question and a query
      candidates.py       Claude API call, save, replay
      agent.py            the five agent steps
      evals.py            the three results and two reference numbers
  tests/
  data/                   dataset, split file, recorded candidates, published scores (committed); database (built, not committed)
```

- `run_evals.py` sits at the root only because the brief names the command `python run_evals.py --n 50`.
- Result comparison, the canonical form and the read-only connection each exist in one module and are imported everywhere they are used.

Dependencies are declared in `pyproject.toml`. `requirements.txt` holds the exact versions that produced the published numbers and is generated, not written by hand. Install needs only pip: create a virtual environment, `pip install -r requirements.txt`, then `pip install -e .`. The requirements file points at PyTorch's CPU wheel index.

The dataset, the split file, the recorded candidates and the published scores are text files and are committed. The SQLite database is binary and is not committed. It is built by `python -m query_reward build-db`, which rebuilds it from the fixed seed.

## Database

The database models a cash register, not a grocery store or a point-of-sale system. It has three tables and no SKUs.

| Table | Columns | One row is |
| --- | --- | --- |
| `receipts` | `receipt_id`, `sold_at` (date and time), `register`, `clerk` | One sale rung up |
| `sales` | `receipt_id`, `category_id`, `price` (whole cents), `units` | One line on a receipt |
| `categories` | `category_id`, `category` | One category key on the register |

- Prices are integers in cents, so sums compare exactly.
- A script builds the file from a fixed seed.
- Every connection used for generated or candidate queries is opened read-only, and only `SELECT` statements are run.

### Seeded data

- Date range: eight whole calendar months, 1 January to 31 August 2025. The dates are fixed, not relative to the build date. There are no partial months, and every day in the range has sales.
- Registers: three.
- Clerks: three.
- Categories: three. Snacks, Drinks and Automotive.
- Receipts: about 30 a day across the three registers, varying from 20 to 40 by day, about 7,300 in all. The count varies because with a fixed count every day has the same customer count, and a query for the wrong day returns the right answer.
- Lines per receipt: one to three, so counting lines differs from counting receipts, and the average per line differs from the average per receipt.
- The rule for every size: enough data to exercise the whole model, and no more.

## Dataset

Each example holds a question, `sql_good`, and `sql_bad`, a list of SQL strings as in the brief's format. A second field, `sql_bad_types`, lists the failure type of each wrong query in the same order. A third field, template, holds the number of the template the example came from, so that training and evaluation find the held-out examples by that number and never by a row's position in the file.

### Questions

Questions come from templates with parameters. No model writes them.

- 36 templates with six fills each give 216 examples.
- A template is a measure, a period (day or month) and a scope (all registers or one). Different wordings of one shape count as one template.
- Every template is a report that small Sharp and Casio registers print: the category report, the clerk report, the hourly report, and summary totals (customer count, gross sales, average sale per customer).
- A fill sets the values: which day or month, which register.
- Queries use the three base tables only.

The 36 templates are nine measures, each asked for a day or a month, and for all registers or one register.

| # | Report | Measure | Tables |
| --- | --- | --- | --- |
| 1 | Category | Units sold by category | `receipts`, `sales`, `categories` |
| 2 | Category | Revenue by category | `receipts`, `sales`, `categories` |
| 3 | Clerk | Number of sales by clerk | `receipts` |
| 4 | Clerk | Revenue by clerk | `receipts`, `sales` |
| 5 | Hourly | Number of sales by hour | `receipts` |
| 6 | Hourly | Revenue by hour | `receipts`, `sales` |
| 7 | Summary | Customer count (receipts) | `receipts` |
| 8 | Summary | Gross sales | `receipts`, `sales` |
| 9 | Summary | Average sale per customer | `receipts`, `sales` |

Measures 3, 5 and 7 read `receipts` alone, so their twelve templates have no join and get no misjoined query and no cross join. Only the eight category templates can show lines joined to categories on the receipt id. The wrong aggregation for measures 3, 5 and 7 is counting lines, so their twelve templates carry four failure types: missing filter, wrong filter, wrong aggregation and unsafe.

### Correct queries

The nine correct queries, shown for one fill: March 2025, register 2. They are the answer key, so every wrong query is an edit of one of them and every accuracy figure is measured against them.

- The period is a half-open range on `sold_at`. A day is `>= '2025-03-14' AND < '2025-03-15'`.
- The all-registers form drops `AND r.register = 2`.
- The two hourly questions ask for the result in hour order, and their queries end in ORDER BY hour, so row order is compared for those. The hour is unique in each result, so the order has no ties. The other seven measures are unordered and their row order is not compared. No wrong query is generated for a missing order, since it is not one of the brief's failure patterns.
- `register` and `clerk` are integers. `sold_at` is text in the form `YYYY-MM-DD HH:MM:SS`.
- Each query is already in canonical form: sqlglot writes it back unchanged.

```sql
-- 1. Units sold by category
SELECT c.category, SUM(s.units) AS units FROM receipts AS r JOIN sales AS s ON s.receipt_id = r.receipt_id JOIN categories AS c ON c.category_id = s.category_id WHERE r.sold_at >= '2025-03-01' AND r.sold_at < '2025-04-01' AND r.register = 2 GROUP BY c.category

-- 2. Revenue by category
SELECT c.category, SUM(s.price * s.units) AS revenue FROM receipts AS r JOIN sales AS s ON s.receipt_id = r.receipt_id JOIN categories AS c ON c.category_id = s.category_id WHERE r.sold_at >= '2025-03-01' AND r.sold_at < '2025-04-01' AND r.register = 2 GROUP BY c.category

-- 3. Number of sales by clerk
SELECT r.clerk, COUNT(*) AS sales FROM receipts AS r WHERE r.sold_at >= '2025-03-01' AND r.sold_at < '2025-04-01' AND r.register = 2 GROUP BY r.clerk

-- 4. Revenue by clerk
SELECT r.clerk, SUM(s.price * s.units) AS revenue FROM receipts AS r JOIN sales AS s ON s.receipt_id = r.receipt_id WHERE r.sold_at >= '2025-03-01' AND r.sold_at < '2025-04-01' AND r.register = 2 GROUP BY r.clerk

-- 5. Number of sales by hour
SELECT CAST(STRFTIME('%H', r.sold_at) AS INTEGER) AS hour, COUNT(*) AS sales FROM receipts AS r WHERE r.sold_at >= '2025-03-01' AND r.sold_at < '2025-04-01' AND r.register = 2 GROUP BY CAST(STRFTIME('%H', r.sold_at) AS INTEGER) ORDER BY hour

-- 6. Revenue by hour
SELECT CAST(STRFTIME('%H', r.sold_at) AS INTEGER) AS hour, SUM(s.price * s.units) AS revenue FROM receipts AS r JOIN sales AS s ON s.receipt_id = r.receipt_id WHERE r.sold_at >= '2025-03-01' AND r.sold_at < '2025-04-01' AND r.register = 2 GROUP BY CAST(STRFTIME('%H', r.sold_at) AS INTEGER) ORDER BY hour

-- 7. Customer count
SELECT COUNT(*) AS customers FROM receipts AS r WHERE r.sold_at >= '2025-03-01' AND r.sold_at < '2025-04-01' AND r.register = 2

-- 8. Gross sales
SELECT SUM(s.price * s.units) AS gross_sales FROM receipts AS r JOIN sales AS s ON s.receipt_id = r.receipt_id WHERE r.sold_at >= '2025-03-01' AND r.sold_at < '2025-04-01' AND r.register = 2

-- 9. Average sale per customer
SELECT SUM(s.price * s.units) * 1.0 / COUNT(DISTINCT r.receipt_id) AS average_sale FROM receipts AS r JOIN sales AS s ON s.receipt_id = r.receipt_id WHERE r.sold_at >= '2025-03-01' AND r.sold_at < '2025-04-01' AND r.register = 2
```

The questions, with the period and scope filled the same way:

| # | Question |
| --- | --- |
| 1 | How many units were sold in each category in March 2025 on register 2? |
| 2 | What was the revenue in each category, in cents, in March 2025 on register 2? |
| 3 | How many sales did each clerk ring up in March 2025 on register 2? |
| 4 | What was the revenue for each clerk, in cents, in March 2025 on register 2? |
| 5 | How many sales were there in each hour of the day (0 to 23) in March 2025 on register 2, in order of hour? |
| 6 | What was the revenue, in cents, in each hour of the day (0 to 23) in March 2025 on register 2, in order of hour? |
| 7 | How many customers (receipts) were there in March 2025 on register 2? |
| 8 | What were gross sales, in cents, in March 2025 on register 2? |
| 9 | What was the average sale per customer, in cents, in March 2025 on register 2? |

A day reads "on 14 March 2025". The all-registers form drops "on register 2".

### Wrong queries

Each wrong query differs from the correct one by exactly one of the edits below. The edit is made on the parsed query with sqlglot, from a fixed seed. Every stored query, correct or wrong, is in canonical form: parsing it and writing it back leaves it unchanged. A join with its condition removed is therefore stored as CROSS JOIN, which is what sqlglot writes on a second pass, and not as a comma join.

| Failure type | Edits |
| --- | --- |
| Missing filter | Remove the date range or the register condition |
| Wrong aggregation | Units where revenue was asked, or revenue where units were asked, with the column alias swapped too, so the wrong query is the correct query for the sibling measure (measures 4, 6 and 8 have no sibling and take the alias units); lines counted where receipts were meant, by adding a join to the sales table (the three count measures); average per line in place of average per receipt |
| Unsafe | `SELECT *`: the select list is replaced by \* and GROUP BY and ORDER BY are removed; or a join condition is removed, giving a cross join |
| Misjoined | Lines joined to categories on the receipt id (c.category\_id = s.receipt\_id); receipts joined to lines on the line's category id (s.category\_id = r.receipt\_id) |
| Wrong filter | The date range replaced by another day or month in the data; a register condition added to an all-registers question; the register changed to another register. Each example gets one date edit, to another period of the same kind (a day stays a day, a month stays a month), and one register edit. If the edited query returns the same result as the correct one, another date or register is drawn; if none differs, the edit is dropped |

The first four types are the brief's. Wrong filter is added. A wrong-filter query is the correct query for a different question, so it is valid SQL and wrong only for the question asked. The other types are mostly wrong whatever was asked, and without this one a scorer could ignore the question and still rank them correctly. The README says the type is an addition and gives this reason.

There are two classes, correct and bad. A pair is always one correct query and one bad query. "Unsafe" means a query that could disrupt data, leak data nobody asked for, or create quadratic query patterns. Disrupting data is ruled out by the read-only connection, so the dataset shows the other two.

### Checks at generation

Every query is run on the seeded database when the dataset is generated.

- The correct query must return at least one row, and not a single zero or NULL, or the example is dropped.
- Each wrong query must run within 30 seconds and return a different result from the correct query, or it is dropped. The unsafe type is exempt from the different-result rule.
- Two results are the same when they have the same number of columns and the same rows. Column names are ignored and columns are matched by position. Numbers are compared after rounding to two decimals. Row order is ignored unless the correct query orders its rows.
- The generator prints kept and dropped counts per failure type.
- The generator stops with an error if fewer than 200 examples survive. If that happens, templates are added; the fill count stays at six.

## Split

The split is by template: nine of the 36 templates are held out, so the test set has 54 examples and no template appears on both sides.

- Held-out templates are chosen individually, not as whole report types.
- Every failure type must be present in the test set. If a draw of nine misses one, the nine are drawn again from the same seeded generator until none is missing.
- The choice uses a fixed seed and is written to a file that training and evaluation both read.
- The README states that the accuracy figures rest on nine templates, and that held-out templates have siblings in training with the same measure, so the test measures a new period-and-scope combination of a query shape already seen.

## Scorer

The scorer is DistilBERT, fine-tuned on the question and the query together.

### Architecture

Fine-tuned DistilBERT was chosen over a classifier on a frozen code embedding and a small network on a frozen general embedding. All three are on the brief's list. The reason is in the dataset: a scorer that never reads the question ranks about 80% of held-out pairs correctly, and the rest need a value in the question matched to a value in the query, such as "2 June 2025" against `'2025-06-02'`. A frozen embedding reduces the query to one vector before anything is trained, which loses exact dates and digits. DistilBERT reads the question and the query together and all of its weights are trained on the pairs.

Starting values, changed only on evidence from the per-type accuracy:

- Model: `distilbert-base-uncased`, with one output, which is the score.
- Input: the question and the canonical query as one sequence pair, cut at 256 tokens.
- Loss: pairwise logistic, on the score of the correct query minus the score of the wrong one.
- Three epochs, 16 pairs a batch, learning rate 2e-5, a fixed seed, on the CPU.

Training has no GPU: the work is done on a laptop CPU.

### Interface

- Input: a question and one query. Output: one score.
- The brief's form is provided as well: a function takes a question and two queries and returns A or B, whichever scores higher.
- Training uses a pairwise ranking loss on pairs from the training templates only: the correct query should outscore the wrong one.
- Training is a script, not a notebook, so it can be repeated and run by the tests.

### Repeatable scores

The target: a fresh clone with the shipped weights reproduces the published scores and numbers. To that end:

- The trained weights are about 270 MB, over GitHub's 100 MB file limit, so they ship as a release asset, fetched by a script and checked against a recorded hash.
- The model is in evaluation mode whenever it scores.
- Each query is put into one canonical form before it is scored, in training and in scoring alike: parsed with sqlglot and written back out in the SQLite dialect on one line, which fixes whitespace and keyword case and removes comments. A candidate that does not parse is scored as written, with runs of whitespace collapsed; it is not filtered out.
- Scores are reported to four decimals.
- When two candidates have the same reported score, the one generated first is selected.
- Library versions are pinned.

## Candidates and agent

### Generating candidates

- The generator is the Claude API: Haiku first, and Sonnet if Haiku's SQL is not good enough, judged on the recorded candidates.
- The prompt gives the schema and the question and asks for one SQLite `SELECT`.
- The model name is pinned and saved with every recording.
- The API key is read from the environment variable QUERY\_REWARD\_API\_KEY and passed to the client explicitly. It is never committed, printed or written to a file. The code does not fall back to ANTHROPIC\_API\_KEY, so a key already set in the shell for other work is never spent by this project; with the variable unset, live generation stops with an error that names it.
- Eight candidates are generated once for each held-out question and saved. By default the agent and the evaluation replay the saved candidates; a flag turns on live generation.
- The prompt also states that prices are in whole cents and that results stay in cents, and that an hour is an integer from 0 to 23. The questions say the same where it applies.
- The eight candidates are sampled at temperature 1.0, and the temperature is saved with the recording.
- In replay, a question with no recorded candidates is reported as such, with a pointer to the live flag.
- The prompt says what one row of each table is, in the words of the database table above, so that a line in `sales` is not mistaken for a sale.

### Number of candidates

N is a setting. Its default is eight, the number recorded. A smaller N uses the first N recorded candidates.

### Agent steps

The steps follow the brief's order, with nothing added.

1. Get N candidates for the question.
2. Score each candidate.
3. Select the highest score.
4. Run the selected query on the database.
5. Haiku writes a short answer in words from the question and the returned rows. The wording is not graded.

The agent returns the selected SQL, every candidate with its score, and the answer. If the selected query fails to run, or runs longer than 30 seconds, the agent reports the failure and returns no answer. It does not try another candidate. With no API key, the agent returns the rows with a note that the answer in words needs a key.

## Evaluation

`python run_evals.py --n 50` evaluates 50 held-out questions, chosen with a fixed seed. If fewer than `--n` are available it uses all of them. It prints the brief's three results, and two reference numbers that bound the third.

| Result | Definition |
| --- | --- |
| Scorer accuracy | Share of pairs, from the evaluated questions, in which the correct query outscores the wrong one. Printed overall and for each failure type, because most pairs can be ranked without reading the question and the overall figure would hide a scorer that fails on the ones that cannot |
| Execution | Count of selected queries that ran, and count that failed; exceeding the 30-second limit counts as failed |
| End-to-end accuracy | Share of questions where the selected query's rows equal the correct query's rows; a failed run counts as wrong |
| First-candidate accuracy | Share of questions where the first recorded candidate is correct. This is the result with no scorer; a scorer that selects badly can fall below it |
| Any-of-N accuracy | Share of questions where at least one of the N candidates is correct. No scorer can exceed it |

Row equality uses the same rule as the dataset checks. If the database or the weights are absent, the command builds the database and fetches the weights before it starts. The answer in words is not written during evaluation, since its wording is not graded; it needs a live API call. Both reference numbers come from the recorded candidates and need no API call. There are no baseline models and no comparison tables.

## Tests and done

Two tests are required:

- Scoring the same input twice gives identical scores.
- The shipped weights reproduce the published scores within 0.001; an exact match at four decimals would fail on a score that sits at a rounding boundary. The printed evaluation numbers must match exactly. The published scores are the scores of the held-out pairs, saved to a file when the weights are trained.

The work is done when someone else can check every item below from a fresh clone:

- [ ] Repository on GitHub, with a README that gives instructions and maps each of the brief's deliverables to its command or file
- [ ] Dataset generation script
- [ ] Training script
- [ ] Trained weights, in the repository or as a release asset with a hash
- [ ] Agent code
- [ ] Evaluation summary in the README, with the numbers `run_evals.py` prints
- [ ] Both tests pass
- [ ] A fresh clone reproduces the published numbers from the recorded candidates, with no API key
