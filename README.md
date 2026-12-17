# query-reward

query-reward answers a question about cash-register sales by having a language model, claude-haiku-5-5, write eight candidate SQL queries, scoring each with a learned scorer, running the highest-scoring one on a SQLite database and answering in words. The scorer is a fine-tuned DistilBERT that gives one score to a question and a query.

## Result in brief

- The scorer ranks 96.5% of held-out pairs correctly: 100% on missing filter, wrong aggregation, unsafe and misjoined, and 87% on wrong filter, the type that requires reading the question.
- On the generator's own candidates, the scorer selects worse than taking the first candidate on all three recordings: 94% against 100% at default effort, 84% against 96% at low effort, and 92% against 98% with reworded questions.
- Of the 11 questions it lost across the first two recordings, 8 are queries that return the correct values with an extra id column, which the strict comparison counts as wrong. One was a reply that opened with a line of prose and no code fence, so it did not run. The other two round the average sale to whole cents.
- With the held-out questions reworded conversationally, scorer accuracy is 92.4%. Wrong filter holds at 88%. Wrong aggregation falls to 86% and unsafe to 91%.
- The likely cause is distribution shift: the scorer was trained only on queries in the templates' style and was used on the generator's. This has not been tested directly.

## Run it

Commands run from the repository root. Python 3.12 or later.

```
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python run_evals.py --n 50
python -m unittest discover -s tests
```

The first run builds the database and downloads the scorer weights, 269 MB, and checks them against the hash recorded in `src/query_reward/scorer.py`. The evaluation and the tests replay recorded candidates and need no API key. `tests/test_dataset.py` regenerates most of the dataset and takes about four minutes.

Reproduced from a fresh clone on x86-64 with Python 3.13 and on aarch64 with Python 3.12, with identical evaluation output.

To ask a question with candidates generated live, the key is read from `QUERY_REWARD_API_KEY` and nowhere else:

```
export QUERY_REWARD_API_KEY=...
python -m query_reward ask "How many units were sold in each category on 23 May 2025?" --live
```

Without `--live`, `ask` replays the recorded candidates for a held-out question; the answer in words still needs the key.

## Results

`python run_evals.py --n 50`, replaying `data/candidates.jsonl` (effort not set):

```
evaluated questions: 50 of 54 held-out (seed 2025), 8 candidates each
scorer accuracy: 96.5% (355/368) of pairs
  missing_filter     100.0% (72/72)
  wrong_aggregation  100.0% (50/50)
  unsafe             100.0% (89/89)
  misjoined          100.0% (57/57)
  wrong_filter       87.0% (87/100)
execution: 50 ran, 0 failed
end-to-end accuracy: 94.0% (47/50)
first-candidate accuracy: 100.0% (50/50)
any-of-8 accuracy: 100.0% (50/50)
```

First-candidate accuracy is the result with no scorer, taking the first candidate as generated; any-of-8 is the share of questions with at least one correct candidate, the most any scorer could reach.

`python run_evals.py --n 50 --recording data/candidates-effort-low.jsonl`:

```
evaluated questions: 50 of 54 held-out (seed 2025), 8 candidates each
scorer accuracy: 96.5% (355/368) of pairs
  missing_filter     100.0% (72/72)
  wrong_aggregation  100.0% (50/50)
  unsafe             100.0% (89/89)
  misjoined          100.0% (57/57)
  wrong_filter       87.0% (87/100)
execution: 49 ran, 1 failed
end-to-end accuracy: 84.0% (42/50)
first-candidate accuracy: 96.0% (48/50)
any-of-8 accuracy: 100.0% (50/50)
```

The same two reference numbers for the low-effort recording: the first candidate as generated, and at least one correct candidate among the eight. Scorer accuracy is the same for these two recordings because it is measured on the dataset's pairs with the original questions.

`python run_evals.py --n 50 --recording data/candidates-rephrased.jsonl`:

```
evaluated questions: 50 of 54 held-out (seed 2025), 8 candidates each
scorer accuracy: 92.4% (340/368) of pairs
  missing_filter     100.0% (72/72)
  wrong_aggregation  86.0% (43/50)
  unsafe             91.0% (81/89)
  misjoined          98.2% (56/57)
  wrong_filter       88.0% (88/100)
execution: 50 ran, 0 failed
end-to-end accuracy: 92.0% (46/50)
first-candidate accuracy: 98.0% (49/50)
any-of-8 accuracy: 100.0% (50/50)
```

The 54 held-out questions reworded conversationally by claude-haiku-5-5 and read and approved by hand (`data/rephrased_questions.jsonl`), dates still explicit, with the same correct queries; the scorer was not retrained. The scorer is given the reworded question, for the dataset's pairs and for selection, so scorer accuracy here measures it on the reworded questions.

## Where each deliverable is

| Deliverable | Command or file |
| --- | --- |
| Database | `python -m query_reward build-db` (`src/query_reward/db.py`); built, not committed |
| Dataset generation script | `python -m query_reward make-dataset` (`src/query_reward/templates.py`, `src/query_reward/mutations.py`) |
| Dataset | `data/dataset.jsonl`, 216 examples; held-out templates in `data/split.json` |
| Training script | `python -m query_reward train` |
| Trained weights | release asset `query-reward-weights.tar`, sha256 `ee5616f1f0854c58469b2768d96585c4a28047cd036f0e7c81c9a13865a4c06a`, fetched by `src/query_reward/scorer.py` |
| Scorer | `src/query_reward/scorer.py`: `score(question, query)`, and `compare(question, a, b)` returning A or B |
| Agent code | `src/query_reward/agent.py`; `python -m query_reward ask "<question>"` |
| Recorded candidates | `data/candidates.jsonl`; `data/candidates-effort-low.jsonl` for comparison; `data/candidates-rephrased.jsonl`, for the questions in `data/rephrased_questions.jsonl`. The recordings were made with `python -m query_reward record` and the reworded questions with `python -m query_reward rephrase`; both need `QUERY_REWARD_API_KEY`, and neither is needed to reproduce the results |
| Evaluation | `python run_evals.py --n 50` (`src/query_reward/evals.py`) |
| Evaluation summary | Results, above |
| Tests | `python -m unittest discover -s tests`; the two required are in `tests/test_scorer.py` |

## How it was built

`SPEC.md` is the plan, written before building. The build followed its steps in order, and each step's check and result are recorded in its commit message.

Where the build differs from the plan:

- Six epochs, not three. At three, all 18 misjoined failures were one edit that had 30 training pairs. At six, all 18 rank correctly.
- No temperature. The current API rejects every temperature but 1.0 for this model, and the SDK has no such parameter, so it is not set.
- Replies wrapped in a code fence are unwrapped. 430 of 432 came fenced in the first recording, 429 of 432 in the published one.
- The generation prompt was clarified and the candidates recorded again, after the first recording showed every candidate for one template filling empty hours with zero.
- A second recording at low effort, kept for comparison.

## Beyond the task

- A fifth failure type, wrong filter: the correct query for a different day, month or register. It is valid SQL and wrong only for the question asked; without it, a scorer could rank every other wrong query correctly without reading the question.
- Two reference numbers beside end-to-end accuracy: first-candidate accuracy, the result with no scorer, which a scorer that selects badly falls below; and any-of-N accuracy, which no scorer can exceed.
- Scorer accuracy per failure type, because most pairs can be ranked without reading the question and the overall figure would hide a scorer that fails on the ones that cannot.
- A second evaluation on the same held-out questions reworded conversationally. The template questions are more exact than natural language, so the first evaluation could not show how the scorer handles a change of wording.

The optional bonus items were not attempted.

## Limits

- The test set is nine held-out templates of 36, and each has siblings in training with the same measure, so it measures a new period-and-scope combination of a query shape already seen.
- The epoch count was chosen on the held-out set, with no separate validation set.
- Retraining does not reproduce the shipped weights exactly: training on the CPU is not bit-exact.
- Scores compare only within one question.
- The scorer was not tested against logical errors from the generator, because at default effort the generator made none.
- Questions use explicit dates; relative dates such as "last month" were not tested.

## What comes next

- Test the scorer on the generator's own queries with one known defect each.
- Train on the generator's candidates, with wrong queries in the same style.
- Resolve relative dates to explicit ones before generating and scoring.

## Earlier run

`data/earlier_run_3_epochs_scores.jsonl` is kept only as a record of an earlier three-epoch training run. It is not the published scores: those are `data/published_scores.jsonl`, the only scores file the test compares against the shipped weights. It cannot be reproduced from this repository, because its weights are not shipped and retraining at three epochs does not give the same numbers, since training on the CPU is not bit-exact.
