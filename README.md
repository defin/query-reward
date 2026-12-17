# query-reward

query-reward answers a question about cash-register sales by having a language model, claude-haiku-5-5, write eight candidate SQL queries, scoring each with a learned scorer, running the highest-scoring one on a SQLite database and answering in words. The scorer is a fine-tuned DistilBERT that gives one score to a question and a query.

## Result in brief

- Selection: on the generator's own candidates the agent selects a correct query on every question in all three recordings, 100% against 100%, 96% and 98% for the first candidate. Any-of-8 is also 100%, so this evaluation cannot show more than that.
- Scorer accuracy on held-out template pairs is 95.9%: 100% on missing filter, unsafe and misjoined, 94% on wrong aggregation, 88% on wrong filter. Over all 54 held-out questions, wrong filter splits into register edits, 54 of 54, and date edits, 40 of 54.
- This is the second scorer. The first, release weights-1, described by the repository at commit ca80323, was trained only on template-style pairs and selected worse than the first candidate: 94%, 84% and 92%. On pairs of the generator's own right and wrong answers it chose correctly 38% of the time; the second scorer, 79%.
- The change: training pairs built from the generator's candidates for the training questions, added to the template pairs, with the epoch chosen on a validation set of three training templates.
- Remaining weakness: dates. Date edits are 74%. Retraining with 900 pairs of a correct query against another question's correct query, which differ in date or register, moved them only from 72% to 74%. Wrong aggregation falls to 82% when the questions are reworded.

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

Reproduced from a fresh clone on x86-64 and on aarch64, both with Python 3.12, with identical evaluation output.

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
scorer accuracy: 95.9% (353/368) of pairs
  missing_filter     100.0% (72/72)
  wrong_aggregation  94.0% (47/50)
  unsafe             100.0% (89/89)
  misjoined          100.0% (57/57)
  wrong_filter       88.0% (88/100)
execution: 50 ran, 0 failed
end-to-end accuracy: 100.0% (50/50)
first-candidate accuracy: 100.0% (50/50)
any-of-8 accuracy: 100.0% (50/50)
```

First-candidate accuracy is the result with no scorer, taking the first candidate as generated; any-of-8 is the share of questions with at least one correct candidate, the most any scorer could reach.

`python run_evals.py --n 50 --recording data/candidates-effort-low.jsonl`:

```
evaluated questions: 50 of 54 held-out (seed 2025), 8 candidates each
scorer accuracy: 95.9% (353/368) of pairs
  missing_filter     100.0% (72/72)
  wrong_aggregation  94.0% (47/50)
  unsafe             100.0% (89/89)
  misjoined          100.0% (57/57)
  wrong_filter       88.0% (88/100)
execution: 50 ran, 0 failed
end-to-end accuracy: 100.0% (50/50)
first-candidate accuracy: 96.0% (48/50)
any-of-8 accuracy: 100.0% (50/50)
```

The same two reference numbers for the low-effort recording: the first candidate as generated, and at least one correct candidate among the eight. Scorer accuracy is the same for these two recordings because it is measured on the dataset's pairs with the original questions.

`python run_evals.py --n 50 --recording data/candidates-rephrased.jsonl`:

```
evaluated questions: 50 of 54 held-out (seed 2025), 8 candidates each
scorer accuracy: 94.6% (348/368) of pairs
  missing_filter     100.0% (72/72)
  wrong_aggregation  82.0% (41/50)
  unsafe             100.0% (89/89)
  misjoined          100.0% (57/57)
  wrong_filter       89.0% (89/100)
execution: 50 ran, 0 failed
end-to-end accuracy: 100.0% (50/50)
first-candidate accuracy: 98.0% (49/50)
any-of-8 accuracy: 100.0% (50/50)
```

The 54 held-out questions reworded conversationally by claude-haiku-5-5 and read and approved by hand (`data/rephrased_questions.jsonl`), dates still explicit, with the same correct queries; the scorer was not retrained on them. The scorer is given the reworded question, for the dataset's pairs and for selection, so scorer accuracy here measures it on the reworded questions.

End-to-end accuracy, first and second scorer:

| Recording | First scorer (weights-1) | Second scorer (weights-2) |
| --- | --- | --- |
| `data/candidates.jsonl` | 94.0% (47/50) | 100.0% (50/50) |
| `data/candidates-effort-low.jsonl` | 84.0% (42/50) | 100.0% (50/50) |
| `data/candidates-rephrased.jsonl` | 92.0% (46/50) | 100.0% (50/50) |

`python -m query_reward score-pairs`, with the published weights:

```
weights weights; held-out pairs; generator style from data/pairs-held-out.jsonl
  all        all                     86.7% (4133/4768)
  generator  all                     85.9% (3754/4372)
  generator  edited_cross_join      100.0% (158/158)
  generator  edited_misjoin         100.0% (163/163)
  generator  edited_select_star     100.0% (181/181)
  generator  natural                 79.4% (27/34)
  generator  wrong_question          84.1% (3225/3836)
  template   all                     95.7% (379/396)
  template   misjoined              100.0% (60/60)
  template   missing_filter         100.0% (78/78)
  template   unsafe                 100.0% (96/96)
  template   wrong_aggregation       94.4% (51/54)
  template   wrong_filter            87.0% (94/108)
  template   wrong_filter_date       74.1% (40/54)
  template   wrong_filter_register  100.0% (54/54)
```

The generator rows are pairs built from the generator's candidates for the held-out questions, by kind; the template rows are the dataset's pairs for all 54 held-out questions.

## Where each deliverable is

| Deliverable | Command or file |
| --- | --- |
| Database | `python -m query_reward build-db` (`src/query_reward/db.py`); built, not committed |
| Dataset generation script | `python -m query_reward make-dataset` (`src/query_reward/templates.py`, `src/query_reward/mutations.py`) |
| Dataset | `data/dataset.jsonl`, 216 examples; held-out templates in `data/split.json` |
| Training script | `python -m query_reward train` |
| Training pairs | `data/pairs-fit.jsonl` and `data/pairs-validation.jsonl`, built by `python -m query_reward pairs` from `data/candidates-train.jsonl` (the generator's candidates for the 162 training questions) and the dataset; validation templates in `data/validation.json`; held-out generator-style pairs in `data/pairs-held-out.jsonl`, read by `python -m query_reward score-pairs` |
| Trained weights | release weights-2, asset `query-reward-weights.tar`, sha256 `f54bd8faae8e674193058aa6d12a0b78dc36d924ea3f2a54b9e6071f89b9f933`, fetched by `src/query_reward/scorer.py` |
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
- The second scorer trains for up to six epochs and keeps the one with the best validation accuracy, which was epoch 5.
- No temperature. The current API rejects every temperature but 1.0 for this model, and the SDK has no such parameter, so it is not set.
- Replies wrapped in a code fence are unwrapped. 430 of 432 came fenced in the first recording, 429 of 432 in the published one.
- The generation prompt was clarified and the candidates recorded again, after the first recording showed every candidate for one template filling empty hours with zero.
- A second recording at low effort, kept for comparison.
- After the first evaluation showed the scorer selecting worse than the first candidate, the training data was rebuilt from the generator's own candidates and the scorer retrained from the base model.
- The pair files are committed because building them depends on the 30-second limit and so on machine load.

## Beyond the task

- A fifth failure type, wrong filter: the correct query for a different day, month or register. It is valid SQL and wrong only for the question asked; without it, a scorer could rank every other wrong query correctly without reading the question.
- Two reference numbers beside end-to-end accuracy: first-candidate accuracy, the result with no scorer, which a scorer that selects badly falls below; and any-of-N accuracy, which no scorer can exceed.
- Scorer accuracy per failure type, because most pairs can be ranked without reading the question and the overall figure would hide a scorer that fails on the ones that cannot.
- A second evaluation on the same held-out questions reworded conversationally. The template questions are more exact than natural language, so the first evaluation could not show how the scorer handles a change of wording.

The optional bonus items were not attempted.

## Limits

- The test set is nine held-out templates of 36, and each has siblings in training with the same measure, so it measures a new period-and-scope combination of a query shape already seen.
- The epoch is chosen on a validation set, but the second training design was made after seeing held-out results from the first.
- The evaluation has no headroom at default effort, since the first candidate is already correct on every question.
- Retraining does not reproduce the shipped weights exactly: training on the CPU is not bit-exact.
- Scores compare only within one question.
- The scorer was not tested against logical errors from the generator, because at default effort the generator made none.
- Questions use explicit dates; relative dates such as "last month" were not tested.

## What comes next

- Write the question's date in the same form as the query before scoring.
- A benchmark where the first candidate is often wrong.
- Resolve relative dates to explicit ones before generating and scoring.

## Earlier run

`data/earlier_run_3_epochs_scores.jsonl` is kept only as a record of an earlier three-epoch training run. It is not the published scores: those are `data/published_scores.jsonl`, the only scores file the test compares against the shipped weights. It cannot be reproduced from this repository, because its weights are not shipped and retraining at three epochs does not give the same numbers, since training on the CPU is not bit-exact.

The first scorer's weights remain available as release weights-1.
