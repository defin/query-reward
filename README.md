# query-reward

`data/earlier_run_3_epochs_scores.jsonl` is kept only as a record of an earlier three-epoch training run. It is not the published scores: those are `data/published_scores.jsonl`, the only scores file the test compares against the shipped weights. It cannot be reproduced from this repository, because its weights are not shipped and retraining at three epochs does not give the same numbers, since training on the CPU is not bit-exact.
