# Output

`predictions/` holds one JSON file per system and evaluation file, mapping
each question ID to the predicted answer string. Gold answers are in
`data/`. Run the commands below from the repository root.

## Clean data

```sh
python3 code/score.py --gold data/test/clean.jsonl \
  --predictions output/predictions/simple-test.json
```

| Prediction file | Gold file | EM | F1 |
| --- | --- | ---: | ---: |
| `simple-dev.json` | `data/dev/clean.jsonl` | 0.13 | 15.28 |
| `simple-test.json` | `data/test/clean.jsonl` | 0.22 | 18.70 |
| `strong-dev.json` (Milestone 2 run; file not included) | `data/dev/clean.jsonl` | 67.05 | 79.63 |
| `baseline-test-clean.json` | `data/test/clean.jsonl` | 76.26 | 84.70 |

## Adversarial data

Adversarial scoring also needs the system's clean test predictions:

```sh
python3 code/score-adversarial.py \
  --clean-predictions output/predictions/simple-test.json \
  --adv-gold data/test/addsent.jsonl \
  --adv-predictions output/predictions/simple-addsent.json
```

Scores on the 1,000-question adversarial cohort:

| Prediction file | Gold file | Adversarial EM | Adversarial F1 |
| --- | --- | ---: | ---: |
| `simple-addsent.json` | `data/test/addsent.jsonl` | 0.40 | 13.71 |
| `simple-addonesent.json` | `data/test/addonesent.jsonl` | 0.40 | 15.51 |

On the same 1,000 questions, the simple baseline's clean scores are
0.50 EM / 18.60 F1.

## Milestone 3 extension

`baseline-*`, `augment-*` and `augment-hn1-*` are the DistilBERT baseline
(checkpoint-8500), the augmentation model, and the augmentation +
hard-negative model, each on `test-clean`, `test-addsent`, `test-addonesent`,
`test-generated` and `dev-distractor`. `baseline-test-clean.json` is the
strong baseline's clean test prediction file from Milestone 2. Scores are in
`scores/`; `bash code/extension/run_experiment.sh eval <name> <model>`
reproduces them, and `code/extension.md` summarizes them.

## Milestone 4 ablation and error analysis

Run these commands from the repository root using the saved predictions:

```bash
# Paired F1 differences and 95% bootstrap intervals
python3 code/extension/bootstrap.py --pair augment-hn1 augment

# Probability penalty ablation on the same augmented training data
python3 code/extension/analyze_ablation.py

# Compare the final model against the strong DistilBERT baseline
python3 code/extension/analyze_ablation.py --control baseline --treatment augment-hn1
```

The bootstrap uses question-level scores. The error analysis counts each
attacked passage separately, so multiple AddSent variants of the same
question can each contribute. Error percentages use the number of
exact-match errors made by the treatment model as the denominator.

On AddOneSent, the final model made 240 exact-match errors across 787
attacked passages. Of these, 98 (40.8%) had partial gold-token overlap,
73 (30.4%) had prediction text found only in the inserted sentence, and
69 (28.8%) had no gold-token overlap and were outside the distractor-only
category.

## Scoring from the final submission archive

The archive includes copies of the test gold JSONL files in `output/gold/`.
In the repository, use `data/test/clean.jsonl` instead. The analysis scripts
also use the prepared splits under `data/test/`.

```sh
python3 code/score.py --gold output/gold/clean.jsonl \
  --predictions output/predictions/augment-hn1-test-clean.json
```

Expected clean test output for `augment-hn1` (rounded):

```json
{
  "exact_match": 76.45,
  "f1": 84.66,
  "total": 10570
}
```