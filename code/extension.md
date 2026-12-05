# Extension 1: Distractor Augmentation with a Hard-Negative Loss

## Idea

Jia and Liang (2017) show that a single added sentence that looks like the
question, but answers a different one, makes SQuAD models pick the wrong
span. Wang and Bansal (2018) recover most of the lost accuracy by training on
generated distractors placed at random positions (AddSentDiverse).

We do the same for DistilBERT and add one more training signal. Besides the
usual start/end cross-entropy, the model is penalized for putting probability
on the distractor sentence:

```text
L = L_QA + lambda * (H_start + H_end) / 2
H_start = -log(1 - P_start(distractor tokens))
```

`P_start(distractor tokens)` is the total softmax probability of start
positions inside the inserted sentence (likewise for the end). The term is
averaged over windows that contain distractor tokens, so clean examples are
trained exactly as before. `lambda = 0` is plain data augmentation, which is
our ablation.

## Generating distractors

`AddSent` and `AddOneSent` exist only for the SQuAD development set, which is
our test set, so we must not train on them. `extension/make_distractors.py`
builds AddOneSent-style sentences for any split:

1. **Mutate the question.** Swap runs of capitalized words for an entity from
   another article, shift numbers and years, and flip antonyms from a word
   list (first/last, largest/smallest, before/after, ...). Questions with no
   possible change are skipped, because an unchanged question would make the
   distractor a correct answer.
2. **Pick a fake answer** of the same coarse type as the gold answer (year,
   date, percent, century, number, proper name, other), taken from a
   different training article, not present in the passage, and of similar
   length. The pool is always the training split, never test.
3. **Write a statement.** Rule-based templates turn the mutated question and
   fake answer into a declarative sentence, for example
   *When was the Chrysler building built in NYC?* becomes
   *The Velocity building was built in Macbeth in 2015.*
4. **Insert it at a random sentence boundary** (start, middle, or end),
   never inside an answer or after an abbreviation such as "J.", and shift
   the answer offsets.

Jia and Liang use CoreNLP parses and crowd workers to make fluent
sentences. Our templates use only regular expressions, so some sentences are
ungrammatical. Examples from the development split:

| Question | Generated distractor |
| --- | --- |
| Who created the idea of the differential analyzer in 1876? | Rogers TV created the idea of the differential analyzer in 1903. |
| When was the Chrysler building built in NYC? | The Velocity building was built in Macbeth in 2015. |
| What is thie highest point in the state? | Belarus is thie lowest point in the state. |
| Where did Super Bowl 50 take place? (test) | Codex Argenteus 97 take place in Anne Hathaway. |

The last example shows the main weakness: the type classes are coarse, so a
place can be replaced by a person. Entity swaps have the same problem.

| File | Source | Rows | Notes |
| --- | --- | ---: | --- |
| `data/train/augmented.jsonl` (not committed, rebuilt in 6 s) | train | 105,933 | 78,349 clean + 27,584 with a distractor (`--ratio 0.5`: a random half is attempted, seed 13) |
| `data/dev/distractor.jsonl` | dev | 6,699 | one distractor per question, seed 13 |
| `data/test/generated.jsonl` | clean test | 7,454 | seed 29; 1,526 start / 4,501 middle / 1,427 end |

About 72% of questions get a distractor; the rest have nothing to mutate
(about 23%), no fake answer of the right type, or no matching template.
Rows with a distractor have `"id": "<original id>-dist"` and a
`distractor` field with the sentence, fake answer, character span, and
insertion position.

## Code

| Path | Purpose |
| --- | --- |
| `extension/make_distractors.py` | Generates distractor rows (above) |
| `extension/prepare_features.py` | Baseline windowing plus a `distractor_mask` column |
| `extension/train_hardneg.py` | Baseline training settings plus the hard-negative loss |
| `extension/score_distractor.py` | EM / F1 / distractor pick rate by insertion position |
| `extension/bootstrap.py` | Paired bootstrap intervals for the results below |
| `extension/run_experiment.sh` | Runs the whole pipeline (data, train, eval) |

Prediction reuses `qa/predict.py` and AddSent / AddOneSent scoring reuses
`score-adversarial.py`, so every system is decoded and scored the same way.

Training settings match the strong baseline (`strong-baseline.md`):
`distilbert-base-uncased`, lr 3e-5, batch 4 x 4 accumulation, 2 epochs,
warmup 500, weight decay 0.01, seed 42, checkpoint every 500 steps. The best
checkpoint is chosen by loss on the **clean** development split, as for the
baseline. Loss on `dev/distractor.jsonl` is logged as
`eval_distractor_loss` for monitoring only, and the average hard-negative
term is logged as `hard_negative_loss`.

## Running on Colab

`colab/m3_extension.ipynb` runs everything below on Colab (upload it with
`colab/repo_bundle.zip`, built from this repository; the notebook explains
the steps). To run by hand, work from the repository root on a GPU runtime. Put `runs/` on Google Drive so
checkpoints survive a disconnect.

```sh
pip install -r requirements.txt
bash code/extension/run_experiment.sh data              # data + features, ~5 min

bash code/extension/run_experiment.sh train augment     0.0   # ablation
bash code/extension/run_experiment.sh train augment-hn1 1.0   # main run

bash code/extension/run_experiment.sh eval baseline    runs/distilbert-baseline-colab/checkpoint-8500
bash code/extension/run_experiment.sh eval augment     runs/augment/best-model
bash code/extension/run_experiment.sh eval augment-hn1 runs/augment-hn1/best-model
```

To resume after a disconnect, add arguments after the weight:

```sh
bash code/extension/run_experiment.sh train augment-hn1 1.0 \
  --resume-from-checkpoint runs/augment-hn1/checkpoint-3000
```

`--bf16` speeds up training on an L4; leave it off to match the baseline's
full-precision setting exactly. Training sees about 1.35x as many examples as
the baseline, so expect about 1.35x its training time per run.

`eval` writes predictions to `output/predictions/<name>-<split>.json` and
scores to `output/scores/`. It evaluates five files: clean test, AddSent,
AddOneSent, our generated test distractors, and our generated dev
distractors.

## Smoke test

The pipeline was checked end to end on CPU with a randomly initialized
2-layer DistilBERT and a locally trained WordPiece vocabulary (the real
checkpoint could not be downloaded in that environment):

```sh
python code/extension/train_hardneg.py --smoke-test --init-model <tiny model> ...
```

This covers generation, features, training with the extra loss (including
resume), prediction, and all three scorers. It says nothing about accuracy.

## Results

All three models were evaluated with the same decoding (`qa/predict.py`) and
scorers. EM / F1 (%). AddSent and AddOneSent are scored on the 1,000-question
cohort, taking the worst attacked variant of each question; the baseline's
clean score on that cohort is 75.90 / 84.17. "Pick" is the share of attacked
questions whose prediction lies inside the inserted sentence.

| Model | Clean test | AddSent | AddOneSent | Generated test | Pick: AddSent / AddOneSent / generated |
| --- | --- | --- | --- | --- | --- |
| Baseline (checkpoint-8500) | 76.26 / 84.70 | 38.80 / 45.08 | 49.10 / 56.58 | 47.17 / 51.76 | 59.9 / 44.6 / 42.1 |
| Augmentation (lambda = 0) | 75.09 / 83.72 | 60.50 / 67.87 | 65.60 / 74.00 | 76.95 / 84.25 | 21.6 / 14.2 / 0.7 |
| Augmentation + hard negative (lambda = 1) | **76.45 / 84.66** | **65.00 / 72.57** | **70.70 / 78.49** | **78.41 / 85.68** | **15.5 / 9.3 / 0.2** |

Paired bootstrap over test questions (1,000 resamples, F1 difference with 95%
interval; reproduce with `python3 code/extension/bootstrap.py`):

| Comparison | Clean test | AddSent | AddOneSent |
| --- | --- | --- | --- |
| Hard negative vs. augmentation | +0.94 [0.48, 1.41] | +4.70 [2.60, 6.84] | +4.49 [2.51, 6.26] |
| Hard negative vs. baseline | -0.04 [-0.47, 0.46] | +27.50 [24.59, 30.56] | +21.91 [19.23, 24.82] |
| Augmentation vs. baseline | -0.98 [-1.45, -0.51] | +22.80 [20.18, 25.58] | +17.42 [14.99, 20.00] |

On the generated test set, the same questions without a distractor score
85.82 / 85.04 / 85.91 F1 (baseline / augmentation / hard negative), so the
distractor costs the baseline 34 F1 points and the trained models under one
(at most 1.2 at any insertion position). Insertion position (start / middle /
end) changes F1 by at most about 4 points for any model; see
`output/scores/*-test-generated.json`.

Notes on the runs:

- One run per model (seed 42). The bootstrap intervals cover test-set
  sampling only, not variation between training runs.
- Checkpoints were chosen by clean development loss. The augmentation run's
  best checkpoint was step 6,500 (about 1 epoch, loss 1.0386); the hard-negative
  run's was step 11,500 (loss 1.0321). Both runs trained for 13,388 steps.
- `hard_negative_loss` (logged for both runs, added to the loss only when
  lambda > 0) fell from about 0.06 to below 0.001 in both runs (last logged
  values 0.0004 and 0.0002): the generated
  distractors are easy to learn to ignore, yet the extra term still helps on
  the human-written AddSent / AddOneSent sentences.
- The augmentation run hit the Colab GPU limit at step 12,000 and was resumed
  on another account from that checkpoint. Loss on the distractor development
  set was logged until then only; the hard-negative run did not log it.
- Both runs used full precision (no fp16/bf16), as the baseline did.

Predictions are in `output/predictions/{baseline,augment,augment-hn1}-*.json`
and scores in `output/scores/`. `colab/m3_extension.ipynb` is the notebook
that produced them, with its outputs.
