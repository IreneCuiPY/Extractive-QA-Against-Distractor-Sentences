# Robustness of Extractive QA Against Distractor Sentences

CIS 5300 term project (Irene Cui, Crystal Jin, Rita Wang).

We study whether extractive QA models trained on SQuAD 1.1 are misled by
distractor sentences (Jia and Liang, 2017), and whether training on
distractor-augmented data with a hard-negative objective improves
robustness without hurting clean accuracy.

## Repository layout

```text
code/          evaluation, baselines, and data preparation (code/README.md)
  qa/          DistilBERT feature preparation, training, and prediction
  extension/   both extensions (distractor augmentation, distractor probability
               penalty), bootstrap tests, and error analysis
  data_prep/   download, split, and package the data
colab/         Colab notebook that ran the Milestone 3 training and evaluation
data/          prepared train/dev/test splits and raw downloads (data/README.md)
output/        system predictions and how to score them (output/README.md)
milestones/    submitted reports and deliverables, one folder per milestone
references/    papers, source snapshots, and validation records
```

## Quick start

Run all commands from the repository root.

```sh
pip install -r requirements.txt
tar -xzf milestones/m1/data.tar.gz data/train/clean.jsonl   # training split

python3 code/simple-baseline.py --input data/test/clean.jsonl \
  --output output/predictions/simple-test.json
python3 code/score.py --gold data/test/clean.jsonl \
  --predictions output/predictions/simple-test.json
```

`code/README.md` lists the commands that reproduce every result.

## Milestone 2 deliverables

| Deliverable | Location |
| --- | --- |
| Report | `milestones/m2/milestone2.pdf` |
| Evaluation script and metric | `code/score.py`, `code/scoring.md` |
| Adversarial evaluation | `code/score-adversarial.py` (described in `code/scoring.md`) |
| Simple baseline | `code/simple-baseline.py`, `code/simple-baseline.md` |
| Strong baseline | `code/qa/`, `code/strong-baseline.md` |

## Milestone 3 deliverables

The extension trains on generated distractor sentences and adds a loss that
penalizes probability on the distractor.

| Deliverable | Location |
| --- | --- |
| Report | `milestones/m3/milestone3.pdf` (source: `milestone3.tex`) |
| Extension code | `code/extension/` |
| How to run it | `code/extension.md` |
| Draft slides | `milestones/m3/m3_draft_slides.pptx` |
| Notebook that produced the results | `colab/m3_extension.ipynb` |
| Predictions and scores | `output/predictions/`, `output/scores/` (`output/README.md`) |

## Final deliverables

| Deliverable | Location |
| --- | --- |
| Final report | `milestones/final/final_report.pdf` |
| Extensions | `code/extension/`, described in `code/extension.md` |
| Significance tests and error analysis | `code/extension/bootstrap.py`, `code/extension/analyze_ablation.py` (commands in `output/README.md`) |
| Predictions and scores | `output/predictions/`, `output/scores/` |

## Results

EM / F1 (%). AddSent and AddOneSent use the 1,000-question adversarial
cohort, so their clean column is the clean score on those same 1,000 questions.

| Method | Dev (9,250) | Clean test (10,570) | Cohort clean (1,000) | AddSent | AddOneSent |
| --- | --- | --- | --- | --- | --- |
| Lexical overlap | 0.13 / 15.28 | 0.22 / 18.70 | 0.50 / 18.60 | 0.40 / 13.71 | 0.40 / 15.51 |
| DistilBERT | 67.05 / 79.63 | 76.26 / 84.70 | 75.90 / 84.17 | 38.80 / 45.08 | 49.10 / 56.58 |
| + distractor augmentation | not run | 75.09 / 83.72 | 73.50 / 82.07 | 60.50 / 67.87 | 65.60 / 74.00 |
| + augmentation + probability penalty | not run | 76.45 / 84.66 | 75.80 / 83.65 | 65.00 / 72.57 | 70.70 / 78.49 |

The extensions are described in `code/extension.md` and in the final report.
