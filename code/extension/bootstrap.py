"""Paired bootstrap of F1 differences between two systems on clean test, AddSent and AddOneSent.

Resamples test questions with replacement (1,000 resamples, seed 0 by default)
and reports the mean F1 difference (system A minus system B) with a 95%
percentile interval. AddSent / AddOneSent use the same per-question score as
score-adversarial.py: the lowest-F1 attacked candidate (first on ties), or the
clean prediction for the 213 cohort questions without an attack.

Usage (from the repository root):
    python3 code/extension/bootstrap.py
    python3 code/extension/bootstrap.py --pair augment-hn1 augment
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import token_f1  # noqa: E402

DEFAULT_PAIRS = [("augment-hn1", "augment"), ("augment-hn1", "baseline"), ("augment", "baseline")]
SPLITS = ["clean", "addsent", "addonesent"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def f1(prediction, row):
    return max(token_f1(prediction, answer["text"]) for answer in row["answers"])


def per_question_f1(system, predictions_dir, clean_rows, cohort):
    """Return {split: {question_id: F1}} for one system."""
    def load(name):
        return json.loads((predictions_dir / f"{system}-{name}.json").read_text(encoding="utf-8"))

    clean_preds = load("test-clean")
    scores = {"clean": {row["id"]: f1(clean_preds[row["id"]], row) for row in clean_rows}}
    for condition in ("addsent", "addonesent"):
        adv_preds = load(f"test-{condition}")
        worst = {}
        for row in read_jsonl(f"data/test/{condition}.jsonl"):  # File order: first wins ties.
            value = f1(adv_preds[row["id"]], row)
            if row["original_id"] not in worst or value < worst[row["original_id"]]:
                worst[row["original_id"]] = value
        scores[condition] = {qid: worst.get(qid, scores["clean"][qid]) for qid in cohort}
    return scores


def paired_bootstrap(a, b, resamples, seed):
    diffs = [a[qid] - b[qid] for qid in a]
    rng = random.Random(seed)
    means = sorted(
        100 * sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(resamples)
    )
    point = 100 * sum(diffs) / len(diffs)
    return point, means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"),
                        help="Compare system A with B (prediction file prefixes). Repeatable.")
    parser.add_argument("--predictions-dir", type=Path, default=Path("output/predictions"))
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    pairs = [tuple(pair) for pair in args.pair] if args.pair else DEFAULT_PAIRS

    clean_rows = read_jsonl("data/test/clean.jsonl")
    cohort = json.loads(Path("data/split_manifest.json").read_text(encoding="utf-8"))["adversarial_cohort_ids"]
    systems = {name for pair in pairs for name in pair}
    scores = {name: per_question_f1(name, args.predictions_dir, clean_rows, cohort) for name in systems}

    print("| Comparison | Clean test | AddSent | AddOneSent |")
    print("| --- | --- | --- | --- |")
    for a, b in pairs:
        cells = []
        for split in SPLITS:
            point, low, high = paired_bootstrap(scores[a][split], scores[b][split], args.resamples, args.seed)
            cells.append(f"{point:+.2f} [{low:.2f}, {high:.2f}]")
        print(f"| {a} vs. {b} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
