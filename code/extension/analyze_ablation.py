"""Paired analysis of prediction changes on generated, AddSent, and AddOneSent attacks.

Compares two QA systems on the same attacked passages. By default, it compares
augmentation alone with augmentation plus the probability penalty. Reports
how often distractor errors become exact matches, become other errors, or
remain distractor errors. Also counts exact matches that become distractor
errors and prints the first example of each observed transition.

Each attacked passage is counted separately, so an AddSent question with
multiple attack variants can contribute more than once. A distractor error
is an incorrect prediction whose text appears only in the inserted sentence.

Usage (from the repository root):
    python3 code/extension/analyze_ablation.py
    python3 code/extension/analyze_ablation.py --control baseline --treatment augment-hn1
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import exact_match, normalize_answer, token_f1
from score_distractor import picks_distractor

SPLITS = ("generated", "addsent", "addonesent")
TRANSITIONS = (
    ("distractor", "exact"),
    ("distractor", "other_error"),
    ("distractor", "distractor"),
    ("exact", "distractor"),
)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_predictions(model, split, rows):
    path = Path("output/predictions") / f"{model}-test-{split}.json"
    predictions = json.loads(path.read_text(encoding="utf-8"))
    if set(predictions) != {row["id"] for row in rows}:
        raise ValueError(f"{path}: prediction IDs do not match gold IDs")
    return predictions


def distractor_text(row, clean_contexts):
    if "distractor" in row:
        return row["distractor"]["text"]

    clean = clean_contexts[row["original_id"]]
    if not row["context"].startswith(clean):
        raise ValueError(f"{row['id']}: expected an appended distractor")
    return row["context"][len(clean):].strip()


def outcome(prediction, references, row, distractor, clean_contexts):
    if any(exact_match(prediction, ref) for ref in references):
        return "exact"

    if "distractor" in row:
        picked = picks_distractor(prediction, row)
    else:
        clean = clean_contexts[row["original_id"]]
        picked = (
            bool(normalize_answer(prediction))
            and prediction in distractor
            and prediction not in clean
        )

    return "distractor" if picked else "other_error"


def analyze_split(split, control_model, treatment_model, clean_contexts):
    rows = read_rows(Path("data/test") / f"{split}.jsonl")
    control = read_predictions(control_model, split, rows)
    treatment = read_predictions(treatment_model, split, rows)
    counts = Counter()
    error_counts = Counter()
    examples = {}

    for row in rows:
        qid = row["id"]
        references = list(dict.fromkeys(answer["text"] for answer in row["answers"]))
        distractor = distractor_text(row, clean_contexts)
        before, after = control[qid], treatment[qid]
        transition = (
            outcome(before, references, row, distractor, clean_contexts),
            outcome(after, references, row, distractor, clean_contexts),
        )
        counts[transition] += 1
        treatment_outcome = transition[1]
        if treatment_outcome == "distractor":
            error_counts["distractor-only answer"] += 1
        elif treatment_outcome == "other_error":
            if not normalize_answer(after):
                error_counts["empty after normalization"] += 1
            elif any(token_f1(after, ref) > 0 for ref in references):
                error_counts["partial gold-token overlap"] += 1
            else:
                error_counts["no gold-token overlap"] += 1

        if transition in TRANSITIONS and transition not in examples:
            examples[transition] = {
                "id": qid,
                "question": row["question"],
                "distractor": distractor,
                "gold_answers": references,
                "control_prediction": before,
                "treatment_prediction": after,
            }

    print(f"\n{split}: {len(rows)} attacked passages")
    for transition in TRANSITIONS:
        before, after = transition
        print(f"\n{before} -> {after}: {counts[transition]}")
        if transition in examples:
            print(json.dumps(examples[transition], indent=2, ensure_ascii=False))
    
    total_errors = sum(error_counts.values())
    print(f"\nTreatment exact-match errors: {total_errors}/{len(rows)}")
    for category, count in error_counts.most_common():
        print(f"{category}: {count} ({100 * count / total_errors:.1f}% of errors)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", default="augment")
    parser.add_argument("--treatment", default="augment-hn1")
    args = parser.parse_args()

    clean_contexts = {
        row["id"]: row["context"]
        for row in read_rows(Path("data/test/clean.jsonl"))
    }
    print(f"Control: {args.control} | Treatment: {args.treatment}")

    for split in SPLITS:
        analyze_split(split, args.control, args.treatment, clean_contexts)


if __name__ == "__main__":
    main()