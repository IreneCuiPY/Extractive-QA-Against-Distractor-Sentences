"""Score predictions on our generated distractor data, broken down by position.

Reports EM / F1, the distractor pick rate (the prediction overlaps the
inserted sentence), and the same numbers split by where the distractor was
inserted: start of the passage, middle, or end.

Usage (from the repository root):
    python code/extension/score_distractor.py \
        --gold data/dev/distractor.jsonl \
        --predictions output/predictions/hn1-dev-distractor.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import exact_match, normalize_answer, token_f1  # noqa: E402


def bucket(distractor):
    if distractor["position"] == 0:
        return "start"
    if distractor["position"] == distractor["num_positions"] - 1:
        return "end"
    return "middle"


def picks_distractor(prediction, row):
    """True if the predicted span lies in the distractor and nowhere in the clean text."""
    d = row["distractor"]
    if not normalize_answer(prediction):
        return False
    clean = row["context"][: d["start"]] + row["context"][d["end"]:]
    return prediction in d["text"] and prediction not in clean


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Optional JSON file for the results.")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.gold.open(encoding="utf-8") if line.strip()]
    rows = [row for row in rows if row.get("distractor")]
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    missing = [row["id"] for row in rows if row["id"] not in predictions]
    if missing:
        raise ValueError(f"{len(missing)} distractor questions have no prediction.")
    totals = defaultdict(lambda: {"n": 0, "em": 0.0, "f1": 0.0, "picks": 0})
    for row in rows:
        prediction = predictions[row["id"]]
        refs = [a["text"] for a in row["answers"]]
        em = max(exact_match(prediction, r) for r in refs)
        f1 = max(token_f1(prediction, r) for r in refs)
        pick = picks_distractor(prediction, row)
        for key in ("all", bucket(row["distractor"])):
            totals[key]["n"] += 1
            totals[key]["em"] += em
            totals[key]["f1"] += f1
            totals[key]["picks"] += pick
    results = {
        key: {
            "questions": t["n"],
            "exact_match": 100 * t["em"] / t["n"],
            "f1": 100 * t["f1"] / t["n"],
            "distractor_pick_rate": 100 * t["picks"] / t["n"],
        }
        for key, t in totals.items()
        if t["n"]
    }
    print(f"{'position':<8} {'n':>6} {'EM':>7} {'F1':>7} {'pick%':>7}")
    for key in ("all", "start", "middle", "end"):
        if key in results:
            r = results[key]
            print(f"{key:<8} {r['questions']:>6} {r['exact_match']:>7.2f} {r['f1']:>7.2f} {r['distractor_pick_rate']:>7.2f}")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
