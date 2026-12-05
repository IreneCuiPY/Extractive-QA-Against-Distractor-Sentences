#!/usr/bin/env bash
# Run one extension experiment end to end. Run from the repository root.
#
#   bash code/extension/run_experiment.sh data      # build data and features once
#   bash code/extension/run_experiment.sh train  augment     0.0
#   bash code/extension/run_experiment.sh train  augment-hn1 1.0
#   bash code/extension/run_experiment.sh eval   augment-hn1 runs/augment-hn1/best-model
#   bash code/extension/run_experiment.sh eval   baseline    runs/distilbert-baseline-colab/checkpoint-8500
#
# Extra arguments after the weight in "train" are passed to train_hardneg.py
# (for example --resume-from-checkpoint runs/augment-hn1/checkpoint-3000 or --bf16).
set -euo pipefail
step=${1:?usage: run_experiment.sh data|train|eval ...}
EXT=code/extension
PY=${PYTHON:-python3}  # macOS has no "python" command; Colab has both

case "$step" in
  data)
    [ -f data/train/clean.jsonl ] || tar -xzf milestones/m1/data.tar.gz data/train/clean.jsonl
    "$PY" "$EXT/make_distractors.py" --input data/train/clean.jsonl \
      --output data/train/augmented.jsonl --ratio 0.5 --keep-clean --seed 13
    # data/dev/distractor.jsonl and data/test/generated.jsonl are committed;
    # rebuild them only if missing (same seeds as the committed files).
    [ -f data/dev/distractor.jsonl ] || "$PY" "$EXT/make_distractors.py" \
      --input data/dev/clean.jsonl --output data/dev/distractor.jsonl --seed 13
    [ -f data/test/generated.jsonl ] || "$PY" "$EXT/make_distractors.py" \
      --input data/test/clean.jsonl --output data/test/generated.jsonl --seed 29
    [ -d features/train-augmented ] || "$PY" "$EXT/prepare_features.py" --input data/train/augmented.jsonl --output features/train-augmented
    [ -d features/validation ] || "$PY" "$EXT/prepare_features.py" \
      --input data/dev/clean.jsonl --output features/validation
    [ -d features/validation-distractor ] || "$PY" "$EXT/prepare_features.py" --input data/dev/distractor.jsonl --output features/validation-distractor
    ;;
  train)
    name=${2:?run name}; weight=${3:?hard-negative weight}; shift 3
    # Loss on the distractor dev set is for monitoring only (checkpoints are
    # chosen by clean dev loss). Set MONITOR_DISTRACTOR_DEV=1 to log it; it
    # adds about 1.5 minutes per evaluation.
    monitor=()
    [ "${MONITOR_DISTRACTOR_DEV:-0}" = 1 ] && monitor=(--dev-distractor-features features/validation-distractor)
    "$PY" "$EXT/train_hardneg.py" \
      --train-features features/train-augmented \
      --dev-features features/validation \
      ${monitor[@]+"${monitor[@]}"} \
      --hn-weight "$weight" --output-dir "runs/$name" "$@"
    ;;
  eval)
    name=${2:?run name}; model=${3:?model directory}
    out=output/predictions
    mkdir -p "$out" output/scores
    for split in test/clean test/addsent test/addonesent test/generated dev/distractor; do
      tag=$(echo "$split" | tr / -)
      "$PY" code/qa/predict.py --model "$model" --input "data/$split.jsonl" --output "$out/$name-$tag.json"
    done
    "$PY" code/score.py --gold data/test/clean.jsonl --predictions "$out/$name-test-clean.json" \
      | tee "output/scores/$name-test-clean.txt"
    for condition in addsent addonesent; do
      "$PY" code/score-adversarial.py --clean-predictions "$out/$name-test-clean.json" \
        --adv-gold "data/test/$condition.jsonl" --adv-predictions "$out/$name-test-$condition.json" \
        | tee "output/scores/$name-test-$condition.txt"
    done
    "$PY" "$EXT/score_distractor.py" --gold data/test/generated.jsonl \
      --predictions "$out/$name-test-generated.json" --output "output/scores/$name-test-generated.json"
    "$PY" "$EXT/score_distractor.py" --gold data/dev/distractor.jsonl \
      --predictions "$out/$name-dev-distractor.json" --output "output/scores/$name-dev-distractor.json"
    ;;
  *)
    echo "unknown step: $step" >&2; exit 2 ;;
esac
