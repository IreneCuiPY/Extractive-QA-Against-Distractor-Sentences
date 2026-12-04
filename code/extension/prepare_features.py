"""Tokenize distractor-augmented JSONL into DistilBERT windows.

Same windowing and answer labels as code/qa/prepare_features.py
(max length 384, stride 128, CLS label when the answer is not in a window),
plus one extra column:

    distractor_mask  1 for context tokens inside the inserted distractor
                     sentence, 0 elsewhere (all zeros for clean rows).

The hard-negative loss in train_hardneg.py uses this mask.

Usage (from the repository root):
    python code/extension/prepare_features.py \
        --input data/train/augmented.jsonl --output features/train-augmented
    python code/extension/prepare_features.py \
        --input data/dev/clean.jsonl --output features/validation
"""
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer", default="distilbert-base-uncased")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    return parser.parse_args()


def answer_tokens(offsets, first, last, char_start, char_end):
    """Token span of [char_start, char_end), or None if not fully in window."""
    if offsets[first][0] > char_start or offsets[last][1] < char_end:
        return None
    start = first
    while start <= last and offsets[start][0] <= char_start:
        start += 1
    start -= 1
    end = last
    while end >= first and offsets[end][1] >= char_end:
        end -= 1
    end += 1
    if not first <= start <= end <= last:
        raise ValueError("Invalid answer-token alignment.")
    return start, end


def main():
    args = parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer

    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists. Keep it, or rename it before rebuilding.")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    assert tokenizer.is_fast
    dataset = load_dataset("json", data_files={"data": str(args.input)})["data"]
    has_distractor = "distractor" in dataset.column_names

    def tokenize_batch(batch):
        encoded = tokenizer(
            batch["question"],
            batch["context"],
            truncation="only_second",
            max_length=args.max_length,
            stride=args.stride,
            padding="max_length",
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )
        sample_mapping = encoded.pop("overflow_to_sample_mapping")
        all_offsets = encoded.pop("offset_mapping")
        starts, ends, masks = [], [], []
        for window, offsets in enumerate(all_offsets):
            input_ids = encoded["input_ids"][window]
            cls_index = input_ids.index(tokenizer.cls_token_id)
            sequence_ids = encoded.sequence_ids(window)
            sample = sample_mapping[window]
            context_tokens = [i for i, s in enumerate(sequence_ids) if s == 1]
            mask = [0] * len(input_ids)
            distractor = batch["distractor"][sample] if has_distractor else None
            if distractor:
                for i in context_tokens:
                    token_start, token_end = offsets[i]
                    if token_end > distractor["start"] and token_start < distractor["end"]:
                        mask[i] = 1
            masks.append(mask)
            answer = batch["answers"][sample][0]
            char_start = answer["answer_start"]
            char_end = char_start + len(answer["text"])
            span = None
            if context_tokens:
                span = answer_tokens(offsets, context_tokens[0], context_tokens[-1], char_start, char_end)
            if span is None:
                starts.append(cls_index)
                ends.append(cls_index)
            else:
                if any(mask[span[0]:span[1] + 1]):
                    raise ValueError("Gold answer overlaps the distractor.")
                starts.append(span[0])
                ends.append(span[1])
        encoded["start_positions"] = starts
        encoded["end_positions"] = ends
        encoded["distractor_mask"] = masks
        return encoded

    features = dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=512,
        remove_columns=dataset.column_names,
        desc=f"Preparing {args.input}",
    )
    features.save_to_disk(str(args.output))
    with_distractor = sum(
        int(batch["distractor_mask"].any(axis=1).sum())
        for batch in features.with_format("numpy", columns=["distractor_mask"]).iter(batch_size=4096)
    )
    print(
        f"{len(dataset)} questions -> {len(features)} windows "
        f"({with_distractor} contain distractor tokens) saved to {args.output}"
    )


if __name__ == "__main__":
    main()
