"""Fine-tune DistilBERT on distractor-augmented data with a hard-negative loss.

Loss for each window:

    L = L_QA + lambda * (H_start + H_end) / 2
    H_start = -log(1 - P_start(distractor))

L_QA is the usual start/end cross-entropy. P_start(distractor) is the total
softmax probability that the model puts on start positions inside the
inserted distractor sentence (likewise for the end). H is averaged over the
windows that contain distractor tokens; clean windows add nothing. With
--hn-weight 0 this is plain data augmentation.

All other settings match the strong baseline (code/qa/train.py): lr 3e-5,
batch 4 x 4 accumulation, 2 epochs, warmup 500, weight decay 0.01, seed 42,
evaluation and checkpoints every 500 steps, best checkpoint by clean
development loss.

Usage (from the repository root):
    python code/extension/train_hardneg.py \
        --train-features features/train-augmented \
        --dev-features features/validation \
        --dev-distractor-features features/validation-distractor \
        --hn-weight 1.0 --output-dir runs/augment-hn1
Resume after a Colab disconnect:
    python code/extension/train_hardneg.py ... \
        --resume-from-checkpoint runs/augment-hn1/checkpoint-3000
Smoke test (tiny subset, 10 steps):
    python code/extension/train_hardneg.py ... --smoke-test
"""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import time_ns


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--dev-features", type=Path, required=True, help="Clean development windows (checkpoint selection).")
    parser.add_argument("--dev-distractor-features", type=Path, help="Optional development windows with distractors (monitoring only).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hn-weight", type=float, default=1.0, help="lambda; 0 = augmentation only.")
    parser.add_argument("--init-model", default="distilbert-base-uncased", help="Pretrained model or a fine-tuned checkpoint to start from.")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--bf16", action="store_true", help="Faster on L4/A100; the baseline used full precision.")
    args = parser.parse_args()
    if args.hn_weight < 0:
        parser.error("--hn-weight must be nonnegative.")
    return args


def hard_negative_loss(logits, attention_mask, distractor_mask):
    """Mean of -log(1 - P(distractor)) over windows that contain a distractor."""
    import torch

    logits = logits.float().masked_fill(attention_mask == 0, torch.finfo(torch.float32).min)
    log_probs = torch.log_softmax(logits, dim=-1)
    in_distractor = distractor_mask.bool()
    log_p_distractor = torch.logsumexp(log_probs.masked_fill(~in_distractor, float("-inf")), dim=-1)
    p_distractor = log_p_distractor.exp().clamp(max=1 - 1e-6)
    has = in_distractor.any(dim=-1)
    if not has.any():
        return logits.new_zeros(())
    return -torch.log1p(-p_distractor[has]).mean()


def relocate_best_checkpoint(checkpoint, output):
    """Point the resumed state's best checkpoint at this run directory.

    trainer_state.json stores the best checkpoint as an absolute path. When the
    run folder is mounted at a different path (another Colab account or
    machine), Trainer finds nothing there and forgets the best checkpoint, so
    checkpoint rotation may delete it and it is not reloaded at the end. If a
    checkpoint with the same name exists in this run directory, rewrite the
    path in the checkpoint's trainer_state.json before training resumes.
    """
    state_path = checkpoint / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    best = state.get("best_model_checkpoint")
    if not best or Path(best).is_dir():
        return
    moved = output / Path(best).name
    if not moved.is_dir():
        print(f"WARNING: best checkpoint {best} not found; Trainer will ignore it.", flush=True)
        return
    state["best_model_checkpoint"] = str(moved)
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Best checkpoint relocated: {best} -> {moved}", flush=True)


def main():
    args = parse_args()
    import torch
    from datasets import load_from_disk
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        default_data_collator,
        set_seed,
    )

    set_seed(42)

    class HardNegativeTrainer(Trainer):
        def __init__(self, *trainer_args, hn_weight=1.0, **kwargs):
            super().__init__(*trainer_args, **kwargs)
            self.hn_weight = hn_weight
            self._hn_total = 0.0
            self._hn_steps = 0

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            distractor_mask = inputs.pop("distractor_mask", None)
            outputs = model(**inputs)
            loss = outputs.loss
            if distractor_mask is not None:
                hn = (
                    hard_negative_loss(outputs.start_logits, inputs["attention_mask"], distractor_mask)
                    + hard_negative_loss(outputs.end_logits, inputs["attention_mask"], distractor_mask)
                ) / 2
                if model.training:
                    self._hn_total += float(hn.detach())
                    self._hn_steps += 1
                if self.hn_weight > 0:
                    loss = loss + self.hn_weight * hn
            return (loss, outputs) if return_outputs else loss

        def log(self, logs, *log_args, **log_kwargs):
            if "loss" in logs and self._hn_steps:
                logs["hard_negative_loss"] = self._hn_total / self._hn_steps
                self._hn_total, self._hn_steps = 0.0, 0
            super().log(logs, *log_args, **log_kwargs)

    output = args.output_dir.resolve()
    checkpoint = args.resume_from_checkpoint.resolve() if args.resume_from_checkpoint else None
    if output.exists() and any(output.iterdir()) and checkpoint is None:
        raise FileExistsError(f"{output} is not empty. Choose a new directory or pass --resume-from-checkpoint.")
    if checkpoint is not None:
        relocate_best_checkpoint(checkpoint, output)

    train = load_from_disk(str(args.train_features))
    eval_sets = {"clean": load_from_disk(str(args.dev_features))}
    if args.dev_distractor_features:
        eval_sets["distractor"] = load_from_disk(str(args.dev_distractor_features))
    required = {"input_ids", "attention_mask", "start_positions", "end_positions"}
    for name, dataset in [("train", train), *eval_sets.items()]:
        missing = required - set(dataset.column_names)
        if missing:
            raise ValueError(f"{name} features are missing columns: {sorted(missing)}")
    if "distractor_mask" not in train.column_names and args.hn_weight > 0:
        raise ValueError("Training features have no distractor_mask; build them with code/extension/prepare_features.py.")
    # The clean dev windows from code/qa/prepare_features.py have no mask;
    # drop the mask from dev sets so every eval batch has the same columns.
    eval_sets = {
        name: d.remove_columns([c for c in d.column_names if c == "distractor_mask"]) if name == "clean" else d
        for name, d in eval_sets.items()
    }
    if args.smoke_test:
        train = train.shuffle(seed=0).select(range(min(160, len(train))))
        eval_sets = {name: d.select(range(min(64, len(d)))) for name, d in eval_sets.items()}

    model_source = str(checkpoint) if checkpoint else args.init_model
    tokenizer = AutoTokenizer.from_pretrained(model_source, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_source)
    training_args = TrainingArguments(
        output_dir=str(output),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        max_steps=10 if args.smoke_test else -1,
        weight_decay=0.01,
        warmup_steps=0 if args.smoke_test else 500,
        optim="adamw_torch",
        eval_strategy="steps",
        eval_steps=5 if args.smoke_test else 500,
        save_strategy="steps",
        save_steps=5 if args.smoke_test else 500,
        logging_steps=1 if args.smoke_test else 50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_clean_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        remove_unused_columns=False,  # keep distractor_mask
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        bf16=args.bf16,
        fp16=False,
        report_to="none",
        seed=42,
        data_seed=42,
    )
    trainer = HardNegativeTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=eval_sets,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        hn_weight=args.hn_weight,
    )

    output.mkdir(parents=True, exist_ok=True)
    run_config = {
        "train_features": str(args.train_features.resolve()),
        "eval_features": {name: str(path) for name, path in [("clean", args.dev_features), ("distractor", args.dev_distractor_features)] if path},
        "hn_weight": args.hn_weight,
        "init_model": args.init_model,
        "resume_from_checkpoint": str(checkpoint) if checkpoint else None,
        "train_windows": len(train),
        "train_windows_with_distractor": None,
        "smoke_test": args.smoke_test,
        "versions": {p: version(p) for p in ["torch", "transformers", "datasets", "accelerate"]},
        "training_arguments": training_args.to_dict(),
    }
    if "distractor_mask" in train.column_names:
        run_config["train_windows_with_distractor"] = sum(
            int(batch["distractor_mask"].any(axis=1).sum())
            for batch in train.with_format("numpy", columns=["distractor_mask"]).iter(batch_size=4096)
        )
    (output / f"run_config_{time_ns()}.json").write_text(json.dumps(run_config, indent=2, default=str) + "\n", encoding="utf-8")

    print("Training device:", training_args.device, flush=True)
    print("Training windows:", len(train), "with distractor:", run_config["train_windows_with_distractor"], flush=True)
    print("Hard-negative weight:", args.hn_weight, flush=True)

    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    best = output / "best-model"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))
    trainer.save_state()
    trainer.save_metrics("train", result.metrics)
    print("Best checkpoint:", trainer.state.best_model_checkpoint)
    print("Best clean development loss:", trainer.state.best_metric)
    print("Saved model:", best)


if __name__ == "__main__":
    main()
