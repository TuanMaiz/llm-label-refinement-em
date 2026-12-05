"""Train a config-selected compact student for WDC Entity Matching."""
from __future__ import annotations

import argparse
import shutil
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader
from transformers import get_scheduler

from experiments.trainer import Trainer
from models.classification_student import (
    ERClassificationDataset,
    load_sequence_classifier,
    prepare_staged_finetuning,
    unfreeze_last_encoder_layers,
)
from models.generative_reranker_student import (
    ERGenerativeRerankerDataset,
    RerankerDataCollator,
    finalize_lora_checkpoint,
    load_reranker_for_training,
)
from models.seq2seq_student import ERSeq2SeqDataset, load_seq2seq, load_target_rows
from models.student_config import StudentConfig, load_student_config
from utils.torch_runtime import (
    PRECISION_CHOICES,
    resolve_validation_batch_size as resolve_runtime_validation_batch_size,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_model_and_datasets(
    config: StudentConfig,
    train_rows: list[dict],
    validation_rows: list[dict],
    max_input_length: int,
    max_target_length: int,
):
    if config.architecture == "seq2seq":
        tokenizer, model = load_seq2seq(
            config.model_name,
            use_fast=config.tokenizer_use_fast,
            revision=config.model_revision,
        )
        train_dataset = ERSeq2SeqDataset(
            train_rows,
            tokenizer,
            max_input_length,
            max_target_length,
            config.input_truncation,
        )
        validation_dataset = ERSeq2SeqDataset(
            validation_rows,
            tokenizer,
            max_input_length,
            max_target_length,
            config.input_truncation,
        )
        return tokenizer, model, train_dataset, validation_dataset, None
    if config.architecture == "sequence_classification":
        tokenizer, model = load_sequence_classifier(config)
        train_dataset = ERClassificationDataset(
            train_rows,
            tokenizer,
            config.label_to_id,
            max_input_length,
        )
        validation_dataset = ERClassificationDataset(
            validation_rows,
            tokenizer,
            config.label_to_id,
            max_input_length,
        )
        return tokenizer, model, train_dataset, validation_dataset, None
    if config.architecture == "cross_encoder":
        from models.cross_encoder_student import (
            CrossEncoderCollator,
            CrossEncoderDataset,
            load_cross_encoder,
        )

        tokenizer, model = load_cross_encoder(config)
        train_dataset = CrossEncoderDataset(train_rows, tokenizer, config, max_input_length)
        validation_dataset = CrossEncoderDataset(validation_rows, tokenizer, config, max_input_length)
        return tokenizer, model, train_dataset, validation_dataset, CrossEncoderCollator(tokenizer)
    if config.architecture == "generative_reranker":
        tokenizer, model = load_reranker_for_training(config)
        train_dataset = ERGenerativeRerankerDataset(
            train_rows,
            tokenizer,
            config,
            max_input_length,
        )
        validation_dataset = ERGenerativeRerankerDataset(
            validation_rows,
            tokenizer,
            config,
            max_input_length,
        )
        return (
            tokenizer,
            model,
            train_dataset,
            validation_dataset,
            RerankerDataCollator(tokenizer),
        )
    raise ValueError(f"Unsupported student architecture: {config.architecture}")


def train_configured_student(
    student_config: Path,
    train_targets: Path,
    validation_targets: Path,
    output_dir: Path,
    batch_size: int = 4,
    num_epochs: int = 8,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.01,
    warmup_steps: int = 0,
    max_input_length: int | None = None,
    max_target_length: int = 8,
    seed: int = 42,
    device: str | None = None,
    use_wandb: bool = False,
    early_stopping_patience: int = 3,
    validation_batch_size: int | None = None,
    precision: str = "auto",
    warmup_ratio: float = 0.0,
    classifier_head_epochs: int = 2,
    classifier_head_learning_rate: float = 1e-3,
    classifier_encoder_learning_rate: float = 1e-5,
    classifier_unfreeze_last_n_layers: int = 4,
    gradient_accumulation_steps: int = 1,
    resume: bool = False,
) -> dict:
    training_action_started = time.perf_counter()
    config = load_student_config(student_config)
    if max_input_length is None:
        max_input_length = config.max_input_length
    set_seed(seed)
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    resolved_validation_batch_size = resolve_runtime_validation_batch_size(
        resolved_device,
        batch_size,
        validation_batch_size,
        precision,
    )
    train_rows = load_target_rows(train_targets)
    validation_rows = load_target_rows(validation_targets)
    tokenizer, model, train_dataset, validation_dataset, collate_fn = (
        _load_model_and_datasets(
            config,
            train_rows,
            validation_rows,
            max_input_length,
            max_target_length,
        )
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=resolved_validation_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    optimizer_param_groups = None
    checkpoint_metric = "val_loss"
    unfreeze_after_epoch = None
    unfreeze_callback = None
    if config.architecture == "sequence_classification":
        if not 0 <= classifier_head_epochs < num_epochs:
            raise ValueError("classifier_head_epochs must be between 0 and num_epochs - 1")
        optimizer_param_groups = prepare_staged_finetuning(
            model,
            encoder_learning_rate=classifier_encoder_learning_rate,
            head_learning_rate=classifier_head_learning_rate,
        )
        checkpoint_metric = "macro_f1"
        unfreeze_after_epoch = classifier_head_epochs
        unfreeze_callback = lambda: unfreeze_last_encoder_layers(
            model,
            classifier_unfreeze_last_n_layers,
        )
    elif config.architecture in {"generative_reranker", "cross_encoder"}:
        checkpoint_metric = "macro_f1"

    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    optimizer_steps_per_epoch = math.ceil(
        len(train_loader) / gradient_accumulation_steps
    )
    total_training_steps = max(1, optimizer_steps_per_epoch * num_epochs)
    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError("warmup_ratio must be between 0 and 1")
    resolved_warmup_steps = max(
        warmup_steps,
        int(np.ceil(total_training_steps * warmup_ratio)),
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        device=resolved_device,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=resolved_warmup_steps,
        precision=precision,
        wandb_project="distiller-wdc-er" if use_wandb else None,
        optimizer_param_groups=optimizer_param_groups,
        checkpoint_metric=checkpoint_metric,
        unfreeze_after_epoch=unfreeze_after_epoch,
        unfreeze_callback=unfreeze_callback,
        positive_label_id=config.label_to_id.get("match", 1),
        gradient_accumulation_steps=gradient_accumulation_steps,
        best_checkpoint_name=(
            "best_adapter"
            if config.architecture == "generative_reranker"
            or (config.architecture == "cross_encoder" and config.fine_tuning_method == "lora")
            else "best_model"
        ),
    )
    trainer.scheduler = get_scheduler(
        "linear",
        optimizer=trainer.optimizer,
        num_warmup_steps=resolved_warmup_steps,
        num_training_steps=total_training_steps,
    )
    training_device = torch.device(resolved_device)
    if training_device.type == "cuda":
        torch.cuda.synchronize(training_device)
    training_started = time.perf_counter()
    history = trainer.train(
        train_loader=train_loader,
        val_loader=validation_loader,
        num_epochs=num_epochs,
        save_dir=str(output_dir),
        early_stopping_patience=early_stopping_patience,
        resume=resume,
    )
    if training_device.type == "cuda":
        torch.cuda.synchronize(training_device)
    training_wall_seconds = time.perf_counter() - training_started
    checkpoint_manifest = None
    if config.architecture == "generative_reranker":
        merged_dir = output_dir / "best_model"
        if resume and merged_dir.exists() and not (output_dir / "training_summary.json").exists():
            # A previous attempt died during merging; the merge is deterministic, redo it.
            shutil.rmtree(merged_dir)
        checkpoint_manifest = finalize_lora_checkpoint(
            config,
            model,
            tokenizer,
            output_dir,
        )
    elif config.architecture == "cross_encoder" and config.fine_tuning_method == "lora":
        from models.cross_encoder_student import finalize_cross_encoder_lora

        merged_dir = output_dir / "best_model"
        if resume and merged_dir.exists() and not (output_dir / "training_summary.json").exists():
            shutil.rmtree(merged_dir)   # an earlier attempt died while merging; redo it
        checkpoint_manifest = finalize_cross_encoder_lora(config, tokenizer, output_dir)

    summary = {
        "student_id": config.student_id,
        "model_name": config.model_name,
        "model_revision": config.model_revision,
        "architecture": config.architecture,
        "student_config": str(student_config),
        "train_targets": str(train_targets),
        "validation_targets": str(validation_targets),
        "output_dir": str(output_dir),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "validation_batch_size": resolved_validation_batch_size,
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_steps_requested": warmup_steps,
        "warmup_ratio": warmup_ratio,
        "warmup_steps": resolved_warmup_steps,
        "max_input_length": max_input_length,
        "input_truncation": config.input_truncation,
        "max_target_length": max_target_length if config.architecture == "seq2seq" else None,
        "seed": seed,
        "early_stopping_patience": early_stopping_patience,
        "checkpoint_metric": checkpoint_metric,
        "best_validation_loss": trainer.best_val_loss,
        "best_validation_macro_f1": (
            trainer.best_macro_f1
            if config.architecture in {
                "sequence_classification",
                "generative_reranker",
            }
            else None
        ),
        "best_validation_match_f1": (
            trainer.best_same_f1
            if config.architecture in {
                "sequence_classification",
                "generative_reranker",
            }
            else None
        ),
        "decision_threshold": trainer.best_decision_threshold,
        "classifier_head_epochs": (
            classifier_head_epochs if config.architecture == "sequence_classification" else None
        ),
        "classifier_head_learning_rate": (
            classifier_head_learning_rate
            if config.architecture == "sequence_classification"
            else None
        ),
        "classifier_encoder_learning_rate": (
            classifier_encoder_learning_rate
            if config.architecture == "sequence_classification"
            else None
        ),
        "classifier_unfreeze_last_n_layers": (
            classifier_unfreeze_last_n_layers
            if config.architecture == "sequence_classification"
            else None
        ),
        "classifier_unfrozen_encoder_layers": (
            trainer.unfrozen_encoder_layers
            if config.architecture == "sequence_classification"
            else None
        ),
        "classification_pair_truncation": (
            "disabled" if config.architecture == "sequence_classification" else None
        ),
        "reranker_instruction": config.reranker_instruction,
        "reranker_positive_token": config.reranker_positive_token,
        "reranker_negative_token": config.reranker_negative_token,
        "fine_tuning_method": config.fine_tuning_method or ("full" if config.architecture == "cross_encoder" else None),
        "lora_rank": config.lora_rank,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "lora_target_modules": config.lora_target_modules,
        "gradient_checkpointing": config.gradient_checkpointing,
        "checkpoint_manifest": checkpoint_manifest,
        "precision_requested": precision,
        "precision": trainer.precision,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_device_name": (
            torch.cuda.get_device_name(training_device)
            if training_device.type == "cuda"
            else None
        ),
        "training_wall_seconds": training_wall_seconds,
        "training_gpu_hours": training_wall_seconds / 3600.0,
        "training_time_scope": (
            "trainer.train, including epoch validation and checkpointing; "
            "excluding model loading and dataset tokenization"
        ),
        "training_action_wall_seconds": time.perf_counter() - training_action_started,
        "training_action_time_scope": (
            "train_configured_student through merged-checkpoint finalization; "
            "excluding summary serialization"
        ),
        "completed_epochs": len(history["train_loss"]),
        "truncation": (
            {
                "train": train_dataset.stats.to_dict(),
                "validation": validation_dataset.stats.to_dict(),
                "field_token_caps": dict(config.field_token_caps or {}),
                "max_input_length": max_input_length,
            }
            if config.architecture == "cross_encoder"
            else None
        ),
        "best_epoch": trainer.best_epoch,
        "resumed_after_epochs": trainer.resumed_after_epochs,
        "optimizer_steps": trainer.global_step,
        "planned_optimizer_steps": total_training_steps,
        "history": history,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "training_summary.json"
    temporary_summary_path = output_dir / "training_summary.json.tmp"
    temporary_summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_summary_path.replace(summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-config", type=Path, required=True)
    parser.add_argument("--train-targets", type=Path, required=True)
    parser.add_argument("--validation-targets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--validation-batch-size", type=int)
    parser.add_argument("--num-epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--max-input-length", type=int)
    parser.add_argument("--max-target-length", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--precision", choices=PRECISION_CHOICES, default="auto")
    parser.add_argument("--classifier-head-epochs", type=int, default=2)
    parser.add_argument("--classifier-head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--classifier-encoder-learning-rate", type=float, default=1e-5)
    parser.add_argument("--classifier-unfreeze-last-n-layers", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--resume", action="store_true",
                        help="continue from the last finished epoch in OUTPUT_DIR/resume")
    args = parser.parse_args()
    summary = train_configured_student(
        student_config=args.student_config,
        train_targets=args.train_targets,
        validation_targets=args.validation_targets,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        validation_batch_size=args.validation_batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        warmup_ratio=args.warmup_ratio,
        max_input_length=args.max_input_length,
        max_target_length=args.max_target_length,
        seed=args.seed,
        device=args.device,
        use_wandb=args.use_wandb,
        early_stopping_patience=args.early_stopping_patience,
        precision=args.precision,
        classifier_head_epochs=args.classifier_head_epochs,
        classifier_head_learning_rate=args.classifier_head_learning_rate,
        classifier_encoder_learning_rate=args.classifier_encoder_learning_rate,
        classifier_unfreeze_last_n_layers=args.classifier_unfreeze_last_n_layers,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
