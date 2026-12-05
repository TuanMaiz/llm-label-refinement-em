"""Cross-encoder students (D28): RoBERTa-base and DeBERTa-v3-base with a 2-class head.

Differences from the legacy ``sequence_classification`` path (ModernBERT, July 2026):

* **Loss computed here, not by Hugging Face.** The classifier is called without
  labels; ``F.cross_entropy(logits, targets)`` accepts class IDs and class-probability
  rows alike, so hard labels and soft targets (arm S) use the same 2-class
  cross-entropy as the generative reranker. (HF would switch to multi-label BCE for
  float labels.)
* **512-token budget with a per-record field cap (D30).** Before tokenization, the
  value of each capped field (WDC: ``description`` at 128 tokens) is cut to its first
  N tokens in each record; the two records go in as two segments with
  ``longest_first`` truncation as a safety net, so record B is never dropped.
  Truncation statistics are recorded per dataset.
* **Dynamic padding** per batch instead of padding every pair to a fixed length.
* **Full fine-tuning**: every parameter trainable from the start (the optimizer is
  built by the caller with one learning rate).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import SimpleNamespace

from models.classification_student import split_serialized_pair
from models.generative_reranker_student import soft_target_label
from models.student_config import StudentConfig

FIELD_LINE = re.compile(r"^(- )([^:\n]+)(: )(.*)$")


@dataclass
class TruncationStats:
    """Counts reported per dataset (D30)."""

    pairs: int = 0
    records: int = 0
    capped_values: dict[str, int] = field(default_factory=dict)
    removed_value_tokens: dict[str, int] = field(default_factory=dict)
    pairs_over_limit_after_caps: int = 0
    longest_pair_after_caps: int = 0

    def to_dict(self) -> dict:
        return {
            "pairs": self.pairs,
            "records": self.records,
            "capped_values": dict(self.capped_values),
            "capped_value_share_of_records": {
                name: count / self.records if self.records else 0.0
                for name, count in self.capped_values.items()
            },
            "removed_value_tokens": dict(self.removed_value_tokens),
            "pairs_over_limit_after_caps": self.pairs_over_limit_after_caps,
            "longest_pair_after_caps": self.longest_pair_after_caps,
        }


def cap_record_fields(record: str, tokenizer, caps: dict[str, int], stats: TruncationStats | None = None) -> str:
    """Cut the value of each capped ``- field: value`` line to its first N tokens."""
    if not caps:
        return record
    lines = record.split("\n")
    for index, line in enumerate(lines):
        match = FIELD_LINE.match(line)
        if not match or match.group(2) not in caps:
            continue
        name, value = match.group(2), match.group(4)
        if value == "<missing>":
            continue
        tokens = tokenizer.tokenize(value)
        cap = caps[name]
        if len(tokens) <= cap:
            continue
        kept = tokenizer.convert_tokens_to_string(tokens[:cap]).strip()
        lines[index] = f"{match.group(1)}{name}{match.group(3)}{kept}"
        if stats is not None:
            stats.capped_values[name] = stats.capped_values.get(name, 0) + 1
            stats.removed_value_tokens[name] = stats.removed_value_tokens.get(name, 0) + len(tokens) - cap
    return "\n".join(lines)


def encode_pairs(rows: list[dict], tokenizer, max_input_length: int, caps: dict[str, int]):
    """Token IDs per pair (no padding) plus truncation statistics."""
    stats = TruncationStats()
    encoded = []
    for row in rows:
        record_a, record_b = split_serialized_pair(str(row["input_text"]))
        record_a = cap_record_fields(record_a, tokenizer, caps, stats)
        record_b = cap_record_fields(record_b, tokenizer, caps, stats)
        full_length = len(tokenizer(record_a, record_b, truncation=False)["input_ids"])
        stats.pairs += 1
        stats.records += 2
        stats.longest_pair_after_caps = max(stats.longest_pair_after_caps, full_length)
        if full_length > max_input_length:
            stats.pairs_over_limit_after_caps += 1
        encoded.append(tokenizer(record_a, record_b, truncation="longest_first", max_length=max_input_length))
    return encoded, stats


def _hard_label(row: dict, label_to_id: dict[str, int]) -> int:
    from models.classification_student import target_label

    return target_label(row, label_to_id)


class CrossEncoderDataset:
    """Pairs for training/validation: token IDs plus a hard label or a soft target."""

    def __init__(self, rows: list[dict], tokenizer, config: StudentConfig, max_input_length: int | None = None):
        self.rows = rows
        self.max_input_length = max_input_length or config.max_input_length
        self.encoded, self.stats = encode_pairs(rows, tokenizer, self.max_input_length, dict(config.field_token_caps or {}))
        self.labels = []
        for row in rows:
            soft = soft_target_label(row, config.label_to_id)
            self.labels.append(soft if soft is not None else _hard_label(row, config.label_to_id))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        item = {key: list(value) for key, value in self.encoded[index].items() if key in ("input_ids", "attention_mask")}
        item["labels"] = self.labels[index]
        return item


class CrossEncoderPredictionDataset(CrossEncoderDataset):
    """Same encoding as training; labels are ignored for prediction."""

    def __init__(self, rows: list[dict], tokenizer, config: StudentConfig, max_input_length: int | None = None):
        self.rows = rows
        self.max_input_length = max_input_length or config.max_input_length
        self.encoded, self.stats = encode_pairs(rows, tokenizer, self.max_input_length, dict(config.field_token_caps or {}))
        self.labels = [0] * len(rows)

    def __getitem__(self, index: int) -> dict:
        return {key: list(value) for key, value in self.encoded[index].items() if key in ("input_ids", "attention_mask")}


class CrossEncoderCollator:
    """Pad each batch to its own longest pair; soft targets make float [N, 2] labels."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict]) -> dict:
        import torch

        labels = [feature["labels"] for feature in features] if "labels" in features[0] else None
        batch = self.tokenizer.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features],
            padding=True,
            return_tensors="pt",
        )
        if labels is not None:
            if any(isinstance(label, list) for label in labels):
                rows = []
                for label in labels:
                    if isinstance(label, list):
                        rows.append(label)
                    else:
                        one_hot = [0.0, 0.0]
                        one_hot[int(label)] = 1.0
                        rows.append(one_hot)
                batch["labels"] = torch.tensor(rows, dtype=torch.float32)
            else:
                batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch


def _module():
    import torch
    from torch import nn
    import torch.nn.functional as F

    class CrossEncoderClassifier(nn.Module):
        """Wraps an HF sequence classifier; the loss is computed here (see module doc)."""

        def __init__(self, classifier):
            super().__init__()
            self.classifier = classifier

        def forward(self, input_ids, attention_mask, labels=None):
            logits = self.classifier(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = None
            if labels is not None:
                loss = F.cross_entropy(logits.float(), labels)
            return SimpleNamespace(loss=loss, logits=logits)

        def save_pretrained(self, path, **kwargs):
            # LoRA: PEFT writes the adapter and the trainable head (modules_to_save).
            self.classifier.save_pretrained(path, **kwargs)

    return CrossEncoderClassifier


def _new_modules(missing_keys) -> list[str]:
    """Top-level modules whose weights are not in the checkpoint (randomly initialized)."""
    return sorted({key.split(".")[0] for key in missing_keys})


def load_cross_encoder(config: StudentConfig, checkpoint: str | None = None):
    """Tokenizer and wrapped classifier.

    Training (no checkpoint): full fine-tuning makes every parameter trainable. LoRA attaches
    adapters to ``lora_target_modules``; every module the pretrained checkpoint does not
    provide (randomly initialized: RoBERTa's ``classifier``; DeBERTa's ``pooler`` and
    ``classifier``) is trained and saved with the adapter (``modules_to_save``), so the merged
    ``best_model`` is the model that was validated. Evaluation loads the standalone
    ``best_model`` and refuses a checkpoint with missing weights.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = checkpoint or config.model_name
    revision = None if checkpoint else config.model_revision
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=config.tokenizer_use_fast, revision=revision)
    classifier, info = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=2,
        label2id=config.label_to_id,
        id2label=config.id_to_label,
        revision=revision,
        output_loading_info=True,
    )
    new_modules = _new_modules(info.get("missing_keys", []))
    if checkpoint is not None:
        if new_modules:
            raise ValueError(f"checkpoint {checkpoint} lacks weights for {new_modules}; they would be random")
        return tokenizer, _module()(classifier)
    if config.fine_tuning_method == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        if classifier.base_model_prefix in new_modules:
            # e.g. a checkpoint lacking encoder weights: training it all would silently be full fine-tuning
            raise ValueError(f"the encoder itself has missing weights: {info['missing_keys'][:5]}")

        classifier = get_peft_model(classifier, LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.lora_target_modules or ()),
            modules_to_save=new_modules,
            bias="none",
        ))
        frozen_new = sorted({
            name for name, parameter in classifier.named_parameters()
            if not parameter.requires_grad and "original_module" not in name
            and any(f"{module}." in name for module in new_modules)
        })
        if frozen_new:
            raise ValueError(f"randomly initialized weights would stay frozen: {frozen_new[:5]}")
        model = _module()(classifier)
        model.new_modules = new_modules
        return tokenizer, model
    model = _module()(classifier)
    for parameter in model.parameters():
        parameter.requires_grad = True
    return tokenizer, model


def finalize_cross_encoder_lora(config: StudentConfig, tokenizer, output_dir) -> dict:
    """Merge the selected best adapter (and its head) into a standalone ``best_model``."""
    import json
    import shutil
    from pathlib import Path

    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification
    from utils.checkpoint_manifest import write_checkpoint_manifest

    output_dir = Path(output_dir)
    adapter_dir, merged_dir = output_dir / "best_adapter", output_dir / "best_model"
    temporary_dir = output_dir / "best_model.tmp"
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Best LoRA adapter is incomplete: {adapter_dir}")
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    if merged_dir.exists():
        raise FileExistsError(f"Refusing to replace existing merged checkpoint: {merged_dir}")
    base = AutoModelForSequenceClassification.from_pretrained(
        config.model_name, num_labels=2, label2id=config.label_to_id, id2label=config.id_to_label,
        revision=config.model_revision)
    adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text())
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload(safe_merge=True)
    merged.save_pretrained(temporary_dir, safe_serialization=True)
    tokenizer.save_pretrained(temporary_dir)
    threshold = output_dir / "decision_threshold.json"
    if not threshold.is_file():
        raise FileNotFoundError(f"Selected threshold is missing: {threshold}")
    shutil.copy2(threshold, temporary_dir / threshold.name)
    temporary_dir.replace(merged_dir)
    return write_checkpoint_manifest(output_dir, {
        "model_name": config.model_name,
        "model_revision": config.model_revision,
        "fine_tuning_method": "lora",
        "adapter_checkpoint": "best_adapter",
        "merged_checkpoint": "best_model",
        "decision_threshold": f"best_model/{threshold.name}",
        "standalone_merged_model": True,
        "modules_to_save": adapter_config.get("modules_to_save"),
    })
