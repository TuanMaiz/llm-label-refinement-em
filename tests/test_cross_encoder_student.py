"""Cross-encoder students (D28, D30): soft-target loss, field caps, truncation stats,
dynamic padding, config validation, and train → resume → evaluate end to end.
CPU only; a tiny RoBERTa-style model and word-level tokenizer are built locally."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from models.cross_encoder_student import (
    CrossEncoderCollator,
    CrossEncoderDataset,
    cap_record_fields,
    encode_pairs,
    load_cross_encoder,
)
from models.student_config import load_student_config

WORDS = ("task decide whether record a and b refer to the same real-world entity . : - title "
         "description price brand acme widget gadget pro max mini red blue green big small fast "
         "slow 10 20 30 eur usd <missing> x1 x2 x3 x4 x5 x6 x7 x8 x9").split()


def pair_text(title_a, desc_a, title_b, desc_b):
    return ("Task: decide whether Record A and Record B refer to the same real-world entity.\n\n"
            f"Record A:\n- title: {title_a}\n- description: {desc_a}\n- price: 10\n\n"
            f"Record B:\n- title: {title_b}\n- description: {desc_b}\n- price: 20")


def build_tiny(tmp: Path) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification

    vocab = {t: i for i, t in enumerate(["<s>", "<pad>", "</s>", "<unk>"] + sorted(set(WORDS)))}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.decoder = decoders.WordPiece(prefix="##")
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)])
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>", eos_token="</s>",
                                  sep_token="</s>", cls_token="<s>", pad_token="<pad>", unk_token="<unk>")
    model_dir = tmp / "tiny"
    tok.save_pretrained(model_dir)
    torch.manual_seed(0)
    cfg = RobertaConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=600, pad_token_id=1, num_labels=2)
    RobertaForSequenceClassification(cfg).save_pretrained(model_dir)
    return model_dir


def write_config(tmp: Path, model_dir: Path, caps=None, max_len=64, name="tiny") -> Path:
    payload = {"student_id": "tiny-ce", "model_name": str(model_dir), "architecture": "cross_encoder",
               "tokenizer_use_fast": True, "num_labels": 2, "label_to_id": {"non-match": 0, "match": 1},
               "max_input_length": max_len, "input_truncation": True}
    if caps:
        payload["field_token_caps"] = caps
    path = tmp / f"{name}.json"
    path.write_text(json.dumps(payload))
    return path


def rows(n, long_desc=False, soft=False):
    out = []
    colours = ["red", "blue", "green"]
    for i in range(n):
        match = i % 2 == 0
        desc_a = " ".join(["fast"] * (40 if long_desc and i % 3 == 0 else 3))
        desc_b = "<missing>" if i % 4 == 1 else "slow small"
        title_a = f"acme widget {colours[i % 3]}"
        title_b = title_a if match else f"acme gadget {colours[(i + 1) % 3]}"
        row = {"pair_id": f"p{i}", "label": int(match), "target_text": "match" if match else "non-match",
               "input_text": pair_text(title_a, desc_a, title_b, desc_b)}
        if soft and i % 5 == 0:
            row["soft_target"] = 0.6
        out.append(row)
    return out


class CrossEncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.model_dir = build_tiny(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def config(self, caps=None, max_len=64):
        return load_student_config(write_config(self.tmp, self.model_dir, caps, max_len))

    def test_config_validation(self):
        with self.assertRaisesRegex(ValueError, "at most 512"):
            load_student_config(write_config(self.tmp, self.model_dir, max_len=1024, name="big"))
        bad = json.loads(write_config(self.tmp, self.model_dir, name="b2").read_text())
        bad.update(architecture="generative_reranker", field_token_caps={"description": 5})
        (self.tmp / "b3.json").write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            load_student_config(self.tmp / "b3.json")
        for real in ["roberta_base", "roberta_base_wdc", "deberta_v3_base", "deberta_v3_base_wdc"]:
            c = load_student_config(Path(f"configs/students/{real}.json"))
            self.assertEqual((c.architecture, c.max_input_length, c.input_truncation), ("cross_encoder", 512, True))
        self.assertEqual(load_student_config(Path("configs/students/roberta_base_wdc.json")).field_token_caps,
                         {"description": 128})
        self.assertIsNone(load_student_config(Path("configs/students/roberta_base.json")).field_token_caps)

    def test_cap_only_touches_capped_field(self):
        tok, _ = load_cross_encoder(self.config())
        record = "Record A:\n- title: acme widget red blue\n- description: " + " ".join(["fast"] * 10) + "\n- price: 10"
        from models.cross_encoder_student import TruncationStats
        stats = TruncationStats()
        capped = cap_record_fields(record, tok, {"description": 4}, stats)
        self.assertIn("- title: acme widget red blue", capped)
        self.assertIn("- description: fast fast fast fast\n", capped)
        self.assertIn("- price: 10", capped)
        self.assertEqual((stats.capped_values, stats.removed_value_tokens), ({"description": 1}, {"description": 6}))
        missing = "Record A:\n- description: <missing>"
        self.assertEqual(cap_record_fields(missing, tok, {"description": 1}), missing)

    def test_caps_remove_overflow_and_longest_first_keeps_record_b(self):
        cfg = self.config(max_len=48)
        tok, _ = load_cross_encoder(cfg)
        data = rows(6, long_desc=True)
        _, uncapped = encode_pairs(data, tok, 48, {})
        _, capped = encode_pairs(data, tok, 48, {"description": 3})
        self.assertGreater(uncapped.pairs_over_limit_after_caps, 0)
        self.assertEqual(capped.pairs_over_limit_after_caps, 0)
        encoded, _ = encode_pairs(data, tok, 48, {})
        sep = tok.convert_tokens_to_ids("</s>")
        for item in encoded:
            self.assertLessEqual(len(item["input_ids"]), 48)
            ids = item["input_ids"]
            second = ids[ids.index(sep) + 2:]          # tokens of record B
            self.assertIn(tok.convert_tokens_to_ids("acme"), second)    # record B's title kept

    def test_soft_targets_and_collator(self):
        cfg = self.config()
        tok, _ = load_cross_encoder(cfg)
        ds = CrossEncoderDataset(rows(10, soft=True), tok, cfg)
        self.assertEqual(ds.labels[0], [0.4, 0.6])           # soft: [non-match, match]
        self.assertEqual(ds.labels[1], 0)
        coll = CrossEncoderCollator(tok)
        hard = coll([ds[1], ds[2]])
        self.assertEqual(hard["labels"].dtype, torch.long)
        mixed = coll([ds[0], ds[1]])
        self.assertEqual(mixed["labels"].dtype, torch.float32)
        self.assertEqual(mixed["labels"][1].tolist(), [1.0, 0.0])
        lengths = [len(ds[i]["input_ids"]) for i in range(2)]
        self.assertEqual(hard["input_ids"].shape[1], max(len(ds[1]["input_ids"]), len(ds[2]["input_ids"])))

    def test_loss_is_two_class_cross_entropy_not_bce(self):
        cfg = self.config()
        tok, model = load_cross_encoder(cfg)
        with torch.no_grad():                       # non-trivial logits (at 0, CE and BCE coincide)
            head = model.classifier.classifier.out_proj
            head.weight.normal_(0, 5.0)
            head.bias.copy_(torch.tensor([1.5, -2.0]))
        coll = CrossEncoderCollator(tok)
        ds = CrossEncoderDataset(rows(4, soft=True), tok, cfg)
        batch = coll([ds[0], ds[1]])
        out = model(**batch)
        logits = model.classifier(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        expected = -(batch["labels"] * F.log_softmax(logits.float(), -1)).sum(-1).mean()
        self.assertTrue(torch.allclose(out.loss, expected, atol=1e-6))
        bce = F.binary_cross_entropy_with_logits(logits.float(), batch["labels"])
        self.assertFalse(torch.allclose(out.loss, bce, atol=1e-4))
        self.assertTrue(all(p.requires_grad for p in model.parameters()))   # full fine-tuning

    def test_train_resume_evaluate_end_to_end(self):
        from experiments.evaluate_student import cross_encoder_predictions
        from experiments.train_student import train_configured_student

        cfg_path = write_config(self.tmp, self.model_dir, {"description": 3}, 48, name="e2e")
        train, val = self.tmp / "train.jsonl", self.tmp / "val.jsonl"
        train.write_text("".join(json.dumps(r) + "\n" for r in rows(24, long_desc=True, soft=True)))
        val.write_text("".join(json.dumps(r) + "\n" for r in rows(12, long_desc=True)))
        common = dict(student_config=cfg_path, train_targets=train, validation_targets=val, batch_size=4,
                      num_epochs=3, learning_rate=1e-3, warmup_ratio=0.1, seed=1, device="cpu",
                      precision="fp32", early_stopping_patience=5)
        full = train_configured_student(output_dir=self.tmp / "full", **common)
        self.assertEqual(full["completed_epochs"], 3)
        self.assertEqual(full["fine_tuning_method"], "full")
        trunc = full["truncation"]
        self.assertEqual(trunc["field_token_caps"], {"description": 3})
        self.assertGreater(trunc["train"]["capped_values"]["description"], 0)
        self.assertEqual(trunc["train"]["pairs_over_limit_after_caps"], 0)
        # interrupted after epoch 2 → resume gives the same history
        import experiments.trainer as tr
        original = tr.Trainer.train_epoch
        def crash(self, loader, epoch, *a, **k):
            if epoch == 3:
                raise RuntimeError("crash")
            return original(self, loader, epoch, *a, **k)
        tr.Trainer.train_epoch = crash
        try:
            with self.assertRaises(RuntimeError):
                train_configured_student(output_dir=self.tmp / "resumed", **common)
        finally:
            tr.Trainer.train_epoch = original
        resumed = train_configured_student(output_dir=self.tmp / "resumed", resume=True, **common)
        self.assertEqual(resumed["history"], full["history"])
        self.assertEqual(resumed["resumed_after_epochs"], [2])
        # evaluation uses the saved best checkpoint, its threshold and the same caps
        metrics = cross_encoder_predictions(load_student_config(cfg_path), self.tmp / "full" / "best_model",
                                            val, self.tmp / "pred.jsonl", batch_size=4, max_input_length=48,
                                            device="cpu", precision="fp32")
        preds = [json.loads(l) for l in (self.tmp / "pred.jsonl").read_text().splitlines()]
        self.assertEqual(len(preds), 12)
        self.assertEqual(metrics["truncation"]["pairs_over_limit_after_caps"], 0)
        threshold = json.loads((self.tmp / "full" / "decision_threshold.json").read_text())["decision_threshold"]
        self.assertEqual(metrics["decision_threshold"], threshold)
        for p in preds:
            self.assertEqual(p["prediction"], int(p["match_probability"] >= threshold))


if __name__ == "__main__":
    unittest.main()
