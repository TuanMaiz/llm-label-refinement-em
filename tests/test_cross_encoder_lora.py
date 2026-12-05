"""Cross-encoder students with LoRA (decision 2026-12-02): config rules, trainable parameters,
and the merged best_model giving the same probabilities as the adapter it came from. CPU only."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from models.cross_encoder_student import CrossEncoderCollator, CrossEncoderDataset, load_cross_encoder
from models.student_config import load_student_config
from tests.test_cross_encoder_student import build_tiny, rows, write_config

LORA = dict(fine_tuning_method="lora", lora_rank=4, lora_alpha=8, lora_dropout=0.0,
            lora_target_modules=["query", "key", "value", "attention.output.dense"])


class CrossEncoderLoraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.model_dir = build_tiny(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def config_path(self, name="lora", **extra):
        path = write_config(self.tmp, self.model_dir, max_len=48, name=name)
        payload = json.loads(path.read_text())
        payload.update(LORA, **extra)
        path.write_text(json.dumps(payload))
        return path

    def test_config_rules(self):
        self.assertEqual(load_student_config(self.config_path()).fine_tuning_method, "lora")
        self.assertEqual(load_student_config(write_config(self.tmp, self.model_dir, name="full")).fine_tuning_method,
                         "full")
        for bad in ({"reranker_instruction": "x"}, {"fine_tuning_method": "qlora"}, {"lora_rank": 0}):
            with self.assertRaises(ValueError):
                load_student_config(self.config_path("bad", **bad))
        path = write_config(self.tmp, self.model_dir, name="full-with-rank")
        payload = json.loads(path.read_text()); payload["lora_rank"] = 8; path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "require fine_tuning_method 'lora'"):
            load_student_config(path)
        for real in ["roberta_base", "roberta_base_wdc", "deberta_v3_base", "deberta_v3_base_wdc"]:
            c = load_student_config(Path(f"configs/students/{real}.json"))
            self.assertEqual((c.fine_tuning_method, c.lora_rank, c.lora_alpha), ("lora", 8, 16))

    def test_only_adapters_and_head_train(self):
        _, model = load_cross_encoder(load_student_config(self.config_path()))
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all("lora_" in n or "classifier" in n for n in trainable))
        self.assertTrue(any("classifier" in n and "lora_" not in n for n in trainable))   # head fully trained
        self.assertFalse([n for n, p in model.named_parameters() if "word_embeddings" in n and p.requires_grad])

    def test_merged_model_matches_adapter(self):
        from experiments.train_student import train_configured_student

        cfg_path = self.config_path("e2e")
        train, val = self.tmp / "train.jsonl", self.tmp / "val.jsonl"
        train.write_text("".join(json.dumps(r) + "\n" for r in rows(24, soft=True)))
        val.write_text("".join(json.dumps(r) + "\n" for r in rows(12)))
        out = self.tmp / "run"
        summary = train_configured_student(student_config=cfg_path, train_targets=train, validation_targets=val,
                                           output_dir=out, batch_size=4, num_epochs=2, learning_rate=1e-2,
                                           warmup_ratio=0.1, seed=1, device="cpu", precision="fp32",
                                           early_stopping_patience=5)
        self.assertEqual(summary["fine_tuning_method"], "lora")
        self.assertIsNotNone(summary["checkpoint_manifest"])
        self.assertTrue((out / "best_adapter/adapter_config.json").exists())
        config = load_student_config(cfg_path)
        tok, merged = load_cross_encoder(config, checkpoint=str(out / "best_model"))
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification
        base = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), num_labels=2)
        adapter = PeftModel.from_pretrained(base, out / "best_adapter")
        batch = CrossEncoderCollator(tok)([CrossEncoderDataset(rows(4), tok, config)[i] for i in range(4)])
        merged.eval(); adapter.eval()
        with torch.no_grad():
            a = merged(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            b = adapter(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
        self.assertFalse(torch.allclose(a, base.__class__.from_pretrained(str(self.model_dir), num_labels=2)(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits, atol=1e-4))


def build_tiny_deberta(tmp: Path, tokenizer_dir: Path) -> Path:
    """Tiny DeBERTa-v2 saved WITHOUT pooler weights, like microsoft/deberta-v3-base."""
    import shutil
    from safetensors.torch import load_file, save_file
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

    out = tmp / "tiny-deberta"
    shutil.copytree(tokenizer_dir, out, ignore=shutil.ignore_patterns("*.safetensors", "config.json"))
    torch.manual_seed(0)
    cfg = DebertaV2Config(vocab_size=64, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                          intermediate_size=32, max_position_embeddings=600, pad_token_id=1, num_labels=2,
                          relative_attention=True, position_buckets=16, max_relative_positions=-1,
                          pos_att_type=["p2c", "c2p"], share_att_key=True, pooler_hidden_size=16, type_vocab_size=0)
    DebertaV2ForSequenceClassification(cfg).save_pretrained(out)
    weights = out / "model.safetensors"
    state = {k: v for k, v in load_file(weights).items() if not k.startswith(("pooler.", "classifier."))}
    save_file(state, weights, metadata={"format": "pt"})
    return out


class DebertaPoolerTest(unittest.TestCase):
    """Regression test for 2026-12-02: DeBERTa's randomly initialized pooler was neither trained
    nor saved, so the merged model got a new random pooler and predicted garbage."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.model_dir = build_tiny_deberta(cls.tmp, build_tiny(cls.tmp))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def config_path(self):
        path = write_config(self.tmp, self.model_dir, max_len=48, name="deb")
        payload = json.loads(path.read_text())
        payload.update(LORA, lora_target_modules=["query_proj", "key_proj", "value_proj", "attention.output.dense"])
        path.write_text(json.dumps(payload))
        return path

    def test_pooler_trained_saved_and_merged(self):
        from experiments.train_student import train_configured_student
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification

        cfg_path = self.config_path()
        config = load_student_config(cfg_path)
        _, model = load_cross_encoder(config)
        self.assertEqual(model.new_modules, ["classifier", "pooler"])
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(any("pooler.modules_to_save" in n for n in trainable))
        with self.assertRaisesRegex(ValueError, "lacks weights"):
            load_cross_encoder(config, checkpoint=str(self.model_dir))     # base model: pooler missing

        train, val = self.tmp / "train.jsonl", self.tmp / "val.jsonl"
        train.write_text("".join(json.dumps(r) + "\n" for r in rows(24)))
        val.write_text("".join(json.dumps(r) + "\n" for r in rows(12)))
        out = self.tmp / "run"
        train_configured_student(student_config=cfg_path, train_targets=train, validation_targets=val,
                                 output_dir=out, batch_size=4, num_epochs=2, learning_rate=1e-2, warmup_ratio=0.1,
                                 seed=1, device="cpu", precision="fp32", early_stopping_patience=5)
        adapter_cfg = json.loads((out / "best_adapter/adapter_config.json").read_text())
        self.assertIn("pooler", adapter_cfg["modules_to_save"])
        tok, merged = load_cross_encoder(config, checkpoint=str(out / "best_model"))   # no missing weights
        torch.manual_seed(123)          # a different random pooler in the fresh base must not matter
        base = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), num_labels=2)
        adapter = PeftModel.from_pretrained(base, out / "best_adapter")
        batch = CrossEncoderCollator(tok)([CrossEncoderDataset(rows(4), tok, config)[i] for i in range(4)])
        merged.eval(); adapter.eval()
        with torch.no_grad():
            a = merged(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            b = adapter(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        self.assertTrue(torch.allclose(a, b, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
