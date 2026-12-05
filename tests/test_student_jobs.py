"""Cross-encoder jobs (D28): per-student OOF -> merge, arm runs, skip-when-done, packaging, S bundle
identity. CPU only, tiny locally built model; real training through the CLI modules."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from experiments import student_jobs as jobs
from experiments.wdc_qwen_oof import merge_oof_predictions
from supervision import build_soft_target_dataset as soft
from supervision.prepare_oof_folds import build_oof_folds
from tests.test_cross_encoder_student import build_tiny, write_config

STUDENT = "tiny-ce"
TINY_RECIPE = {"batch_size": 4, "validation_batch_size": 8, "num_epochs": 2, "learning_rate": "1e-3",
               "weight_decay": "0.01", "warmup_ratio": "0.1", "early_stopping_patience": 3, "max_input_length": 64}


def text(i: int) -> str:
    colour = ["red", "blue", "green"][i % 3]
    other = colour if i % 2 == 0 else "big"
    return (f"Task: decide whether Record A and Record B refer to the same real-world entity.\n\n"
            f"Record A:\n- title: acme widget {colour}\n- description: fast\n\n"
            f"Record B:\n- title: acme widget {other}\n- description: slow")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class RecordingRunner(jobs.Runner):
    def __init__(self):
        super().__init__(device="cpu", recipe=TINY_RECIPE, precision="fp32")
        self.commands = []

    def run(self, command, log):
        self.commands.append(command)
        super().run(command, log)


class StudentJobsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = cls.tmp = Path(cls._tmp.name)
        model_dir = build_tiny(tmp)
        config_path = write_config(tmp, model_dir, max_len=64, name="tiny-ce")
        payload = json.loads(config_path.read_text())       # LoRA, as decided 2026-12-02
        payload.update(fine_tuning_method="lora", lora_rank=4, lora_alpha=8, lora_dropout=0.0,
                       lora_target_modules=["query", "key", "value", "attention.output.dense"])
        config_path.write_text(json.dumps(payload))
        config = str(config_path)
        ids = [f"pair-{i:02d}" for i in range(15)]
        write_jsonl(tmp / "inputs.jsonl", [{"pair_id": p, "input_text": text(i)} for i, p in enumerate(ids)])
        with (tmp / "majority.csv").open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["pair_id", "result"])
            writer.writerows((p, "match" if i % 2 == 0 else "non_match") for i, p in enumerate(ids))
        build_oof_folds(inputs_path=tmp / "inputs.jsonl", majority_path=tmp / "majority.csv",
                        output_dir=tmp / "oof", dataset_id="wdc_products_80cc_small_100un",
                        expected_count=15, validation_percent=20)
        labelled = [{"pair_id": f"s-{i}", "label": int(i % 2 == 0),
                     "target_text": "match" if i % 2 == 0 else "non-match", "input_text": text(i)} for i in range(12)]
        write_jsonl(tmp / "gold.jsonl", labelled)
        write_jsonl(tmp / "val.jsonl", labelled[:8])
        write_jsonl(tmp / "test.jsonl", labelled[4:])
        (tmp / "gold-manifest.json").write_text("{}")
        cls.saved = (jobs.STUDENTS, jobs.DATASETS)
        jobs.STUDENTS = {STUDENT: {"config": config, "wdc_config": config, "precision": "fp32"}}
        jobs.DATASETS = {"wdc": {"oof_dir": str(tmp / "oof"), "count": 15, "refinement": str(tmp / "refinement"),
                                 "validation": str(tmp / "val.jsonl"), "test": str(tmp / "test.jsonl"),
                                 "materialize_test": None,
                                 "G": (str(tmp / "gold.jsonl"), str(tmp / "gold-manifest.json")),
                                 "A": (str(tmp / "gold.jsonl"), str(tmp / "gold-manifest.json"))}}
        cls.out = tmp / "students"

    @classmethod
    def tearDownClass(cls):
        jobs.STUDENTS, jobs.DATASETS = cls.saved
        cls._tmp.cleanup()

    def test_1_oof_trains_three_folds_merges_per_student_and_skips_when_done(self):
        runner = RecordingRunner()
        root = jobs.step_oof(runner, self.out, "wdc", STUDENT)
        self.assertEqual(len(runner.commands), 6)                         # 3 x (train, held-out)
        self.assertTrue(all("--resume" in c for c in runner.commands if "experiments.train_student" in c))
        summary = json.loads((root / "oof_summary.json").read_text())
        self.assertEqual((summary["student_id"], summary["row_count"]), (STUDENT, 15))
        with (root / "oof_predictions.csv").open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 15)
        again = RecordingRunner()
        jobs.step_oof(again, self.out, "wdc", STUDENT)
        self.assertEqual(again.commands, [])                              # everything done -> nothing reruns
        archive = jobs.package_oof(root)
        names = zipfile.ZipFile(archive).namelist()
        self.assertIn(f"wdc/{STUDENT}/oof/oof_predictions.csv", names)
        self.assertFalse([n for n in names if "best_model" in n or "/resume/" in n])
        self.assertFalse([n for n in names if n.endswith(".safetensors") and "/best_adapter/" not in n])

    def test_2_arm_trains_validates_tests_once_and_packages_without_weights(self):
        runner = RecordingRunner()
        out = jobs.step_arm(runner, self.out, "wdc", STUDENT, "G", 43)
        self.assertEqual(out.name, "arm-G-seed43")
        splits = [c[c.index("--split") + 1] for c in runner.commands if "--split" in c]
        self.assertEqual(splits, ["validation", "test"])
        train = next(c for c in runner.commands if "experiments.train_student" in c)
        self.assertEqual(train[train.index("--seed") + 1], "43")
        self.assertEqual(train[train.index("--precision") + 1], "fp32")
        archive = out.parent / f"wdc_{STUDENT}_arm-G-seed43.zip"
        names = zipfile.ZipFile(archive).namelist()
        for wanted in ("test-metrics.json", "validation-predictions.jsonl", "run/training_summary.json",
                       "run/decision_threshold.json", "inputs.json"):
            self.assertIn(f"wdc/{STUDENT}/arm-G-seed43/{wanted}", names)
        self.assertFalse([n for n in names if "best_model" in n or "/resume/" in n])
        self.assertIn(f"wdc/{STUDENT}/arm-G-seed43/run/best_adapter/adapter_model.safetensors", names)
        summary = json.loads((out / "run/training_summary.json").read_text())
        self.assertEqual((summary["fine_tuning_method"], summary["learning_rate"]), ("lora", 1e-3))
        self.assertTrue((out / "run/best_model/decision_threshold.json").exists())   # merged standalone model
        before = (out / "test-predictions.jsonl").read_bytes()
        again = RecordingRunner()
        jobs.step_arm(again, self.out, "wdc", STUDENT, "G", 43)
        self.assertEqual(again.commands, [])                              # test runs once per frozen arm
        self.assertEqual((out / "test-predictions.jsonl").read_bytes(), before)
        lines = jobs.status(self.out)
        self.assertTrue(any("arm-G-seed43: ALL DONE" in line for line in lines))
        self.assertTrue(any("OOF [1:done, 2:done, 3:done] merged" in line for line in lines))

    def test_3_plan_prints_s_path_per_student(self):
        runner = jobs.Runner(dry_run=True, recipe=TINY_RECIPE)
        jobs.step_arm(runner, self.out, "wdc", STUDENT, "S", 44)
        self.assertEqual(jobs.arm_inputs("wdc", STUDENT, "S")[0],
                         str(self.tmp / "refinement" / f"soft-target-S-{STUDENT}" / "train.jsonl"))


class SoftBundlePerStudentTest(unittest.TestCase):
    def test_student_kwargs_and_identity_check(self):
        kwargs = soft.student_kwargs("geo_er_pit", "roberta-base", Path("outputs/x/oof"))
        self.assertEqual(kwargs["output"].name, "soft-target-S-roberta-base")
        self.assertEqual(kwargs["profile"].oof, soft.ROOT / "outputs/x/oof/oof_predictions.csv")
        self.assertEqual(kwargs["profile"].dataset_id, soft.PROFILES["geo_er_pit"].dataset_id)
        self.assertIn("261201", kwargs["contract"])
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "oof_summary.json"
            summary.write_text(json.dumps({"student_id": "qwen3-reranker-0-6b"}))
            from dataclasses import replace
            profile = replace(kwargs["profile"], oof_summary=summary)
            with self.assertRaisesRegex(ValueError, "belong to 'qwen3-reranker-0-6b'"):
                soft.render(profile=profile, student_id="roberta-base")

    def test_reranker_bundle_unchanged_without_student(self):
        self.assertNotIn("student_id", soft.dataset_kwargs("wdc"))


if __name__ == "__main__":
    unittest.main()
