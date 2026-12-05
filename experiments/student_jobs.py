"""Jobs for the cross-encoder students (D28): RoBERTa-base and DeBERTa-v3-base.

One **job** = one student x one dataset (the user's counting unit). A job runs, in order:

1. ``oof``      - 3 folds of the LLM majority labels; each fold trains on two thirds and
                   predicts the held-out third; the folds are merged into this student's own
                   ``oof_predictions.csv`` (OOF is per student, not shared with the reranker).
2. ``build-s``  - detection (teacher 2/3 OR this student's OOF disagreement) and the soft-target
                   bundle ``soft-target-S-<student>`` (beta 0.5, gold-free, same rule as the reranker).
3. ``arm``      - arms G, A, S for each seed: train, validation, test (once), package.

Every step is resume-safe: a finished step is skipped, an interrupted training continues from
its last finished epoch (``--resume``), and test predictions are never overwritten. ``pipeline``
runs all steps of one job; ``oof``/``arm`` can be split across machines (same GPU model, D26).

Layout: ``<output-root>/<dataset>/<student>/{runtime.json, oof/, arm-<X>-seed<N>/}``.
Gold labels: only arm G trains on them; OOF, detection and arms A/S never read gold.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = Path("outputs/uncertainty_refinement/students")

STUDENTS = {
    "roberta-base": {"config": "configs/students/roberta_base.json",
                     "wdc_config": "configs/students/roberta_base_wdc.json", "precision": "fp16"},
    # fp32: DeBERTa-v3 is known to overflow in fp16 (contract draft, D28).
    "deberta-v3-base": {"config": "configs/students/deberta_v3_base.json",
                        "wdc_config": "configs/students/deberta_v3_base_wdc.json", "precision": "fp32"},
}
# Cross-encoder recipe = the reranker's (2026-12-02): LoRA r8/a16 (in the student configs), lr 2e-4,
# effective batch 16 (16 x 1 here, 1 x 16 for the reranker), 10 epochs, patience 3, warmup 10%, wd 0.01.
RECIPE = {"batch_size": 16, "validation_batch_size": 64, "num_epochs": 10, "learning_rate": "2e-4",
          "weight_decay": "0.01", "warmup_ratio": "0.1", "early_stopping_patience": 3, "max_input_length": 512}

_WDC = "data/cache/wdc_products"
_MADI = "data/cache/madi_companies/madi-bench-companies-base-062058d"
_GEO = "data/cache/geo_er/geo-er-osm-fsq-pit-83063f7"
DATASETS = {
    "wdc": {
        "oof_dir": f"{_WDC}/oof/majority-3fold", "count": 2500, "refinement": f"{_WDC}/refinement",
        "validation": f"{_WDC}/serialized/validation.jsonl", "test": f"{_WDC}/serialized/test.jsonl",
        "materialize_test": None,
        "G": (f"{_WDC}/full_label_targets/gold.jsonl", f"{_WDC}/refinement/gold-reference/manifest.json"),
        "A": (f"{_WDC}/refinement/category-rule-A/train.jsonl", f"{_WDC}/refinement/category-rule-A/manifest.json"),
    },
    "madi_companies": {
        "oof_dir": f"{_MADI}/oof/majority-3fold", "count": 1968, "refinement": f"{_MADI}/refinement",
        "validation": f"{_MADI}/serialized/validation.jsonl", "test": f"{_MADI}/serialized-test/test.jsonl",
        "materialize_test": ["-m", "data.prepare_madi_companies", "materialize-test", "--confirm-test"],
        "G": (f"{_MADI}/full_label_targets/gold.jsonl", f"{_MADI}/arm-manifests/G.json"),
        "A": (f"{_MADI}/majority_labels/train.jsonl", f"{_MADI}/majority_labels/manifest.json"),
    },
    "geo_er_pit": {
        "oof_dir": f"{_GEO}/oof/majority-3fold", "count": 2500, "refinement": f"{_GEO}/refinement",
        "validation": f"{_GEO}/serialized/validation.jsonl", "test": f"{_GEO}/serialized-test/test.jsonl",
        "materialize_test": ["-m", "data.prepare_geo_er", "materialize-test", "--confirm-test"],
        "G": (f"{_GEO}/full_label_targets/gold.jsonl", f"{_GEO}/arm-manifests/G.json"),
        "A": (f"{_GEO}/majority_labels/train.jsonl", f"{_GEO}/majority_labels/manifest.json"),
    },
}
FOLDS = ("fold_01", "fold_02", "fold_03")
ARMS = ("G", "A", "S")
WEIGHT_PARTS = {"best_model", "resume", "resume.prev", "best_model.prev"}
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".ckpt"}


def _is_weight(path: Path, base: Path) -> bool:
    """Merged models and resume points are left out; the small LoRA adapter (best_adapter) is kept."""
    parts = set(path.relative_to(base).parts)
    if "best_adapter" in parts:
        return False
    return bool(WEIGHT_PARTS & parts) or any(p.endswith(".prev") for p in parts) or path.suffix in WEIGHT_SUFFIXES


# ----------------------------------------------------------------------------- paths

def student_config(student: str, dataset: str) -> str:
    spec = STUDENTS[student]
    return spec["wdc_config"] if dataset == "wdc" else spec["config"]


def job_root(output_root: Path, dataset: str, student: str) -> Path:
    return output_root / dataset / student


def soft_bundle(dataset: str, student: str) -> Path:
    return Path(DATASETS[dataset]["refinement"]) / f"soft-target-S-{student}"


def arm_inputs(dataset: str, student: str, arm: str) -> tuple[str, str]:
    if arm == "S":
        bundle = soft_bundle(dataset, student)
        return str(bundle / "train.jsonl"), str(bundle / "manifest.json")
    return DATASETS[dataset][arm]


def run_name(arm: str, seed: int) -> str:
    return f"arm-{arm}-seed{seed}"


# ----------------------------------------------------------------------------- commands

def train_cmd(python: str, config: str, train: str, validation: str, out: Path, seed: int, precision: str,
              device: str, recipe: dict = RECIPE) -> list[str]:
    return [python, "-m", "experiments.train_student", "--student-config", config,
            "--train-targets", train, "--validation-targets", validation, "--output-dir", str(out),
            "--batch-size", str(recipe["batch_size"]), "--validation-batch-size", str(recipe["validation_batch_size"]),
            "--num-epochs", str(recipe["num_epochs"]), "--learning-rate", recipe["learning_rate"],
            "--weight-decay", recipe["weight_decay"], "--warmup-steps", "0", "--warmup-ratio", recipe["warmup_ratio"],
            "--max-input-length", str(recipe["max_input_length"]), "--seed", str(seed),
            "--early-stopping-patience", str(recipe["early_stopping_patience"]),
            "--precision", precision, "--device", device, "--resume"]


def evaluate_cmd(python: str, config: str, checkpoint: Path, data: str, predictions: Path, metrics: Path,
                 variant: str, split: str, precision: str, device: str, recipe: dict = RECIPE) -> list[str]:
    return [python, "-m", "experiments.evaluate_student", "--student-config", config,
            "--checkpoint", str(checkpoint), "--input", data, "--predictions", str(predictions),
            "--metrics", str(metrics), "--variant", variant, "--budget", "full", "--split", split,
            "--batch-size", str(recipe["validation_batch_size"]),
            "--max-input-length", str(recipe["max_input_length"]), "--precision", precision, "--device", device]


class Runner:
    """Runs (or, with dry_run, prints) commands; logs go to the job's logs folder."""

    def __init__(self, python: str = sys.executable, device: str = "cuda", dry_run: bool = False,
                 recipe: dict | None = None, precision: str | None = None) -> None:
        self.python, self.device, self.dry_run = python, device, dry_run
        self.recipe = dict(recipe or RECIPE)
        self.precision_override = precision

    def precision(self, student: str) -> str:
        return self.precision_override or STUDENTS[student]["precision"]

    def run(self, command: list[str], log: Path) -> None:
        print("$ " + " ".join(shlex.quote(c) for c in command), flush=True)
        if self.dry_run:
            return
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                sys.stdout.write(line)
                handle.write(line)
            if process.wait() != 0:
                raise SystemExit(f"command failed ({process.returncode}); log: {log}")


# ----------------------------------------------------------------------------- runtime identity

def runtime_identity(device: str) -> dict:
    import torch
    from importlib import metadata

    gpu = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else "cpu"
    if device == "cuda" and gpu == "cpu":
        raise SystemExit("CUDA is unavailable")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": metadata.version("transformers"), "commit": commit}


def check_runtime(root: Path, identity: dict, expected_gpu: str | None) -> None:
    """One GPU model and one PyTorch per student x dataset (D26 same-card rule)."""
    if expected_gpu and identity["gpu"] != expected_gpu:
        raise SystemExit(f"GPU {identity['gpu']!r} differs from the expected {expected_gpu!r}")
    path = root / "runtime.json"
    if path.exists():
        recorded = json.loads(path.read_text())
        for key in ("gpu", "torch"):
            if recorded.get(key) != identity[key]:
                raise SystemExit(f"{key} {identity[key]!r} differs from {recorded.get(key)!r} recorded in {path}; "
                                 "a compared set must run on one GPU model and one PyTorch version")
        return
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(identity, indent=2) + "\n")


# ----------------------------------------------------------------------------- steps

def _done(path: Path, what: str) -> bool:
    if path.exists():
        print(f"[skip] {what}: {path} exists", flush=True)
        return True
    return False


def _require(path: str | Path) -> None:
    if not (ROOT / path).exists() and not Path(path).exists():
        raise SystemExit(f"Required file is missing: {path}")


def _fresh(path: Path) -> None:
    """Remove a partial output left by an interrupted step (predictions are written last)."""
    for candidate in (path, path.with_suffix(path.suffix + ".tmp")):
        if candidate.exists():
            candidate.unlink()


def step_oof(runner: Runner, output_root: Path, dataset: str, student: str) -> Path:
    spec, config = DATASETS[dataset], student_config(student, dataset)
    oof_dir, root = Path(spec["oof_dir"]), job_root(output_root, dataset, student) / "oof"
    _require(oof_dir / "oof_manifest.json")
    precision = runner.precision(student)
    for fold in FOLDS:
        fold_root = root / fold
        train_dir = fold_root / "train"
        if not (train_dir / "training_summary.json").exists():
            runner.run(train_cmd(runner.python, config, str(oof_dir / fold / "train.jsonl"),
                                 str(oof_dir / fold / "val.jsonl"), train_dir, 42, precision, runner.device,
                                 runner.recipe), fold_root / "logs" / "train.log")
        metrics = fold_root / "test-heldout.metrics.json"
        if not _done(metrics, f"{fold} held-out predictions"):
            predictions = fold_root / "test-heldout.predictions.jsonl"
            _fresh(predictions)
            runner.run(evaluate_cmd(runner.python, config, train_dir / "best_model",
                                    str(oof_dir / fold / "test-heldout.jsonl"), predictions, metrics,
                                    f"oof_{student}_{fold}", "oof_test_heldout", precision, runner.device,
                                    runner.recipe), fold_root / "logs" / "heldout.log")
    merged = root / "oof_predictions.csv"
    if runner.dry_run:
        print(f"[merge] -> {merged}")
    elif not _done(merged, "OOF merge"):
        from experiments.wdc_qwen_oof import merge_oof_predictions

        summary = merge_oof_predictions(oof_dir=oof_dir, results_root=root, output_csv=merged,
                                        output_summary=root / "oof_summary.json",
                                        expected_count=spec["count"], student_id=student)
        print(json.dumps({k: summary[k] for k in ("dataset_id", "student_id", "row_count")}, indent=2))
    return root


def step_build_s(output_root: Path, dataset: str, student: str, dry_run: bool = False) -> dict | None:
    from supervision.build_soft_target_dataset import build, student_kwargs

    oof = job_root(output_root, dataset, student) / "oof"
    if dry_run:
        print(f"[build-s] {oof}/oof_predictions.csv -> {soft_bundle(dataset, student)}")
        return None
    manifest = build(**student_kwargs(dataset, student, oof))
    print(json.dumps({k: manifest[k] for k in ("student_id", "train_rows", "soft_target_rows", "selection_counts")},
                     indent=2))
    return manifest


def step_arm(runner: Runner, output_root: Path, dataset: str, student: str, arm: str, seed: int,
             package_weights: bool = False) -> Path:
    spec, config = DATASETS[dataset], student_config(student, dataset)
    train, manifest = arm_inputs(dataset, student, arm)
    for path in (train, manifest, spec["validation"]):
        if not runner.dry_run:
            _require(path)
    out = job_root(output_root, dataset, student) / run_name(arm, seed)
    run_dir, precision = out / "run", runner.precision(student)
    variant = f"{dataset}_{student}_arm_{arm}_seed{seed}"
    if not (run_dir / "training_summary.json").exists():
        if not runner.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            (out / "inputs.json").write_text(json.dumps(
                {"arm": arm, "seed": seed, "student": student, "dataset": dataset, "student_config": config,
                 "train": train, "manifest": manifest, "recipe": runner.recipe, "precision": precision},
                indent=2) + "\n")
        runner.run(train_cmd(runner.python, config, train, spec["validation"], run_dir, seed, precision,
                             runner.device, runner.recipe), out / "logs" / "train.log")
    if not _done(out / "validation-metrics.json", "validation"):
        _fresh(out / "validation-predictions.jsonl")
        runner.run(evaluate_cmd(runner.python, config, run_dir / "best_model", spec["validation"],
                                out / "validation-predictions.jsonl", out / "validation-metrics.json",
                                variant, "validation", precision, runner.device, runner.recipe),
                   out / "logs" / "validation.log")
    if not _done(out / "test-metrics.json", "test (run once per frozen arm)"):
        if not (ROOT / spec["test"]).exists() and spec["materialize_test"]:
            runner.run([runner.python, *spec["materialize_test"]], out / "logs" / "materialize-test.log")
        _fresh(out / "test-predictions.jsonl")
        runner.run(evaluate_cmd(runner.python, config, run_dir / "best_model", spec["test"],
                                out / "test-predictions.jsonl", out / "test-metrics.json",
                                variant, "test", precision, runner.device, runner.recipe),
                   out / "logs" / "test.log")
    if not runner.dry_run:
        package(out, include_weights=package_weights)
    return out


def package(out: Path, include_weights: bool = False) -> Path:
    """<run>.zip next to the run folder: predictions, metrics, logs, summaries; weights only on request."""
    archive = out.parent / f"{out.parent.parent.name}_{out.parent.name}_{out.name}.zip"
    if _done(archive, "package"):
        return archive
    tmp = archive.with_suffix(".zip.tmp")
    _fresh(tmp)
    files = sorted(p for p in out.rglob("*") if p.is_file() and (include_weights or not _is_weight(p, out)))
    with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED) as z:
        runtime = out.parent / "runtime.json"
        if runtime.exists():
            z.write(runtime, runtime.relative_to(out.parent.parent.parent))
        for p in files:
            z.write(p, p.relative_to(out.parent.parent.parent))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise SystemExit("archive check failed")
    tmp.replace(archive)
    print(f"Download: {archive.resolve()}", flush=True)
    return archive


def package_oof(root: Path) -> Path:
    archive = root.parent / f"{root.parent.parent.name}_{root.parent.name}_oof.zip"
    if _done(archive, "OOF package"):
        return archive
    tmp = archive.with_suffix(".zip.tmp")
    _fresh(tmp)
    with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and not _is_weight(p, root):
                z.write(p, p.relative_to(root.parent.parent.parent))
    tmp.replace(archive)
    print(f"Download: {archive.resolve()}", flush=True)
    return archive


# ----------------------------------------------------------------------------- status

def _epoch_state(train_dir: Path) -> str:
    if (train_dir / "training_summary.json").exists():
        return "trained"
    state = train_dir / "resume" / "resume_state.json"
    if state.exists():
        counters = json.loads(state.read_text())
        return f"epoch {counters.get('last_completed_epoch')} done (best {counters.get('best_epoch')})"
    return "not started" if not train_dir.exists() else "epoch 1 running"


def status(output_root: Path) -> list[str]:
    lines = []
    for dataset in DATASETS:
        for student in STUDENTS:
            root = job_root(output_root, dataset, student)
            if not root.exists():
                continue
            oof = root / "oof"
            folds = [f"{f[-1]}:{'done' if (oof / f / 'test-heldout.metrics.json').exists() else _epoch_state(oof / f / 'train')}"
                     for f in FOLDS]
            merged = "merged" if (oof / "oof_predictions.csv").exists() else "not merged"
            lines.append(f"{dataset} / {student}  OOF [{', '.join(folds)}] {merged}"
                         f"  S bundle: {'yes' if (ROOT / soft_bundle(dataset, student)).exists() else 'no'}")
            for run in sorted(root.glob("arm-*")):
                if not run.is_dir():
                    continue
                if (run.parent / f"{dataset}_{student}_{run.name}.zip").exists():
                    state = "ALL DONE"
                elif (run / "test-metrics.json").exists():
                    state = "tested"
                elif (run / "validation-metrics.json").exists():
                    state = "validated"
                else:
                    state = _epoch_state(run / "run")
                lines.append(f"    {run.name}: {state}")
    return lines


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["pipeline", "oof", "build-s", "arm", "status", "plan"])
    parser.add_argument("--student", choices=sorted(STUDENTS))
    parser.add_argument("--dataset", choices=sorted(DATASETS))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--expected-gpu", help="refuse to run on another GPU model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp16", "bf16", "fp32"], help="override the student default")
    parser.add_argument("--package-weights", action="store_true", help="include best_model in the arm zip")
    parser.add_argument("--confirm", action="store_true", help="required for anything that trains")
    args = parser.parse_args(argv)
    os.chdir(ROOT)   # every data path is relative to the repository

    if args.action == "status":
        print("\n".join(status(args.output_root)) or "no jobs yet")
        return
    if not (args.student and args.dataset):
        parser.error("--student and --dataset are required")
    dry = args.action == "plan"
    if not dry and args.action != "build-s" and not args.confirm:
        parser.error("training actions require --confirm (use plan to preview)")
    runner = Runner(device=args.device, dry_run=dry, precision=args.precision)
    root = job_root(args.output_root, args.dataset, args.student)
    if not dry and args.action != "build-s":
        # Arms G/A/S of one student x dataset are compared, so they share one GPU model (root/runtime.json).
        # OOF only selects pairs and is not compared, so it may run on another card (oof/runtime.json).
        identity = runtime_identity(args.device)
        if args.action in ("pipeline", "oof"):
            check_runtime(root / "oof", identity, args.expected_gpu)
        if args.action in ("pipeline", "arm"):
            check_runtime(root, identity, args.expected_gpu)

    if args.action in ("pipeline", "plan", "oof"):
        oof_root = step_oof(runner, args.output_root, args.dataset, args.student)
        if not dry:
            package_oof(oof_root)
    if args.action in ("pipeline", "plan", "build-s"):
        step_build_s(args.output_root, args.dataset, args.student, dry_run=dry)   # idempotent
    if args.action in ("pipeline", "plan", "arm"):
        for seed in args.seeds:
            for arm in args.arms:
                step_arm(runner, args.output_root, args.dataset, args.student, arm, seed, args.package_weights)
    if not dry:
        print(f"ALL DONE {args.action} {args.dataset} {args.student}", flush=True)


if __name__ == "__main__":
    main()
