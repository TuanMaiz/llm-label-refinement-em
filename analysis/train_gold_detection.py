"""Final analysis only (train gold is never used to design treatments): how good is each
student's flagged set? For every student x dataset: flagged pairs (teacher 2/3 vote OR that
student's OOF disagreement), teacher-wrong rate among flagged vs unflagged pairs, enrichment,
share of all wrong labels caught, and how often teacher / student (OOF at 0.5) are right on the
flagged pairs. "Teacher wrong" = the teacher's majority label differs from the benchmark gold.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from supervision import build_soft_target_dataset as soft

ROOT = Path(__file__).resolve().parents[1]
GOLD = {"wdc": "data/cache/wdc_products/full_label_targets/gold.jsonl",
        "madi_companies": "data/cache/madi_companies/madi-bench-companies-base-062058d/full_label_targets/gold.jsonl",
        "geo_er_pit": "data/cache/geo_er/geo-er-osm-fsq-pit-83063f7/full_label_targets/gold.jsonl"}
QWEN_OOF = {"wdc": "outputs/uncertainty_refinement/wdc-qwen-oof",
            "madi_companies": "outputs/uncertainty_refinement/madi-companies-oof",
            "geo_er_pit": "outputs/uncertainty_refinement/geo-er-oof"}
STUDENTS = ("qwen3-reranker-0-6b", "roberta-base", "deberta-v3-base")


def gold_labels(dataset: str) -> dict[str, int]:
    out = {}
    for line in (ROOT / GOLD[dataset]).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        out[row["pair_id"]] = 1 if row["target_text"] == "match" else 0
    return out


def oof_dir(dataset: str, student: str) -> Path:
    if student == "qwen3-reranker-0-6b":
        return ROOT / QWEN_OOF[dataset]
    return ROOT / f"outputs/uncertainty_refinement/students/{dataset}/{student}/oof"


def analyse(dataset: str, student: str) -> dict:
    directory = oof_dir(dataset, student)
    if student == "qwen3-reranker-0-6b":
        kwargs = soft.dataset_kwargs(dataset)
    else:
        kwargs = soft.student_kwargs(dataset, student, directory)
    kwargs.pop("output")
    blobs, manifest = soft.render(**kwargs)
    decisions = list(csv.DictReader(io.StringIO(blobs["decisions.csv"].decode("utf-8"))))
    oof = {r["pair_id"]: float(r["match_probability"])
           for r in csv.DictReader((directory / "oof_predictions.csv").open(encoding="utf-8"))}
    gold = gold_labels(dataset)
    flagged = [d for d in decisions if d["detected"] == "True"]
    rest = [d for d in decisions if d["detected"] != "True"]
    wrong = lambda d: int(d["teacher_label"]) != gold[d["pair_id"]]
    fw, rw = sum(map(wrong, flagged)), sum(map(wrong, rest))
    total_wrong, n = fw + rw, len(decisions)
    teacher_right = sum(not wrong(d) for d in flagged)
    student_right = sum(int(oof[d["pair_id"]] >= 0.5) == gold[d["pair_id"]] for d in flagged)
    return {
        "pairs": n, "flagged": len(flagged), "selection_counts": manifest["selection_counts"],
        "teacher_wrong_total": total_wrong,
        "flag_wrong": fw, "flag_err_rate": round(100 * fw / len(flagged), 1),
        "rest_err_rate": round(100 * rw / len(rest), 1),
        "enrichment_vs_all": round((fw / len(flagged)) / (total_wrong / n), 1),
        "share_of_wrong_caught": round(100 * fw / total_wrong, 1),
        "flagged_teacher_correct": teacher_right, "flagged_student_correct_at_0_5": student_right,
    }


def main() -> None:
    result = {d: {s: analyse(d, s) for s in STUDENTS} for d in GOLD}
    out = ROOT / "outputs/uncertainty_refinement/train-gold-analysis/per-student-detection.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for d, per in result.items():
        for s, r in per.items():
            print(f"{d:15s} {s:20s} flagged {r['flagged']:4d}  wrong {r['flag_wrong']:3d} ({r['flag_err_rate']:5.1f}%)"
                  f"  rest {r['rest_err_rate']:4.1f}%  x{r['enrichment_vs_all']:4.1f}  caught {r['share_of_wrong_caught']:5.1f}%"
                  f"  teacher right {r['flagged_teacher_correct']}  student right {r['flagged_student_correct_at_0_5']}")


if __name__ == "__main__":
    main()
