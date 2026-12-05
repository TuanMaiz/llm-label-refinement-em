"""Final analysis only: our flagged set vs Confident Learning (CL) baselines on the same OOF
predictions, scored against train gold. For each student x dataset:

* ours        - teacher 2/3 vote OR OOF disagreement (the method)
* CL          - cleanlab find_label_issues(filter_by="confident_learning") on the OOF probabilities
* CL top-k    - the k pairs with the lowest CL self-confidence score, k = size of our flagged set
                (same budget, so precision and recall are directly comparable)
* 2/3 only, disagreement only - the two signals of our rule on their own
* random      - expected precision of a random set of any size = overall error rate
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores

from analysis.train_gold_detection import STUDENTS, gold_labels, oof_dir
from supervision import build_soft_target_dataset as soft

ROOT = Path(__file__).resolve().parents[1]


def score(ids: set[str], wrong: set[str], n_wrong: int) -> dict:
    hit = len(ids & wrong)
    return {"size": len(ids), "wrong": hit, "precision": round(100 * hit / len(ids), 1) if ids else None,
            "recall": round(100 * hit / n_wrong, 1)}


def analyse(dataset: str, student: str) -> dict:
    directory = oof_dir(dataset, student)
    kwargs = soft.dataset_kwargs(dataset) if student == "qwen3-reranker-0-6b" else soft.student_kwargs(dataset, student, directory)
    kwargs.pop("output")
    blobs, _ = soft.render(**kwargs)
    decisions = list(csv.DictReader(io.StringIO(blobs["decisions.csv"].decode("utf-8"))))
    rows = list(csv.DictReader((directory / "oof_predictions.csv").open(encoding="utf-8")))
    gold = gold_labels(dataset)
    ids = [r["pair_id"] for r in rows]
    labels = np.array([int(r["given_label_id"]) for r in rows])
    probs = np.array([[float(r["non_match_probability"]), float(r["match_probability"])] for r in rows])
    wrong = {i for i, y in zip(ids, labels) if y != gold[i]}
    ours = {d["pair_id"] for d in decisions if d["detected"] == "True"}
    two = {d["pair_id"] for d in decisions if d["two_of_three"] == "True"}
    dis = {d["pair_id"] for d in decisions if d["disagreement"] == "True"}
    cl = {ids[i] for i in np.flatnonzero(find_label_issues(labels, probs, filter_by="confident_learning", n_jobs=1))}
    order = np.argsort(get_label_quality_scores(labels, probs, method="self_confidence"), kind="stable")
    cl_topk = {ids[i] for i in order[:len(ours)]}
    return {"pairs": len(ids), "wrong_total": len(wrong), "random_precision": round(100 * len(wrong) / len(ids), 1),
            "ours": score(ours, wrong, len(wrong)), "cl": score(cl, wrong, len(wrong)),
            "cl_top_k": score(cl_topk, wrong, len(wrong)),
            "two_of_three_only": score(two, wrong, len(wrong)), "disagreement_only": score(dis, wrong, len(wrong))}


def main() -> None:
    result = {d: {s: analyse(d, s) for s in STUDENTS} for d in ("madi_companies", "geo_er_pit", "wdc")}
    out = ROOT / "outputs/uncertainty_refinement/train-gold-analysis/detection-baselines.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for d, per in result.items():
        for s, r in per.items():
            f = lambda k: f"{r[k]['size']:4d} P{r[k]['precision']} R{r[k]['recall']}"
            print(f"{d:15s} {s:20s} rand P{r['random_precision']} | ours {f('ours')} | CL {f('cl')} | "
                  f"CLtopk {f('cl_top_k')} | 2/3 {f('two_of_three_only')} | dis {f('disagreement_only')}")


if __name__ == "__main__":
    main()
