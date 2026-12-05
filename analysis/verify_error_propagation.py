"""Independent re-check of results-summary §4b (paper 5.4). Uses different inputs than
analysis/error_propagation.py wherever possible:

* gold and pair types straight from the official WDC zip (not gold.jsonl);
* teacher labels from majority_labels/llm_unrefined.csv (not the soft-label builder);
* flagged = consistency 2/3 OR OOF predicted_label != given_label, recomputed from the raw CSVs;
* test labels from the official WDC test file (not the `label` field inside the predictions).

Prints each number next to the value written in §4b and exits non-zero on any mismatch.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
U = ROOT / "outputs/uncertainty_refinement"
OOF = {"qwen": U / "wdc-qwen-oof", "roberta": U / "students/wdc/roberta-base/oof",
       "deberta": U / "students/wdc/deberta-v3-base/oof"}
SEEDS = (42, 43, 44)

# values reported in the paper, Section 5.4
EXPECTED_STEP1 = {"match": (500, 42), "hard_negative": (1000, 37), "other_negative": (1000, 0)}
EXPECTED_STEP1_FLAGGED_WRONG = {"qwen": (21, 7, 0), "roberta": (23, 17, 0), "deberta": (24, 9, 0)}
EXPECTED_STEP1_FLAGGED = {"qwen": (86, 72), "roberta": (174, 165), "deberta": (96, 87)}
EXPECTED_STEP2 = {  # dataset/student: (seed noise, A wrong G right, G wrong A right)
    "madi_companies/qwen": (5.7, 10.7, 6.3), "madi_companies/roberta": (8.0, 16.3, 11.7),
    "madi_companies/deberta": (3.3, 11.3, 10.7),
    "geo_er_pit/qwen": (14.3, 29.3, 23.0), "geo_er_pit/roberta": (16.3, 25.7, 19.0),
    "geo_er_pit/deberta": (21.3, 35.0, 18.3),
    "wdc/qwen": (87.0, 91.7, 86.7), "wdc/roberta": (131.0, 139.0, 104.0), "wdc/deberta": (71.3, 47.7, 65.3),
}
EXPECTED_WDC_TYPES = {"qwen": (19.7, 71.3, 0.7), "roberta": (18.7, 119.7, 0.7), "deberta": (20.3, 27.0, 0.3)}

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'OK ' if ok else 'BAD'} {name}: got {got}, summary says {want}")
    if not ok:
        failures.append(name)


def official(member):
    with zipfile.ZipFile(ROOT / "data/raw/wdc_products/80pair.zip") as z:
        return [json.loads(l) for l in gzip.decompress(z.read(member)).decode().splitlines()]


def kind(r):
    return "match" if r["label"] == 1 else ("hard_negative" if r["is_hard_negative"] else "other_negative")


# ---- Step 1 ----
train = {r["pair_id"]: r for r in official("wdcproducts80cc20rnd000un_train_small.json.gz")}
teacher = {r["pair_id"]: int(r["result"] == "match")
           for r in csv.DictReader(open(ROOT / "data/cache/wdc_products/majority_labels/llm_unrefined.csv"))}
two_of_three = {r["pair_id"] for r in csv.DictReader(open(ROOT / "data/cache/wdc_products/majority_labels/consistency.csv"))
                if r["consistency"] == "2/3"}
assert set(train) == set(teacher)
wrong = {p for p in train if teacher[p] != train[p]["label"]}
for t, want in EXPECTED_STEP1.items():
    pairs = [p for p in train if kind(train[p]) == t]
    check(f"step1 {t} pairs/teacher-wrong", (len(pairs), sum(p in wrong for p in pairs)), want)
for s, path in OOF.items():
    rows = list(csv.DictReader(open(path / "oof_predictions.csv")))
    flagged = {r["pair_id"] for r in rows if r["predicted_label"] != r["given_label"]} | two_of_three
    by = lambda t: [p for p in flagged if kind(train[p]) == t]
    check(f"step1 {s} wrong inside flagged (match/hard/other)",
          tuple(sum(p in wrong for p in by(t)) for t in ("match", "hard_negative", "other_negative")),
          EXPECTED_STEP1_FLAGGED_WRONG[s])
    check(f"step1 {s} flagged size (match/hard)", (len(by("match")), len(by("hard_negative"))), EXPECTED_STEP1_FLAGGED[s])

# ---- Step 2 ----
test_types = {r["pair_id"]: kind(r) for r in official("wdcproducts80cc20rnd100un_gs.json.gz")}
test_gold = {r["pair_id"]: r["label"] for r in official("wdcproducts80cc20rnd100un_gs.json.gz")}


def run(dataset, student, arm, seed):
    if student != "qwen":
        return U / f"students/{dataset}/{student}-{'base' if student == 'roberta' else 'v3-base'}/arm-{arm}-seed{seed}"
    if dataset == "wdc":
        if seed == 42:
            return {"G": U / "wdc-qwen-treatment/arm-G", "A": U / "wdc-qwen-treatment/arm-A"}[arm]
        return U / f"wdc-qwen-t4/arm-{arm}-seed{seed}"
    base = U / {"madi_companies": "madi-companies-qwen-g4", "geo_er_pit": "geo-er-qwen-l4"}[dataset]
    return base / (f"arm-{arm}" if seed == 42 else f"arm-{arm}-seed{seed}")


def preds(path, dataset):
    out = {}
    for line in open(path / "test-predictions.jsonl"):
        r = json.loads(line)
        y = test_gold[r["pair_id"]] if dataset == "wdc" else int(r["label"])
        out[r["pair_id"]] = (y, int(r["prediction"]))
    return out


for key, want in EXPECTED_STEP2.items():
    dataset, student = key.split("/")
    G = [preds(run(dataset, student, "G", s), dataset) for s in SEEDS]
    A = [preds(run(dataset, student, "A", s), dataset) for s in SEEDS]
    aw = [sum(1 for p, (y, g) in G[i].items() if g == y and A[i][p][1] != y) for i in range(3)]
    gw = [sum(1 for p, (y, g) in G[i].items() if g != y and A[i][p][1] == y) for i in range(3)]
    noise = [sum(1 for p, (y, g) in G[i].items() if g != y and G[j][p][1] == y) for i in range(3) for j in range(3) if i != j]
    got = tuple(round(sum(x) / len(x), 1) for x in (noise, aw, gw))
    check(f"step2 {key} (noise, A wrong G right, G wrong A right)", got, want)
    if dataset == "wdc":
        types = tuple(round(sum(sum(1 for p, (y, g) in G[i].items() if g == y and A[i][p][1] != y and test_types[p] == t)
                                for i in range(3)) / 3, 1) for t in ("match", "hard_negative", "other_negative"))
        check(f"step2 wdc {student} A wrong G right by type", types, EXPECTED_WDC_TYPES[student])

print("\nALL MATCH" if not failures else f"\n{len(failures)} MISMATCH(ES): {failures}")
sys.exit(1 if failures else 0)
