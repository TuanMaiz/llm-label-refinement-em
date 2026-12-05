"""Paper Section 5.4: how LLM label errors propagate into the trained matchers (final analysis).

Part 1 (WDC train, uses train gold): teacher majority-label error rate by WDC pair type
(match / hard-negative non-match / other non-match), and how much of each type the flagged
set covers (per student). Companies and Geo-ER have no pair-type field.

Part 2 (test, all datasets and students, seeds 42/43/44): per seed, compare the student trained
on LLM labels (A) with the one trained on gold (G) on the same test pairs:
  propagated = A wrong and G right   (errors the LLM labels introduced)
  repaired   = A right and G wrong
  split into false positives / false negatives, and on WDC by pair type;
and how many of the propagated errors the soft-label student (S) gets right.
Counts are averaged over the three seeds.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from analysis.train_gold_detection import STUDENTS, gold_labels, oof_dir
from supervision import build_soft_target_dataset as soft

ROOT = Path(__file__).resolve().parents[1]
RAW_WDC = ROOT / "data/raw/wdc_products/80pair.zip"
U = "outputs/uncertainty_refinement"
SEEDS = (42, 43, 44)


def qwen_run(dataset: str, arm: str, seed: int) -> str:
    if dataset == "wdc":
        if seed == 42:
            return {"G": f"{U}/wdc-qwen-treatment/arm-G", "A": f"{U}/wdc-qwen-treatment/arm-A",
                    "S": "outputs/arm-S-explore/arm-S-explore"}[arm]
        return f"{U}/wdc-qwen-t4/arm-{arm}-seed{seed}"
    base = {"madi_companies": f"{U}/madi-companies-qwen-g4", "geo_er_pit": f"{U}/geo-er-qwen-l4"}[dataset]
    return f"{base}/arm-{arm}" if seed == 42 else f"{base}/arm-{arm}-seed{seed}"


def run_dir(dataset: str, student: str, arm: str, seed: int) -> Path:
    if student == "qwen3-reranker-0-6b":
        return ROOT / qwen_run(dataset, arm, seed)
    return ROOT / f"{U}/students/{dataset}/{student}/arm-{arm}-seed{seed}"


def predictions(path: Path) -> dict[str, tuple[int, int]]:
    out = {}
    for line in (path / "test-predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[r["pair_id"]] = (int(r["label"]), int(r["prediction"]))
    return out


def wdc_pair_types(member: str) -> dict[str, str]:
    """pair_id -> match / hard_negative / other_negative, from the official WDC files."""
    with zipfile.ZipFile(RAW_WDC) as z:
        rows = [json.loads(l) for l in gzip.decompress(z.read(member)).decode("utf-8").splitlines()]
    return {r["pair_id"]: "match" if r["label"] == 1 else ("hard_negative" if r["is_hard_negative"] else "other_negative")
            for r in rows}


def part1_train() -> dict:
    types = wdc_pair_types("wdcproducts80cc20rnd000un_train_small.json.gz")
    gold = gold_labels("wdc")
    out = {}
    for student in STUDENTS:
        directory = oof_dir("wdc", student)
        kwargs = soft.dataset_kwargs("wdc") if student == "qwen3-reranker-0-6b" else soft.student_kwargs("wdc", student, directory)
        kwargs.pop("output")
        blobs, _ = soft.render(**kwargs)
        decisions = list(csv.DictReader(io.StringIO(blobs["decisions.csv"].decode("utf-8"))))
        per = {}
        for t in ("match", "hard_negative", "other_negative"):
            rows = [d for d in decisions if types[d["pair_id"]] == t]
            wrong = [d for d in rows if int(d["teacher_label"]) != gold[d["pair_id"]]]
            flagged = [d for d in rows if d["detected"] == "True"]
            per[t] = {"pairs": len(rows), "teacher_wrong": len(wrong),
                      "teacher_error_rate": round(100 * len(wrong) / len(rows), 1),
                      "flagged": len(flagged),
                      "wrong_flagged": sum(d["detected"] == "True" for d in wrong)}
        out[student] = per
    return out


def part2_test() -> dict:
    wdc_types = wdc_pair_types("wdcproducts80cc20rnd100un_gs.json.gz")
    out = {}
    for dataset in ("madi_companies", "geo_er_pit", "wdc"):
        for student in STUDENTS:
            seeds = []
            for seed in SEEDS:
                g, a, s = (predictions(run_dir(dataset, student, arm, seed)) for arm in ("G", "A", "S"))
                assert set(g) == set(a) == set(s)
                c = Counter()
                for pid, (y, pg) in g.items():
                    pa, ps = a[pid][1], s[pid][1]
                    kind = "fp" if y == 0 else "fn"
                    if pa != y and pg == y:
                        c["propagated"] += 1
                        c[f"propagated_{kind}"] += 1
                        c["propagated_fixed_by_S"] += int(ps == y)
                        if dataset == "wdc":
                            c[f"propagated_{wdc_types[pid]}"] += 1
                    elif pa == y and pg != y:
                        c["repaired"] += 1
                        c[f"repaired_{kind}"] += 1
                    c[f"errors_A_{kind}"] += int(pa != y)
                    c[f"errors_G_{kind}"] += int(pg != y)
                    if dataset == "wdc":
                        c[f"pairs_{wdc_types[pid]}"] += 1
                        c[f"errors_A_{wdc_types[pid]}"] += int(pa != y)
                        c[f"errors_G_{wdc_types[pid]}"] += int(pg != y)
                c["test_pairs"] = len(g)
                seeds.append(c)
            # Training-noise baseline: the same arm G, different seeds. "G_i wrong, G_j right" counts
            # what seed randomness alone produces, to compare with "A wrong, G right".
            gs = [predictions(run_dir(dataset, student, "G", seed)) for seed in SEEDS]
            churn = [sum(1 for pid, (y, p) in gs[i].items() if p != y and gs[j][pid][1] == y)
                     for i in range(len(SEEDS)) for j in range(len(SEEDS)) if i != j]
            for c in seeds:
                c["seed_noise_G_vs_G"] = round(sum(churn) / len(churn), 1)
            keys = sorted(set().union(*seeds))
            out[f"{dataset}/{student}"] = {
                "per_seed": [dict(c) for c in seeds],
                "mean": {k: round(sum(c[k] for c in seeds) / len(seeds), 1) for k in keys},
            }
    return out


def main() -> None:
    result = {"part1_wdc_train_by_pair_type": part1_train(), "part2_test_propagation": part2_test()}
    path = ROOT / f"{U}/train-gold-analysis/error-propagation.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["part1_wdc_train_by_pair_type"], indent=1))
    for k, v in result["part2_test_propagation"].items():
        m = v["mean"]
        print(k, {x: m.get(x) for x in ("seed_noise_G_vs_G", "propagated", "propagated_fp", "propagated_fn", "propagated_fixed_by_S", "repaired",
                                         "errors_A_fp", "errors_G_fp", "errors_A_fn", "errors_G_fn",
                                         "propagated_match", "propagated_hard_negative", "propagated_other_negative") if x in m})


if __name__ == "__main__":
    main()
