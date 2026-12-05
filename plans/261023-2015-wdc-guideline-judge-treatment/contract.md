# Contract — wdc-guideline-judge-treatment (version 1, category rule)

Frozen: 2026-10-24, researcher. Any change after this date is a dated amendment
at the end of this file. Any change after Phase 3 training starts also needs a
new arm name.

## 1. Inputs (SHA-256)

| File | SHA-256 |
|---|---|
| `supervision/judge_guideline.md` (v3, signed off) | `b2745dac96531a23bdf4c818e900acb322b5b3db2177936193ff44896e01504a` |
| `outputs/uncertainty_refinement/wdc-evidence-check/diagnoses.csv` | `2b94014ab4318e00bf7308925eb7a46faed518dc04c0a0c669effcfd19eb7dd5` |
| `outputs/uncertainty_refinement/wdc-evidence-check/selected_pairs.json` | `a11f1e37e89671d2fef24551086789cc879a9a4583d23f95fbaba6ff743a4800` |
| `data/cache/wdc_products/majority_labels/llm_unrefined.csv` | `b4dc5050e125e930c6b4b99b40004acfafedc9e9ba3fd22c608c5c3d0128f4c1` |
| `data/cache/wdc_products/teacher_labels/full_sol_high/wdc_train_full.inputs.jsonl` | `e443fc38fe1206ce961c6f71dce28e50b4e148d720dda3b2bdc688abf196e1ea` |
| `configs/students/qwen3_reranker_0_6b.json` | `bc0a20186bafef993f6516d34bfde245c9798429ef5bcfc2a34ce0b0612bc02e` |
| `scripts/run_wdc_qwen_variant_prompt.sh` (recipe source) | `bf5fc0e285cbddfad1cb4e4c6b8fc2bec606f7bb0bffc1051481246646ed2d2d` |

Detection set: the 158 pairs in `selected_pairs.json` (149 OOF teacher–student
disagreements ∪ 13 teacher `2/3`, 4 overlap). Teacher label = three-pass
majority in `llm_unrefined.csv`.

## 2. Category rule (guideline steps applied to saved diagnoses)

Applied in order to each diagnosis with `status = categorized`; the first rule
that fires sets the verdict.

| Step | Rule | Verdict |
|---|---|---|
| 1 | any case `intra_record_contradiction` | 0 |
| 2 | any case `cross_record_conflict` with at least one evidence quote whose field is not `price` or `priceCurrency` | 2 |
| 3 | any case `ambiguous_variant_bundle` or `ambiguous_role_scope` | 0 |
| 6 | otherwise | 1 |

- Step 4 (one-sided information, option B) and step 5 (noise) never block.
- A price-only conflict does not count at step 2 (supporting information alone
  never decides non-match).
- Diagnoses with `status` other than `categorized` (3 invalid): no verdict,
  pair kept unchanged.
- No price threshold (guideline v3).

## 3. Action rule

| Verdict | Teacher label | Action |
|---|---|---|
| 0 | any | remove |
| 1 or 2 | same as verdict | upweight: one duplicate row, `pair_id = "<id>#dup1"`, `duplicate_of = "<id>"` |
| 1 or 2 | different | flip to the verdict |

Pairs outside the 158 and the 3 invalid diagnoses: keep, teacher label.

## 4. Arms

| Arm | Training data |
|---|---|
| A | All 2,500 pairs, teacher labels |
| B | A minus the 158 detected pairs |
| C | A with the action rule applied |

Arm D (random upweight control) is not run in version 1.

## 5. Training recipe (every arm, same GPU type)

`experiments.train_student` with `configs/students/qwen3_reranker_0_6b.json`
(original instruction), `--batch-size 1 --validation-batch-size 1
--gradient-accumulation-steps 16 --num-epochs 10 --learning-rate 0.0002
--weight-decay 0.01 --warmup-steps 0 --warmup-ratio 0.1 --max-input-length 4096
--seed 42 --early-stopping-patience 3 --precision fp16 --device cuda`.
Validation: `data/cache/wdc_products/serialized/validation.jsonl`. Threshold by
`utils.classification_threshold.select_decision_threshold` on validation.

## 6. Metrics and tests

- Primary: match F1. Also precision, recall, macro F1, accuracy.
- Paired comparisons C vs A and C vs B on validation: bootstrap of ΔF1
  (2,000 resamples, seed 0, 95% percentile CI) and exact McNemar on per-pair
  correctness.
- Test: once, after explicit authorization, for the frozen arms only.

## 7. Gold boundary

| Gold | Allowed use |
|---|---|
| Train gold | Phase 4 final analysis only |
| Validation gold | Checkpoint and threshold selection; paired comparison |
| Test gold | Phase 4, once, frozen arms, explicit authorization |

The builder refuses `serialized/train.jsonl`, `full_label_targets/gold.jsonl`,
`serialized/validation.jsonl` and `serialized/test.jsonl`. WDC test already
influenced an earlier decision (D13) and is not a clean confirmation set.

## 8. Expected counts (preview, 2026-10-23)

C: 93 remove, 52 upweight (47 non-match, 5 match), 10 flip (match → non-match),
3 kept with invalid diagnoses. Phase 2 reports the built counts against this.

## Amendments

### A1 — 2026-10-24, clarification before any dataset was published

Section 2, step 2 reads "at least one evidence quote whose field is not price".
The builder requires a non-price quote on **both** sides of the conflict, as the
guideline does ("both records state values"). Checked on the saved diagnoses
before building: 0 pairs differ between the two readings, so no count changes.

### A2 — 2026-10-24, recipe source restored to the committed runner

Section 1 hashed an uncommitted working copy of
`scripts/run_wdc_qwen_variant_prompt.sh` (`bf5fc0e2…`) that had dropped the
setup, preflight, evaluate-test and package-results actions, which made 8 runner
tests fail. The researcher had it restored to the committed version
(`216ff31`), SHA-256
`32db42a9e7e7e5b878a99d7a002174d200a39de6a0dee62fb95083d29f6afde9`. The
training command flags in section 5 are identical in both versions (checked
by diff), so the recipe does not change. No dataset or result depends on this.

### A3 — 2026-10-26, GPU type fixed; precision stays fp16

All arms run on **Tesla V100-SXM2-32GB** (no native bf16) with **fp16**, as in
section 5 (researcher, 2026-10-26: cheapest option). The runner
`scripts/run_wdc_qwen_treatment_arms.sh` makes these the defaults; its
preflight refuses any other GPU name unless `EXPECTED_GPU` is set, which needs
a new amendment. The 2026-08-31 gold run (bf16, RTX 3090) is therefore not a
comparable reference; a gold reference arm, if added, must use this setup.
No training had started.

### A4 — 2026-10-27, gold reference arm G; seed option

Added after A, B and C were trained and evaluated (researcher, 2026-10-27), to
measure how close the LLM-label student is to a human-label student.

- **Arm G:** trains on the benchmark human labels
  `data/cache/wdc_products/full_label_targets/gold.jsonl` (2,500 rows, 500
  match / 2,000 non-match, SHA-256
  `f4e4120404ccd83295b788706bbf1afeb1b2a26757ab53b50568d2428159424c`).
  Same pair IDs, order and input text as arm A; 79 labels differ. Manifest:
  `data/cache/wdc_products/refinement/gold-reference/manifest.json`.
- **Gold boundary change:** train gold may now also be used to train arm G.
  G is a reference point only; it never selects a rule, an arm or a setting.
  Validation once, test once, like the other arms.
- **Recipe:** identical to section 5 and A3 (V100-SXM2-32GB, fp16, seed 42).
- **Seed option:** the runner takes `SEED` (default 42). Output directories and
  metric variants get a `-seedN` / `_seedN` suffix when SEED ≠ 42. Which extra
  seeds to run, and the non-inferiority margin, are decided in a later
  amendment before those runs start. The researcher considers 3 seeds per arm
  enough.
- No code path used by the finished A, B, C runs changed their recipe; their
  results stand.

### A5 — 2026-11-06, arm C v2 with the domain-neutral evidence prompt (D25)

Researcher decision D25: one domain-neutral evidence-check prompt for every
dataset. The prompt used for the original C (`supervision/evidence_case_prompt.md`)
has product wording and a WDC paragraph, so WDC is rerun with the new prompt.

- **Prompt:** `supervision/evidence_case_prompt_generic.md`, signed off
  2026-11-06, SHA-256 `48b2c4615336f09dc6240a04a8d71182b32d81c8306dd10048f8adb8dce8ec2c`,
  `{FIELDS}` = `title/brand/description/price/priceCurrency`. Output fields
  `note`, `summary`, `uncertainties` (no language requirement).
- **Runner:** `supervision/run_evidence_check_v2.py --dataset wdc`, output
  `outputs/uncertainty_refinement/wdc-evidence-check-v2/`. Teacher settings
  `configs/labelers/evidence_check_sol_high_flex.json`: same model and reasoning,
  OpenAI flex tier, max price 2/10 (the standard endpoint is now 4/20).
- **Selection unchanged:** the same 158 pairs in the same order (checked
  against the pilot's `selected_pairs.json`).
- **Rule and recipe unchanged:** sections 2–5. The bundle is built by
  `build_category_treated_dataset build --arm C --selected-pairs …/wdc-evidence-check-v2/selected_pairs.json
  --diagnoses …/wdc-evidence-check-v2/diagnoses.csv --output-dir data/cache/wdc_products/refinement/category-rule-C2`.
- **Arm C2:** `scripts/run_wdc_qwen_treatment_arms.sh <action> C2`; outputs
  `outputs/uncertainty_refinement/wdc-qwen-treatment/arm-C2/`, variant
  `category_rule_arm_C2`. The commands for A, B, C and G are byte-identical to
  before (checked).
- **Test:** C2 is a new frozen arm and is tested once. WDC test already
  influenced earlier decisions (section 7).
- **Status of the original C:** kept as the pilot result; A, B, G, OOF and
  detection are unchanged.

### A6 — 2026-11-12, arm S (soft targets) and seeds — draft, needs researcher sign-off

Branch `feat/soft-target-arm`, plan `plans/261112-1710-soft-target-arm/`. Reason:
the gold audit shows that hard actions (flip, remove, duplicate) changed correct
labels; the literature note (`docs/research/literature-treatment-deep-research-2026-11-12.md`)
points to soft targets as a cheaper, gentler treatment.

- **Arm S:** the frozen arm A file (all 2,500 pairs, teacher labels; SHA-256
  checked) plus, on the 158 detected pairs only (teacher 2/3 or OOF
  teacher–student disagreement, section 1),
  `soft_target = 0.5 × teacher label + 0.5 × OOF P(match)`. beta = 0.5 is fixed
  here, before any run, and is not tuned on gold. Bundle:
  `data/cache/wdc_products/refinement/soft-target-S/` (`supervision/build_soft_target_dataset.py`,
  rebuild byte-identical). No API call, no gold.
- **Training:** recipe of section 5 unchanged. The trainer reads `soft_target`
  as class probabilities for cross-entropy; rows without it train exactly as
  before (`tests/test_soft_targets.py`).
- **Runner:** `scripts/run_wdc_qwen_treatment_arms.sh <action> S`; outputs
  `outputs/uncertainty_refinement/wdc-qwen-treatment/arm-S/`, variant
  `soft_target_arm_S`. A, B, C, C2 and G commands byte-identical (checked).
- **Seeds (proposed):** 3 per arm for A, G, C2 and S: seed 42 (existing for A, G)
  plus 43 and 44, via the runner's `SEED`.
- **GPU (D26, 2026-11-12):** Google Colab A100, fp16, `EXPECTED_GPU` set to the
  card's exact name. Arms compared with each other run on the A100: arm A (and G
  if compared) is rerun once on the A100 as the reference for S; seeds 43 and 44
  of every arm also run there. Seed-42 V100 results stay as reported.
- **Analysis:** paired bootstrap ΔF1 and exact McNemar (section 6) for S vs A,
  S vs G and C2 vs A per seed, plus mean ± SD over seeds. Test once per frozen
  arm and seed. WDC is the development set; Companies and Geo-ER would get the
  frozen method only.

### A7 — 2026-11-25 (revised 2026-11-30), WDC at three seeds — signed off by the researcher 2026-11-30

Supersedes the seeds and GPU lines of A6 (A6's arm S definition is unchanged)
and records D27 (arm C dropped for now) for WDC.

- **Arms (revised 2026-11-30, D29):** G, A and S at seeds 43 and 44 (6 new
  runs). B, C and C2 are not run (D27, D29). **Seed 42 is not rerun** (researcher,
  2026-11-30, time): the existing seed-42 runs are used — G and A on the V100
  (2026-10-26/27), S on a T4 (2026-11-12, same recipe). The researcher accepts the
  card difference at seed 42; it is disclosed wherever the three seeds are pooled.
- **Card (revised 2026-11-30, D29):** the 6 new runs (seeds 43, 44) on the NVIDIA
  T4 (Colab), recorded per run (`EXPECTED_GPU` = the card's exact name). Seed 42
  stays mixed (V100 for G and A, T4 for S), see above.
- **Sessions:** split as needed because Colab sessions disconnect (e.g. one seed
  or one arm per session); the split does not change the recipe.
- **Seed-42 runs:** A and G (V100) and S (T4, 2026-11-12) are pooled with seeds
  43 and 44, with the card difference disclosed; B and C (V100) stay as historical
  results.
- **Recipe, bundles, analysis:** unchanged (section 5; A6; section 6). Paired
  bootstrap pooled over seeds plus per-seed McNemar, as for Companies and Geo-ER.
