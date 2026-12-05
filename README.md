# LLM-Based Data Labeling and Uncertainty-Aware Label Refinement for Compact Entity Matching Models

Code for the paper of the same title. A large language model (GPT-5.6 Sol, three labelling
passes, majority vote) labels the training pairs of an entity-matching benchmark. Compact
students learn from those labels. The method flags training pairs whose LLM label is likely
wrong, and softens the label of the flagged pairs instead of trusting or dropping them.

- **Detection.** A pair is flagged when the three LLM passes disagree (2 of 3), or when the
  student's out-of-fold prediction disagrees with the LLM label.
- **Soft labels.** On flagged pairs only, the training target becomes
  `0.5 × LLM label + 0.5 × out-of-fold p(match)`. All other pairs keep the LLM label.
- **Students.** Qwen3-Reranker-0.6B, RoBERTa-base and DeBERTa-v3-base, all trained with LoRA
  (rank 8, alpha 16, learning rate 2e-4, effective batch 16, up to 10 epochs, early stopping
  after 3).
- **Benchmarks.** WDC Products (80% corner cases, small train, 100% unseen test), MaDI-Bench
  Companies, and Geo-ER Pittsburgh (OpenStreetMap–Foursquare).

## Setup

Python 3.10 or newer, with a CUDA build of PyTorch for training.

```bash
pip install -r requirements.txt
```

On Google Colab, where PyTorch is preinstalled, use `requirements-colab.txt` instead.
Labelling calls OpenRouter: copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`.

## Data

No benchmark data is included. Download each benchmark from its authors and place it under
`data/raw/`:

| Benchmark | Source | Expected location | Preparation |
|---|---|---|---|
| WDC Products | https://webdatacommons.org/largescaleproductcorpus/wdc-products/ (pair-wise zip `80pair.zip`) | `data/raw/wdc_products/80pair.zip` | `python -m data.prepare_wdc --source data/raw/wdc_products/80pair.zip` |
| MaDI-Bench Companies | https://github.com/wbsg-uni-mannheim/MaDI-Bench | `data/raw/madi_companies/062058d/` | `python -m data.prepare_madi_companies prepare` |
| Geo-ER Pittsburgh | https://github.com/PasqualeTurin/Geo-ER | `data/raw/geo_er/osm-fsq-pit-83063f7/` | `python -m data.prepare_geo_er prepare` |

The preparation scripts check the SHA-256 of every source file against the profiles in
`configs/datasets/`, so a different download version fails loudly. Test sets are written only
on request (`materialize-test --confirm-test`), so that test pairs cannot leak into earlier steps.

## Pipeline

Most steps refuse to overwrite earlier outputs and record hashes of their inputs. Run
`python -m <module> --help` or `bash scripts/<runner>.sh` without arguments for the full options.

1. **LLM labels, three passes.**
   `supervision.run_full_labeling_wdc`, `supervision.run_full_labeling_companies` and
   `supervision.run_full_labeling_geo_er`. Paid calls need `--confirm-paid-labeling` and
   `--spend-ceiling-usd`; the default is a dry run. For WDC, pass `--no-reuse-existing`: the
   paper's first WDC pass reused 300 labels from an earlier screening run that is not published.
2. **Majority vote.** `supervision.build_teacher_consensus` (WDC) or the `majority` action of
   the Companies and Geo-ER labelling runners.
3. **Out-of-fold folds.** `supervision.prepare_oof_folds build` splits the LLM-labelled training
   set into three folds.
4. **Out-of-fold predictions and training runs.**
   - Qwen3-Reranker: `scripts/run_wdc_qwen_oof.sh`, `scripts/run_madi_companies_oof.sh`,
     `scripts/run_geo_er_oof.sh`, then the arm runners `scripts/run_wdc_qwen_treatment_arms.sh`,
     `scripts/run_madi_companies_arms.sh`, `scripts/run_geo_er_arms.sh` with arm `G` (gold
     labels), `A` (LLM labels) or `S` (soft labels). Arm `B` (flagged pairs dropped) was run
     for this student only: WDC and Companies at seed 42, Geo-ER at seeds 42–44. The runners
     also accept arm `C`, an earlier treatment that the paper does not report.
   - RoBERTa and DeBERTa: one command per student and benchmark runs the out-of-fold
     predictions, the soft-label data and arms G, A and S at seeds 42, 43 and 44. Every step
     resumes after an interruption.
     ```bash
     python -m experiments.student_jobs plan --student roberta-base --dataset madi_companies
     python -m experiments.student_jobs pipeline --student roberta-base --dataset madi_companies --confirm
     ```
5. **Soft-label data.** `supervision.build_soft_target_dataset build --dataset <name>` for the
   reranker, and `--student <id> --oof-dir <folder>` for a cross-encoder (done by
   `student_jobs`).

## Analysis

| Script | What it computes |
|---|---|
| `analysis.pooled_comparison` | Paired bootstrap over test pairs, pooled over seeds (95% CI, two-sided p), plus exact McNemar per seed |
| `analysis.train_gold_detection` | Share of wrong LLM labels inside and outside the flagged set, per student and benchmark |
| `analysis.detection_baselines` | The flagged set compared with Confident Learning on the same out-of-fold predictions |
| `analysis.error_propagation` | Where the LLM's label errors fall (WDC pair types) and whether they reach the test predictions |
| `analysis.verify_error_propagation` | Independent recomputation of the error-propagation numbers from the raw files |

Train gold labels are used only in these final analyses, never to design or tune the method.

## Results

`results/` holds the outputs of every run reported in the paper: metrics, training summaries,
per-pair predictions and the pooled comparisons. Gold labels and raw pair IDs are removed; pair
IDs are SHA-256 hashed so anyone with the benchmark can join them back. See `results/README.md`.

## Tests

Run from the repository root. Tests that need benchmark data skip when it is missing.

```bash
python -m unittest discover -s tests -t .
```

## Layout

```text
analysis/            statistics and final analyses
configs/             dataset profiles, labeller settings, student configurations
data/                benchmark preparation and serialization
experiments/         training, evaluation and the cross-encoder job runner
labeller-screening/  OpenRouter labelling engine and settings
models/              student models (generative reranker, cross-encoder)
plans/               the experiment contracts referenced (and hashed) by the code
results/             run outputs reported in the paper (cleaned, see results/README.md)
scripts/             runners for the Qwen3-Reranker runs
supervision/         labelling, majority vote, folds, detection and soft-label data
utils/               artifact contracts, checkpoints, metrics, runtime helpers
tests/               unit tests (CPU only)
AGENTS.md            rules for coding agents working in this repository
```

## Licence

Code: MIT, see `LICENSE`. The benchmarks keep their own licences and are not redistributed here.

## Citation

To be added.
