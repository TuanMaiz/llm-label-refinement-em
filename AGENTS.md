# AGENTS.md

Notes for coding agents (and people) working in this repository. Read `README.md` first: it
describes the method, the pipeline and the layout.

## What this repository is

The code and cleaned run outputs for a paper on LLM labels for entity matching. A large
language model labels training pairs, a detector flags pairs whose label is likely wrong,
and compact students train on hard or soft labels. The results in `results/` are final;
the code exists to reproduce them.

## Commands

Run everything from the repository root.

```bash
pip install -r requirements.txt                 # Colab: requirements-colab.txt
python -m unittest discover -s tests -t .       # unit tests, CPU only
python -m <module> --help                       # options of any pipeline step
bash scripts/<runner>.sh                        # usage of a Qwen3-Reranker runner
```

Tests that need benchmark data skip when it is missing. Run the tests after every change.

## Rules

1. **No benchmark data in git.** `data/raw/`, `data/cache/` and `outputs/` are ignored; keep
   it that way. MaDI-Bench Companies and Geo-ER Pittsburgh must never be committed or
   published in any form, including files derived from them that carry records, pair IDs or
   labels. WDC Products is not redistributed either.
2. **No secrets.** The OpenRouter key lives only in `.env`, which is ignored. Never print it,
   log it or commit it.
3. **No paid calls or training without the human's approval.** Labelling is a dry run unless
   `--confirm-paid-labeling` and `--spend-ceiling-usd` are given. Training, validation and test
   steps need their own `--confirm-*` flags (`--confirm-oof-training`, `--confirm-full-training`,
   `--confirm-validation`, `--confirm-test`). Never add these flags yourself.
4. **Gold labels stay out of the method.** Train gold labels are read only by the final
   analyses in `analysis/`. Validation gold selects checkpoints and thresholds. Test labels are
   used once per frozen arm. Do not use gold labels to design or tune the detector or the
   treatment.
5. **Do not edit `results/`.** It holds the published outputs of the paper's runs: pair IDs are
   SHA-256 hashed and gold labels are removed. Never add raw pair IDs, records or labels there.
6. **Do not edit the experiment contracts in `plans/`.** The code hashes these files, so a
   change breaks the recorded hashes of earlier runs.
7. **Keep the safety checks.** Steps refuse to overwrite earlier outputs, check source
   SHA-256 values against `configs/datasets/`, and write test sets only on request. Do not
   weaken these checks to make a command pass.

## Conventions

- Python 3.10 or newer; files in `snake_case.py`; schemas as Pydantic `BaseModel`s with
  explicit fields.
- Keep the official benchmark splits. Namespace caches and pair IDs by dataset and version.
- Add or update a test in `tests/` with every code change.
- Claims about results must match the files in `results/`.
