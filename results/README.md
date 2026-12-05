# Run results

Outputs of every training run reported in the paper, cleaned so that no benchmark content is
published. Rebuilt by `scripts/build_public_results.py` in the authors' working repository.

## What was removed

- The gold label of every pair (`label` in the prediction files).
- Raw pair IDs. Each `pair_id` is replaced by the SHA-256 hex digest of the original ID.
- Logs, LoRA adapters, merged models and resume points.

To check a number against the gold labels, download the benchmark, prepare it with the
scripts in `data/`, hash its pair IDs the same way and join:

```python
import hashlib, json
digest = lambda pair_id: hashlib.sha256(pair_id.encode("utf-8")).hexdigest()
gold = {digest(r["pair_id"]): r["label"] for r in map(json.loads, open("data/cache/.../test.jsonl"))}
```

Recomputing test match F1 this way reproduces `test-metrics.json` for all 87 runs.

## Layout

| Folder | Student | Benchmark | Runs |
|---|---|---|---|
| `wdc-qwen-oof/`, `madi-companies-oof/`, `geo-er-oof/` | Qwen3-Reranker-0.6B | WDC, Companies, Geo-ER | out-of-fold predictions (3 folds, merged in `oof_predictions.csv`) |
| `wdc-qwen-treatment/` | Qwen3-Reranker-0.6B | WDC | seed 42: `arm-G`, `arm-A`, `arm-B`, `arm-C` (C is an earlier treatment not reported in the paper), Tesla V100 |
| `arm-S-explore/arm-S-explore/` | Qwen3-Reranker-0.6B | WDC | arm S, seed 42, Tesla T4 |
| `wdc-qwen-t4/` | Qwen3-Reranker-0.6B | WDC | arms G, A, S at seeds 43 and 44, Tesla T4 |
| `madi-companies-qwen-g4/` | Qwen3-Reranker-0.6B | Companies | arms G, A, S at seeds 42–44 (`arm-X` is seed 42) and B at seed 42, RTX PRO 6000 |
| `geo-er-qwen-l4/` | Qwen3-Reranker-0.6B | Geo-ER | arms G, A, S, B at seeds 42–44 (`arm-X` is seed 42), NVIDIA L4 |
| `students/<benchmark>/<student>/` | RoBERTa-base, DeBERTa-v3-base | all three | `oof/` and `arm-{G,A,S}-seed{42,43,44}/`, NVIDIA L40 |
| `train-gold-analysis/` | all | all | count-only analyses of the flagged sets (detection quality, Confident Learning baseline, error propagation) |

Arms: G = benchmark gold labels, A = LLM majority labels, S = soft labels on flagged pairs,
B = flagged pairs dropped. `pooled-comparisons.json` in each results folder holds the paired
bootstrap comparisons pooled over the three seeds.

## Files in a run folder

- `test-metrics.json`, `validation-metrics.json`: match F1, macro F1, precision, recall, timing.
- `test-predictions.jsonl`, `validation-predictions.jsonl`: hashed pair ID, prediction and
  probabilities per pair.
- `run/training_summary.json`: recipe, training history per epoch, chosen threshold, timing.
- `run/decision_threshold.json`, `run/checkpoint_manifest.json`: threshold and weight hashes.
- `preflight/`, `inputs.json`, `test-contract.json`: the frozen inputs and runtime of the run.
