# CLAUDE.md

Long-document, multi-task binary classifier: DistilBERT + LoRA encodes overlapping chunks, attention pooling merges them into one document vector, and a per-task linear head produces one logit. Plain scripts in `src/`, not a package. Design rationale is in `README.md` and `data/Long Document Multi.docx`.

## Commands

Run from the repo root (data, checkpoint and MLflow paths are relative to it).

```
uv sync                           # create/update .venv from uv.lock
uv run python src/train.py        # train, validate each epoch, write model.pt
uv run python src/inference.py    # load model.pt and score a sample; needs a prior train
uv run mlflow ui --backend-store-uri sqlite:///experiments/mlflow_local.db
uv add <package>                  # add a dependency; commit pyproject.toml and uv.lock
```

There are no tests or linter. To check a change, run both scripts.

- **GPU:** `get_device()` in `model.py` picks CUDA if available, else CPU. On Windows and Linux, torch comes from the CUDA 13.4 index set in `pyproject.toml`.
- **MLflow:** `train.py` logs to `experiments/mlflow_local.db` (gitignored) unless `MLFLOW_TRACKING_URI` is set. `experiments/mlflow.db` is tracked run history; opening it with the locked MLflow migrates its schema in place, so work on a copy.
- **Checkpoints:** `model.pt` (gitignored) holds only trainable weights (LoRA, projection, pooling, heads), plus config and task IDs. Changing the architecture or LoRA targets means retraining.

## Data flow

1. `src/dataset.py`: tokenizes into 512-token chunks. `stride=64` is the *overlap*, not the step. Each item is a list of variable-length chunk tensors.
2. `src/collate.py`: flattens all documents' chunks into one list and records `chunk_counts`. Tensors are not padded here.
3. `src/model.py`: pads, encodes all chunks at once, takes the CLS vector, projects 768 → 512 → 256, then uses `chunk_counts` to slice chunks back into documents for pooling. Chunk order must be preserved throughout.
4. Each document has one `task_id`, which selects its head. A batch may mix tasks.

`data/Dataset.xlsx` has 200 rows: `Text` (4 blank), `Labels` (class 0-3), and one-hot columns `0`-`3` whose headers are **integers**, so use `df[1]`, not `df["1"]`. Task N means "is this class N?".

## Known limitations

- `data/Dataset.xlsx` is a dummy dataset for demonstrating the pipeline, so expect poor metrics. They say nothing about how good the model is.
- `train.py` trains tasks 1-3 only, on the first 20 rows, with no split seed. Validation is about 4 documents per task, so its metrics are very noisy.
- The training loader doesn't shuffle, so batches arrive grouped by task.
- The test split is built but never evaluated.
- `max_chunks_per_doc` is never enforced, so a very long document can exhaust GPU memory.
- LoRA settings, chunk size and batch size are hardcoded outside `config.py`, and `dataset.py` hardcodes the tokenizer name.
