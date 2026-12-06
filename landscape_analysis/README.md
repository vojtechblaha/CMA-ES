# Low-memory CMA-ES experiment summarizer

Replacement for `main_summarize_results.py`, with the existing dependency `landscape_embeddings.result_aggregation` and `_bootstrap.py` from your project **unchanged**.

## Installation

1. Back up your original `main_summarize_results.py`.
2. Copy this file into the **same directory** as the original script, replacing it. Keep `_bootstrap.py` and the `src/landscape_embeddings/` package.
3. Run from your project root:

```bash
python -u main_summarize_results.py --csv results/summary.csv --raw-csv results/summary_raw.csv --log-every 10 2>&1 | tee summarize.log
```

For every historical run (larger output):

```bash
python -u main_summarize_results.py --csv results/summary.csv --all-runs-csv results/all_runs.csv --log-every 5 2>&1 | tee summarize.log
```

For a single input file:

```bash
python -u main_summarize_results.py --results results/embedding_only/metrics.jsonl --csv results/summary_without.csv --log-every 5 2>&1 | tee summarize_without.log
```

Temporary on-disk SQLite staging is removed on normal completion. Use `--work-dir /storage/brno2/home/YOUR_NAME/tmp` to choose a disk with enough free space. Progress logs appear in your terminal and in `summarize.log`.

## Memory design

- Reads JSONL **one record at a time** (does not use `read_text().splitlines()`).
- Deduplicates per family/holdout in temporary on-disk SQLite, using the existing `latest_results_per_holdout` helper to select between duplicate entries.
- Generates optional raw/all-run CSVs with two streaming passes from disk to handle variable target columns.
- Computes configuration and per-target statistics one family at a time.
- Avoids quadratic list scanning of all experiments for each summary row.
- Prints progress with timestamps. Doesn't print enormous tables beyond the first 30 rows.

## Compatibility and caveats

This is an adaptation of the uploaded script; its dependencies and exact deduplication key are defined in `landscape_embeddings.result_aggregation`, which wasn't included. The implementation uses `result_family_key(r)` together with `test_function` as the on-disk holdout key. If the external helper treats multiple records with this key as distinct, it aborts rather than silently dropping them. Test first against a small dataset and compare the original script's CSV outputs when possible.

It still loads the records of **one family** into memory to call the original `pooled_balanced_accuracy`. If a single family contains very large nested results, that specific helper may still require optimization. The temporary SQLite store requires disk space roughly proportional to the input JSONL size, and more when `--all-runs-csv` is used.

`Killed` by itself doesn't prove an OOM event. Check the job memory limit / exit code, `sacct`, or `dmesg` (permissions permitting) if it recurs.
