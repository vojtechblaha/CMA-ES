# Research scripts

Run commands from the repository root with the project environment activated. Data paths remain relative to that root.

| Location | Purpose |
|---|---|
| `local/` | Result analysis, COCO instance verification, and paper figures |
| `local/oracle/` | Held-out PFN oracle-agreement evaluation and summaries |
| `remote/` | Cluster analysis wrappers |
| `remote/pbs/jobs/` | Dataset generation, training, and evaluation job arrays |
| `remote/pbs/jobs/eval_fixed_models/` | Original seven fixed-policy baselines |
| `windows/` | Existing batch launchers for COCO graphs, tables, and TabPFN surrogate experiments |
| `legacy/` | Earlier plotting sweep and image-grid helpers |

The main three-stage Windows pipeline remains at `pipelines.bat` in the repository root. The root modules `coco_eval_graph.py` and `coco_eval_table.py` remain in place because analysis scripts import or invoke them.

## Matched PFN evaluation

The matched protocol uses BBOB dimension 5, functions 1–24, instances 1–15, CMA-ES seed 42, population size 10, and a budget of 1,000 true evaluations. Submit jobs from the repository root on the cluster:

```bash
qsub scripts/remote/pbs/jobs/eval_pfn_v1_matched.sh
qsub scripts/remote/pbs/jobs/eval_round_robin_matched.sh
qsub scripts/remote/pbs/jobs/eval_uniform_random_matched.sh
```

See [the dynamic-baseline instructions](remote/pbs/jobs/DYNAMIC_BASELINES.md) for seed mapping, expected outputs, and transfers. Job scripts use MetaCentrum paths; check `PROJECT_HOME` and container paths before submission.

```bash
python scripts/local/analyze_fixed_vs_pfn.py --help
python scripts/local/analyze_dynamic_baselines.py --help
python scripts/local/surrogate_usage_distribution.py --help
python scripts/local/oracle/evaluate_pfn_oracle_agreement.py --help
python scripts/local/oracle/summarize_oracle_agreement.py --help
```

The dynamic analysis defaults to ten selector seeds. For the existing nine-seed transfer, use:

```bash
python scripts/local/analyze_dynamic_baselines.py --expected-uniform-seeds 9 --out eval_results/dynamic_baselines_v1_matched_9seeds
```

For deterministic baselines while random-selector runs are pending, point `--baseline-root` at a directory containing `round_robin/` but no `uniform_random/seed_*` directories and pass `--expected-uniform-seeds 0`.

## Paper figures

These commands consume the existing matched-analysis CSVs and write PDF/PNG figures. Use `--help` to select other inputs or output directories.

```bash
python scripts/local/plot_pfn_v1_matched_paper_figures.py
python scripts/local/plot_pfn_v1_matched_function_heatmap.py
```

## Windows and legacy helpers

```powershell
.\scripts\windows\pipeline-generate_graphs.bat
.\scripts\windows\pipeline-generate_tables.bat
.\scripts\windows\pipeline-tabpfn_cma_es.bat
python scripts/legacy/graph_generator.py
python scripts/legacy/graph_summarizer.py --help
python scripts/legacy/table_summarizer.py --help
```

The three batch files retain their existing experiment lists and budgets. The legacy helpers expect `exdata-meta/` or `coco_plots/` and are separate from the matched evaluation.

## Local artifacts

Keep raw runs and checkpoints in `results/`, derived reports in `eval_results/`, and presentation/workbook deliverables in `outputs/`. These directories are ignored and are not included in source-control commits. Existing local files are preserved when a generated snapshot is removed from the Git index. Store research data separately before deleting a checkout.

`coco_cache/`, temporary renders in `tmp/`, Python/test/lint caches, and root `*.tar.gz` transfer archives are also ignored. Delete a transfer archive only after checking that its extracted files are complete and identical. The optional `landscape_analysis` source tree and foundation-model weights are required for the foundation experiments described in the main README.
