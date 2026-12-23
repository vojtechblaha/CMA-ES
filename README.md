# Ranking-based surrogate selection for CMA-ES

Surrogate-assisted CMA-ES where a learned selector chooses one surrogate per generation.
The selector predicts each surrogate's **ranking loss** on the current population (Kendall,
weighted Kendall or NDCG) and picks the minimum. Two selector families:

- **Custom PFN**: trained per leave-one-function-out fold on the search history.
- **TabPFN V3** (frozen): in-context regression on the 1,000 nearest corpus states, described by
  ELA, DeepELA or learned attention features.

Portfolio: `lq_linear`, `lq_quadratic`, `gp_matern`, `rf`, `svm_rank`, with one common evolution
control (top 50% truly evaluated). The original seven-bundle improvement target remains
available as `--prediction_target improvement`.

## Setup

```shell
make install          # uv venv + dev extras + pre-commit hooks
python -m pytest tests -q
```

CUDA build of PyTorch:

```shell
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

The TabPFN V3 selector needs a separate Python 3.11 environment, `requirements-tabpfn-v3.txt`,
pflacco and an accepted Prior Labs V3 license: see
[docs/pipelines.md](docs/pipelines.md#foundation-dependencies). Never commit API keys.

## Usage

Everything runs through `examples/run_coco_experiment.py`, in three stages per experiment:
generate a dataset (`--generate_dataset`), train the held-out model (`--train_decision_model`),
then evaluate. A minimal ranking run (CPU, seconds):

```shell
python examples/run_coco_experiment.py --experiment_name demo --prediction_target ranking --generate_dataset --function_id 1 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --max_generations 4 --max_true_evals 24 --pop_size 6
python examples/run_coco_experiment.py --experiment_name demo --prediction_target ranking --ranking_metric kendall --train_decision_model --function_id 2 --dimension 2 --seed 42 --train_epochs 1 --train_hidden_dim 16 --train_batch_size 2 --train_steps_per_epoch 1 --train_shuffle_buffer 4 --device cpu
python examples/run_coco_experiment.py --experiment_name demo --prediction_target ranking --ranking_metric kendall --function_id 2 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --max_generations 4 --max_true_evals 24 --pop_size 6 --no_coco_postprocessing
```

Outputs go to `results/<experiment_name>/`. Details (targets, metrics, controls, shared
initialization, matched improvement controls, foundation selector, batch runs):
[docs/pipelines.md](docs/pipelines.md).

## Layout

| Path | Contents |
|---|---|
| `src/pfn_cmaes/` | Library: `experiment.py` (main loop), `ranking.py`, `controllers/`, `decision/` (PFN, TabPFN, baselines, precomputed banks), `surrogates/`, `optimizers/`, `training/`, `storage/`, `coco/` |
| `examples/run_coco_experiment.py` | Main CLI |
| `scripts/local/` | Analyses and audits (E00, E01, GREEDY, corpus audit, bank builder) |
| `scripts/remote/pbs/jobs/` | MetaCentrum PBS jobs (corpus collection, attention heads, banks, analyses) |
| `landscape_analysis/` | ELA, DeepELA and attention-feature implementations |
| `tests/` | Unit, CLI and smoke tests |
| `docs/` | [Pipelines](docs/pipelines.md), [COCO evaluation graphs and tables](docs/coco_evaluation.md) |

`results/`, `eval_results/` and `outputs/` hold generated data and are not committed.
Script usage: [scripts/README.md](scripts/README.md).

## Interfaces

```python
Surrogate.predict(history_x, history_y, query_x) -> SurrogatePopulation
EvolutionControl.select_and_evaluate(surrogate_population, objective) -> EvolutionControlResult
DecisionModel.score(state, surrogate_names) -> SurrogateDecision
```
