# PFN-driven surrogate selection for CMA-ES

This repository contains a research-grade experimental skeleton for **surrogate-assisted CMA-ES** where a **decision model** (later e.g. PFN-based) selects one surrogate + evolution-control pair at each generation.

## Prerequisites

### Python

You need to have python installed on your system.
It is recommended to use [uv](https://docs.astral.sh/uv/guides/install-python/) or [pyenv](https://github.com/pyenv/pyenv).

### UV

Although the structure allows using whatever build-tool you want, it's better to use [uv](https://github.com/astral-sh/uv).

### Setting up environments

```shell
make install
```
or
```shell
pip install -e .
```

### pre-commit

Consider installing [pre-commit](https://pre-commit.com/) to run checks automatically.

Install pre-commit tool:
```shell
uv tool install pre-commit
```

Install git hooks:
```shell
uv tool run pre-commit install
```

Trigger check manually on all files:
```shell
uv tool run pre-commit run --all-files
```

Download TabPFN:
```shell
$env:TABPFN_TOKEN="tvuj_api_key"
python -c "from tabpfn import TabPFNRegressor; TabPFNRegressor().fit([[0.0],[1.0]], [0.0, 1.0])"
```
Api key here: https://ux.priorlabs.ai/account/licenses

## Main ideas

There are three pipeline stages:

1. **Dataset generation mode** (`generate_dataset=True`)
   - all surrogate bundles are run in parallel on the same CMA-ES generation,
   - each bundle is evaluated by a **one-step counterfactual lookahead**,
   - the real optimizer still advances using only **purely true evaluations**,
   - dataset records are saved continuously for later PFN training.

2. **Training mode** (`train_decision_model=True`)
   - training PFN decision model

3. **Decision mode**
   - the decision model scores all available surrogate bundles,
   - the best bundle is selected,
   - its merged ranking is passed into CMA-ES,
   - generation-level logs are stored.


## Package structure

- `paper/` — [paper outline and ordered experiment plan](paper/README.md)
- `scripts/` — [analysis tools, PBS jobs, and Windows launchers](scripts/README.md)
- `results/`, `eval_results/`, and `outputs/` — local generated data and research artifacts, excluded from Git
- `config.py` — experiment configuration dataclasses
- `interfaces.py` — abstract interfaces for surrogates, evolution control, decision model, optimizer backend
- `experiment.py` — main orchestration loop
- `controllers/dataset_generator.py` — dataset generation logic with counterfactual lookahead
- `controllers/decision_controller.py` — surrogate selection logic
- `optimizers/cmaes.py` — cloneable pycma backend
- `storage/` — JSONL logging utilities
- `coco/runner.py` — COCO execution wrapper
- `stubs/` — simple dummy components for smoke tests

## Expected surrogate API

Each surrogate is a class implementing:

```python
predict(history_x, history_y, query_x) -> SurrogatePopulation
```

## Expected evolution-control API

Each evolution control strategy implements:

```python
select_and_evaluate(surrogate_population, objective) -> EvolutionControlResult
```

## Expected decision model API

The PFN decision model later implements:

```python
score(state, surrogate_names) -> SurrogateDecision
```

## CUDA support

```bash
uv pip uninstall torch torchvision torchaudio
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```


## Prediction targets and the three pipelines

The paper's experiment is implemented by `examples/run_coco_experiment.py` and the shared
`src/pfn_cmaes/` package. `--prediction_target improvement` (the default) preserves the seven
original surrogate/control bundles, their lookahead utilities, multilabel BCE training, and
maximum-score selection. Existing datasets and checkpoints without target metadata remain
compatible with this mode. The separate TabPFN-surrogate examples remain independent experiments. The optional
foundation selector below reuses the feature extractors from `landscape_analysis/`.

`--prediction_target ranking` changes the supervised target to current-population ranking loss:

1. **Generate:** fit all surrogates using only the history preceding the current generation;
   predict the same candidate population; evaluate every candidate once with the real objective.
   Save `true_ranks` and `surrogate_ranks[name]`, aligned with rows of `candidate_x`.
   Also save `true_y` and `surrogate_predictions[name]` for inspection. Ranks are one-based,
   ascending (minimization), with average ranks for ties: `[9, 2, 2] -> [3, 1.5, 1.5]`.
   These are per-candidate ranks, not sorted candidate-index permutations. The real CMA-ES
   trajectory still advances exclusively on true evaluations. No evolution control or
   counterfactual lookahead is needed to label raw surrogate predictions.
2. **Train:** choose `--ranking_metric`; compute distances from the saved ranks while streaming
   JSONL. Reuse the same PFN backbone, featurizer, history cap, optimizer, and LOFO split.
   Train all action outputs by MSE on sigmoid-transformed predictions in `[0, 1]`.
   Ranking labels and current true values are never PFN inputs. As before, the initial record
   with no evaluated history is saved but excluded from training.
3. **Test:** predict one distance per surrogate and choose the minimum (exact ties use portfolio
   order). Apply the common evolution control to that surrogate, then use the existing merge,
   CMA-ES update, history, budget and stopping logic. No oracle rankings are evaluated at test
   time. Logs include `metadata.decision_metadata.predicted_distances`; `decision_goodness`
   is the negative distance, keeping the existing higher-is-better logging convention.

The ranking portfolio has five actions: `lq_linear`, `lq_quadratic`, `gp_matern`, `rf`, and
`svm_rank`. Model implementations and their hyperparameters are unchanged. The two original
GP actions collapse into one when their controls are identical; `real_only` is not a predictive
surrogate and is excluded. This action-space change is deliberate. Use the original mode for
comparison with the seven-policy results in the paper.

### Ranking metrics

These are three established, complementary ranking criteria, not a claim that any one is
universally state of the art. All implemented losses are in `[0, 1]`, and smaller is better.
The metric is selected at **training** time, so one collected dataset supports all three.

| `--ranking_metric` | Definition and interpretation |
| --- | --- |
| `kendall` (default) | `(1 - tau_b) / 2`, Kendall's tie-corrected pairwise correlation. Equal importance for all pairs. |
| `weighted_kendall` | `(1 - tau_w) / 2`, additive hyperbolic weighted Kendall correlation. Item weight is `1 / (1 + q_i)`, where `q_i` is zero-based minimum true rank. Pair weight is the sum of item weights. Thus mistakes near the true optimum matter more; tied truth items have equal weights. |
| `ndcg` | `1 - NDCG` over the whole population, with linear relevance `n - true_rank`, discount `1 / log2(position + 1)` for one-based positions, and expected DCG over tied surrogate scores. Emphasizes placing good points first. |

A singleton or constant true population has loss zero because there is no true ordering to
recover. For Kendall metrics, a constant surrogate against nonconstant truth has loss `0.5`
(no ordering information). NDCG uses its expected tied-order loss instead. Invalid/nonfinite
ranks are rejected, not silently replaced. The NDCG loss of a reversed ordering need not be one.

Definitions: [SciPy Kendall tau-b](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html),
[Vigna: A Weighted Correlation Index for Rankings with Ties](https://arxiv.org/abs/1404.3325),
[Wang et al.: A Theoretical Analysis of NDCG Type Ranking Measures](https://proceedings.mlr.press/v30/Wang13.html).

### Common evolution control

In ranking mode, `--evolution_control` selects one control shared by all five models:

| Value | Default parameters (as in the original portfolio) |
| --- | --- |
| `top_fraction` (default) | `fraction=0.5` |
| `uncertainty` | `top_fraction=0.3`, `uncertainty_fraction=0.2` |
| `lifelength` | `initial_lifelength=1`, `min_lifelength=1`, `max_lifelength=5`, `top_fraction=0.5`, agreement thresholds `0.7/0.3` |
| `dts` | `refresh_interval=5`, `partial_fraction=0.3`, exploit multipliers `1.2/0.8`, `agreement_threshold=0.65` |
| `all` | Evaluate every candidate truly |

Override constructor arguments with the JSON object `--evolution_control_kwargs` (for example,
`{"fraction": 0.3}` for `top_fraction`; quote JSON according to your shell). All surrogates share
one control instance, so adaptive state follows generations even when the selected surrogate
changes. The existing uncertainty-control fallback for models without uncertainty is preserved.
Use the same control and kwargs at generation, training and testing; metadata checks reject
incompatible datasets/checkpoints. Use separate experiment names for different controls.

### Shared online initialization

For the new study, add `--warmup_true_evals 100 --pop_size 10` to every online
evaluation command, including fixed, random, round-robin, and learned selectors.
The first ten populations use pure CMA-ES: every candidate is truly evaluated,
with no selector queries or surrogate predictions. These 100 evaluations count
inside `--max_true_evals`. With `top_fraction` at 0.5, subsequent populations use
five true evaluations. Warm-up logs have `surrogate_name: null`, empty decision
scores, and `decision_metadata.warmup: true`; summaries record requested, required,
and actual warm-up counts. Model/checkpoint loading still happens at startup.

The argument must be non-negative and a multiple of the population size. When
enabled, a run stops before an update that cannot fit its remaining true budget;
it never shrinks the population or changes the control fraction to use a remainder.
For controls other than `EvaluateTopFraction`, the guard conservatively reserves
a full population and can leave more budget unused. Feature-based selectors also
require at least 100 preceding true observations. Round robin and random policies
keep their existing absolute-generation indexing; the first post-warm-up decision
has generation index ten in this protocol.

The default is zero, preserving the previous custom-PFN initialization and the
feature path's automatic warm-up. Dataset collection remains an all-true trajectory
and ignores this online initialization setting. Use separate output experiment
names for warm-up and legacy runs because JSONL logs append.

### Matched improvement controls

Collect ranking and improvement labels together for a controlled target comparison:

```bash
python examples/run_coco_experiment.py --experiment_name matched_targets --prediction_target ranking --evolution_control top_fraction --collect_improvement_labels --generate_dataset --function_id 1 --dimension 5 --instances_start 1 --instances_end 1 --seed 42 --pop_size 10 --max_generations 20 --max_true_evals 200
```

Repeat collection for the other training functions before training held-out folds.
Each joint record contains candidate-aligned ranks plus improvement utilities for
the same five surrogates and state. A utility is the positive improvement of the
best point in a cloned optimizer's next population over the preceding incumbent,
divided by five. Current-population truth is reused; each eligible state costs
another 50 offline objective calls for five ten-point look-ahead populations.
The initial empty-history record has no eligible utility labels.

Auxiliary labeling restores NumPy's random state and uses common draws across
actions. It bypasses the trajectory's feature recorder and does not advance its
history or true-evaluation budget. Its actual calls are logged separately as
`auxiliary_true_evaluations` in dataset metadata and run summaries. A collection
COCO observer sees both trajectory and auxiliary calls, so collection traces are
not online benchmark results. This reuse protocol assumes noiseless objectives.

Train on the joint corpus using `--prediction_target improvement_bce` for I_BCE
or `--prediction_target improvement_mse` for I_MSE. Both require the five-model
portfolio and top fraction 0.5. I_BCE retains the previous positive-label rule
and BCE selection behavior. I_MSE predicts one minus statewise min–max utility,
with zero loss for all actions when utilities are equal; it uses sigmoid MSE and
exact minimum selection, like ranking regression. All five formulations exclude
the held-out function and consume the same eligible records. Invalid or missing
joint utility labels fail matched training visibly.

Use the same target at evaluation and add `--warmup_true_evals 100`. Matched
checkpoints have distinct `_improvement_bce.pt` and `_improvement_mse.pt` suffixes;
missing or incompatible checkpoints fail without a dummy fallback. The original
`--prediction_target improvement` still uses its seven bundles and old filenames.
The [matched-controls pilot](scripts/README.md#matched-target-pilot) exercises the
complete collection, training, and evaluation path.

### Reproducible small runs

Run from the repository root using a Python environment with this package installed. These
commands are deliberately small CPU smoke tests, not scientifically meaningful training runs.
They use dimension 2, one instance, population 6, four generations, and one training step.
Function 1 supplies training data; function 2 is held out and used for testing. In full LOFO
experiments, generate all 24 functions before training the 24 held-out models.

**Ranking: generate, train, test.** The first three commands exercise Kendall; the next four
reuse the same dataset for the other metrics. `--no_coco_postprocessing` skips HTML reports
only; COCO evaluation logging remains enabled. Omit it for the original report workflow.

<!-- pipeline-smoke-commands:start -->
```shell
python examples/run_coco_experiment.py --experiment_name ranking_smoke --prediction_target ranking --evolution_control top_fraction --generate_dataset --function_id 1 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --max_generations 4 --max_true_evals 24 --pop_size 6
python examples/run_coco_experiment.py --experiment_name ranking_smoke --prediction_target ranking --evolution_control top_fraction --ranking_metric kendall --train_decision_model --function_id 2 --dimension 2 --seed 42 --train_epochs 1 --train_hidden_dim 16 --train_batch_size 2 --train_steps_per_epoch 1 --train_shuffle_buffer 4 --device cpu
python examples/run_coco_experiment.py --experiment_name ranking_smoke --prediction_target ranking --evolution_control top_fraction --ranking_metric kendall --function_id 2 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --max_generations 4 --max_true_evals 24 --pop_size 6 --no_coco_postprocessing
python examples/run_coco_experiment.py --experiment_name ranking_smoke --prediction_target ranking --evolution_control top_fraction --ranking_metric weighted_kendall --train_decision_model --function_id 2 --dimension 2 --seed 42 --train_epochs 1 --train_hidden_dim 16 --train_batch_size 2 --train_steps_per_epoch 1 --train_shuffle_buffer 4 --device cpu
python examples/run_coco_experiment.py --experiment_name ranking_smoke --prediction_target ranking --evolution_control top_fraction --ranking_metric weighted_kendall --function_id 2 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --max_generations 4 --max_true_evals 24 --pop_size 6 --no_coco_postprocessing
python examples/run_coco_experiment.py --experiment_name ranking_smoke --prediction_target ranking --evolution_control top_fraction --ranking_metric ndcg --train_decision_model --function_id 2 --dimension 2 --seed 42 --train_epochs 1 --train_hidden_dim 16 --train_batch_size 2 --train_steps_per_epoch 1 --train_shuffle_buffer 4 --device cpu
python examples/run_coco_experiment.py --experiment_name ranking_smoke --prediction_target ranking --evolution_control top_fraction --ranking_metric ndcg --function_id 2 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --max_generations 4 --max_true_evals 24 --pop_size 6 --no_coco_postprocessing
```

**Original improvement mode: generate, train, test.** Omitting `--prediction_target` has the
same effect as the explicit `improvement` below.

```shell
python examples/run_coco_experiment.py --experiment_name improvement_smoke --prediction_target improvement --generate_dataset --function_id 1 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --max_generations 4 --max_true_evals 24 --pop_size 6
python examples/run_coco_experiment.py --experiment_name improvement_smoke --prediction_target improvement --train_decision_model --function_id 2 --dimension 2 --seed 42 --train_epochs 1 --train_hidden_dim 16 --train_batch_size 2 --train_steps_per_epoch 1 --train_shuffle_buffer 4 --device cpu
python examples/run_coco_experiment.py --experiment_name improvement_smoke --prediction_target improvement --function_id 2 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --max_generations 4 --max_true_evals 24 --pop_size 6 --no_coco_postprocessing
```
<!-- pipeline-smoke-commands:end -->

Outputs under `results/<experiment_name>/`:

- `f<function>_i<instance>_d<dimension>_s<seed>/dataset.jsonl`: generation records.
- `models/decision_model_dim2_heldout_f2_ranking_<metric>.pt`: ranking checkpoints.
- `models/decision_model_dim2_heldout_f2.pt`: original improvement checkpoint.
- `f2_i1_d2_s42/generation_logs.jsonl`: online decisions, including target and metric metadata.

JSONL logs append, including when testing multiple metrics in one experiment. Use their metric
metadata when filtering; use a fresh experiment/output directory for independent repetitions.
Checkpoints for different metrics have distinct names. Ranking testing fails if its trained
checkpoint is missing; it cannot silently benchmark a random untrained PFN.

The automated smoke test executes all ten commands above in temporary output directories,
checks stored rankings, checkpoint loading, finite losses, minimum-distance decisions, and COCO
output. Run all unit and CLI integration tests with:

```shell
python -m pytest tests -q
```

## TabPFNv3 foundation selector

Add `--model_type tabpfn_v3 --prediction_target ranking` and choose `--feature_extractor`:

| Extractor | Representation and offline training |
| --- | --- |
| `ela` | The previous project's seven classical pflacco feature groups, raw X/y; 55 numeric features in the tested runtime. No training; ELA is not a neural network. |
| `deepela_medium_50d_r10` | Official DeepELA medium-50d checkpoint, stride 1, ten repetitions; 24 features. No training. |
| `tabpfn_attention` | Frozen TabPFNv3 contextual tokens followed by a **trained attention encoder**, 64 output features by default. Train with an auxiliary four-class MLP, then discard that classifier. |

Both token extraction and final ranking regression explicitly select `ModelVersion.V3` rather
than the library's moving default. The attention architecture follows the previous project's
`_AttentionPool`: a learned query, multi-head attention, LayerNorm and a linear projection.
The auxiliary MLP is `Linear -> GELU -> Dropout -> Linear(4)`. Only the attention encoder and
this MLP receive gradients; **TabPFNv3 foundation weights stay frozen**. References:
[official TabPFN version selection](https://github.com/PriorLabs/TabPFN),
[official DeepELA](https://github.com/mvseiler/deep_ela).

**Data generation:** each generation saves the true/surrogate rankings. After 100 real
observations, ELA and DeepELA also save `landscape_features` from exactly the last 100 points
**before** evaluating the current generation. The window follows actual objective-call order,
including when its boundary cuts through a generation; it does not use objective-sorted history.
Attention instead saves frozen `[100, 512]` V3 tokens in compressed content-addressed `tokens/*.npz` files referenced by `landscape_token_file`.
Its learned features cannot be materialized before the LOFO encoder has been trained, so
`landscape_features` is null in the raw attention dataset. Earlier generations have neither
features nor tokens. `--feature_seed 42` is independent of the CMA-ES seed, and extractor
randomness is isolated from the optimizer's NumPy random stream.

**Attention training:** exclude all instances/seeds of `--function_id`, reconstruct each true
trajectory across all collected dimensions, and label each eligible generation using its next
**10 times that trajectory's dimension** true evaluations, using the target definition from
`landscape_analysis/src/landscape_embeddings/data/future_improvement.py`:

- `improvement = max(best_observed - best_future, 0)`;
- divide by `robust_objective_scale(full_observed_prefix)`, the maximum of the 90%-10%
  spread, IQR, scaled MAD and the original numerical floor;
- classify with thresholds `[1e-4, 1e-2, 1e-1]` into classes 0, 1, 2, 3 (a threshold itself
  belongs to the higher class).

The scale/incumbent use the full observed prefix, exactly as in the old experiment; the encoder
sees **only the last 100 points' tokens**. No future observations are encoder inputs. Trajectory
tails without a complete 10D horizon are excluded from auxiliary training, not mislabeled zero.
Train attention + MLP with four-class cross entropy using `--train_epochs`, `--train_batch_size`,
`--train_lr`, `--train_hidden_dim` (MLP width), optional `--train_steps_per_epoch`, and
`--attention_features` (encoder output width, default 64).

Save only the encoder in `models/attention_dim<D>_heldout_f<F>.pt`. The checkpoint records the
training function IDs/dimensions, sample/class counts and target definition, and contains **no MLP
classifier parameters**. Then encode all eligible non-held-out ranking records into
`attention_context/<encoder-checkpoint-sha256>/f*_i*_d*_s*/dataset.jsonl`. This derived bank is
specific to that LOFO encoder and is checked against its fingerprint at inference. Tail records
may enter the ranking context because their current-generation ranking labels are complete,
even if they could not supply a future-improvement class for auxiliary training.

**ELA/DeepELA training:** `--train_decision_model` remains a no-op. No model checkpoint or
auxiliary head is needed for these two representations.

**Testing:** evaluate full generations truly until 100 real observations exist, then compute
features and retrieve the closest `min(--context_size, available)` generation records (default
**1000**). Use all collected dimensions with the same extractor protocol, portfolio and common
evolution control. Exclude the tested function across every dimension, instance and seed
before deriving the feature schema, median imputation, mean/std scaling, and nearest neighbors.
Neighbors use Euclidean distance in standardized feature space; missing ELA features use bank
medians, and all-missing columns are dropped. The bank is held in RAM; only selected rows enter
TabPFN. Online observations never enter this bank.

For each surrogate, the same neighbors' features and its ranking distances form a regression
context. TabPFNv3 `fit` constructs that task without weight optimization. Predict the five
ranking distances, choose the minimum, and apply the unchanged common evolution control.
Predictions are not clipped before selection. Logs contain neighbor identities/function IDs,
distances, actual context size and all predicted ranking distances.

Feature protocol schema 2 records chronological objective-call ordering. Regenerate older
foundation datasets and attention encoders rather than mixing the earlier sorted-history
representations with this protocol.

Use the same extractor protocol, feature seed, portfolio and control for collection and testing.
`--context_experiment NAME` reads another experiment under `--output_dir`, including its learned
attention checkpoint/bank when applicable. `--ranking_metric` can change without recollecting
ELA/DeepELA data; for attention, the same learned head/bank also supports all ranking metrics
because its auxiliary classification objective is independent of them. `--tabpfn_estimators 2`
sets the default inference ensemble size.

### Foundation dependencies

Use a separate Python 3.11 environment. The local foundation pilot uses
`tmp/foundation-venv`; the existing `.venv` remains the custom-PFN environment.
With the Python 3.11 environment activated:

```shell
python -m pip install -r requirements-tabpfn-v3.txt
python -m pip install -e ".[dev]"
python -m pip install --no-deps pflacco==1.2.2
python landscape_analysis/scripts/install_deepela_unified.py
```

As in the previous project, install pflacco without its obsolete numerical dependency pins;
`requirements-tabpfn-v3.txt` specifies the runtime tested with all three extractors. Do not
install `landscape_analysis/requirements-unified.txt` into this environment: it pins TabPFN 2.2.1.
`landscape_analysis/` must be present, or pass its location with `--landscape_project_dir`.
DeepELA's upstream revision tested here is `c0368677461f96a17536111ee947bf111e8b8425`.
Its implementation/checkpoint fingerprint is included in the saved feature protocol.
TabPFNv3 weights must be cached or accessible through your configured Prior Labs account.
The current local pilot reached a license gate; V3 prediction has not passed here.
Complete the V3 license acceptance yourself at https://ux.priorlabs.ai/account/licenses
and configure the account locally. Do not put API keys in Git or experiment logs.
Automated E00 commands and the opt-in foundation smoke test set
`TABPFN_NO_BROWSER=1`: unavailable access fails visibly without opening a browser.

### Foundation smoke commands

From the repository root, use the same activated Python environment as above. In PowerShell,
these optional thread limits keep tiny CPU runs fast:

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
```

Each generation command below evaluates 130 real points on f1, providing three feature/ranking
records after the 100-point warmup. Each evaluation on held-out f2 runs ten warmup generations
and three actual **TabPFNv3** selections (115 true evaluations with top-50% control). The middle
command trains the attention encoder, or demonstrates no-op training for ELA/DeepELA. Attention gets two complete 10D training targets and three ranking-context records. These tiny
contexts and one-step attention training test plumbing, not representation or optimization quality.

<!-- foundation-smoke-commands:start -->
```shell
python examples/run_coco_experiment.py --experiment_name v3_ela_smoke --model_type tabpfn_v3 --prediction_target ranking --feature_extractor ela --evolution_control top_fraction --generate_dataset --function_id 1 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --pop_size 10 --max_generations 13 --max_true_evals 130
python examples/run_coco_experiment.py --experiment_name v3_ela_smoke --model_type tabpfn_v3 --prediction_target ranking --feature_extractor ela --train_decision_model --function_id 2 --dimension 2
python examples/run_coco_experiment.py --experiment_name v3_ela_smoke --model_type tabpfn_v3 --prediction_target ranking --feature_extractor ela --evolution_control top_fraction --ranking_metric kendall --function_id 2 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --pop_size 10 --max_generations 13 --max_true_evals 130 --context_size 1000 --tabpfn_estimators 2 --no_coco_postprocessing
python examples/run_coco_experiment.py --experiment_name v3_deepela_smoke --model_type tabpfn_v3 --prediction_target ranking --feature_extractor deepela_medium_50d_r10 --evolution_control top_fraction --generate_dataset --function_id 1 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --pop_size 10 --max_generations 13 --max_true_evals 130
python examples/run_coco_experiment.py --experiment_name v3_deepela_smoke --model_type tabpfn_v3 --prediction_target ranking --feature_extractor deepela_medium_50d_r10 --train_decision_model --function_id 2 --dimension 2
python examples/run_coco_experiment.py --experiment_name v3_deepela_smoke --model_type tabpfn_v3 --prediction_target ranking --feature_extractor deepela_medium_50d_r10 --evolution_control top_fraction --ranking_metric kendall --function_id 2 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --pop_size 10 --max_generations 13 --max_true_evals 130 --context_size 1000 --tabpfn_estimators 2 --no_coco_postprocessing
python examples/run_coco_experiment.py --experiment_name v3_attention_smoke --model_type tabpfn_v3 --prediction_target ranking --feature_extractor tabpfn_attention --evolution_control top_fraction --generate_dataset --function_id 1 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --pop_size 10 --max_generations 13 --max_true_evals 130
python examples/run_coco_experiment.py --experiment_name v3_attention_smoke --model_type tabpfn_v3 --prediction_target ranking --feature_extractor tabpfn_attention --evolution_control top_fraction --train_decision_model --function_id 2 --dimension 2 --seed 42 --train_epochs 1 --train_batch_size 2 --train_hidden_dim 16 --train_steps_per_epoch 1 --attention_features 64
python examples/run_coco_experiment.py --experiment_name v3_attention_smoke --model_type tabpfn_v3 --prediction_target ranking --feature_extractor tabpfn_attention --evolution_control top_fraction --ranking_metric kendall --function_id 2 --dimension 2 --instances_start 1 --instances_end 1 --seed 42 --pop_size 10 --max_generations 13 --max_true_evals 130 --context_size 1000 --tabpfn_estimators 2 --no_coco_postprocessing
```
<!-- foundation-smoke-commands:end -->

The optional real-model integration test executes these exact nine commands in temporary
output directories, then adds 3D attention data and verifies a 2D query retrieves context from
both dimensions with the correct per-trajectory 10D training horizons. On Windows it also
executes `pipelines.bat` for custom PFN and all three foundation extractors in two-function
LOFO runs. It is opt-in because it needs the dependencies and actual pretrained weights:

```powershell
$env:RUN_FOUNDATION_SMOKE="1"
python -m pytest tests -q
```

### Batch and cluster pipelines

`pipelines.bat` now runs all three stages with actual arguments instead of placeholder `?` values.
Its positional arguments are target, metric, common control, experiment name, optional model type
(`custom_pfn` / `tabpfn_v3`) and optional feature extractor (`ela` by default). Defaults use
24 functions, dimension 5 and 15 instances. `OUTPUT_DIR` overrides the output root
(default `results`, paths with spaces are supported). This PowerShell example runs a tiny two-function LOFO
cycle through all three stages:

```powershell
$env:FUNCTION_START="1"
$env:FUNCTION_END="2"
$env:DIMENSION="2"
$env:INSTANCES_END="1"
$env:MAX_GENERATIONS="3"
$env:MAX_TRUE_EVALS="18"
$env:POP_SIZE="6"
$env:TRAIN_EPOCHS="1"
$env:TRAIN_HIDDEN_DIM="16"
$env:EVAL_EXTRA_ARGS="--no_coco_postprocessing"
.\pipelines.bat ranking kendall top_fraction ranking_batch_smoke
```

The PBS scripts `generate_datasets.sh`, `final_train_pfn.sh`, and `eval_pfn_v2.sh` also accept
`PREDICTION_TARGET`, `RANKING_METRIC`, `EVOLUTION_CONTROL`, and optional JSON
`EVOLUTION_CONTROL_KWARGS` environment variables, plus `MODEL_TYPE` and `FEATURE_EXTRACTOR`. Set `EXPERIMENT` in generation/training;
set `TRAIN_EXPERIMENT` and `EVAL_EXPERIMENT` in evaluation. The evaluator checks the appropriate
metric-specific checkpoint filename for the custom PFN; foundation mode reads the training
experiment's feature bank instead. Defaults retain the original improvement experiment.
Foundation jobs install `requirements-tabpfn-v3.txt` and pflacco; generation/evaluation also
install DeepELA when selected. Jobs fail on command errors, and copy back only their own
function/checkpoint artifacts to avoid overwriting concurrent folds.
PBS resource requests and site-specific paths remain unchanged; submit only after preceding
stages finish. Local tests validate their Bash syntax, not execution on MetaCentrum.

### Generating evaluation graphs:
```bash
python coco_eval_graph.py exdata 5 1 24 demo --ref-years 2020 2021 --cache-dir coco_cache 
```
- Generate evalution graphs for exdata folder for dimension 5 for functions 1-24, as reference algoritms it uses all algorithm from years 2020 and 2021, as cache folder it uses coco_cache.
- Warning: Everytime it uses for evaluation the last runs from exdata.
- Comparing with all algorithms:
```bash
python coco_eval_graph.py exdata-meta 5 1 24 --ref-tags 2009 2010 2012 2013 2014-others 2015-CEC 2015-GECCO 2016 2017 2017-others 2018 2018-others 2019 2020 2021 2022 2023 --cache-dir coco_cache --coco-alg "CMA-ES-2019_Hansen,CMA-ES-2019 (Hansen),#4C72B0" --coco-alg "BIPOP-saACM-k_loshchilov_noiseless,BIPOP-saACM-k (Loshchilov),#55A868" --coco-alg "lq-CMA-ES_Hansen,lq-CMA-ES (Hansen),#C44E52" --coco-alg "DTS-CMA-ES_005-2pop_v26_1model_Bajer,DTS-CMA-ES (Bajer),#D81B60" --coco-alg "RF5-CMAES_Bajer_2013instances,RF5-CMA-ES (Bajer),#8172B2" --out coco_plots_test/D5 --max_evals_per_dim 500 --local-exp "pfns_sig_10_dim_5_test,TabPFN-CMA-ES-D5,#FF8C00"
```

### Generating evaluation tables:
```bash
python coco_eval_table.py exdata 5 1 24 demo --ref-years 2020 2021 --cache-dir coco_cache --evals 50 100 200 500 1000
```
- Generate evalution tables for exdata folder for dimension 5 for functions 1-24, as reference algoritms it uses all algorithm from years 2020 and 2021, as cache folder it uses coco_cache, it computes metrics for budgets 50, ..., 1000.
- Warning: Everytime it uses for evaluation the last runs from exdata.
- Comparing with all algorithms:
```bash
python coco_eval_table.py exdata-meta 5 1 24 --evals_per_dim 100 200 300 400 500 --ref-tags 2009 2010 2012 2013 2014-others 2015-CEC 2015-GECCO 2016 2017 2017-others 2018 2018-others 2019 2020 2021 2022 2023 --cache-dir coco_cache --coco-alg "CMA-ES-2019_Hansen,CMA-ES-2019 (Hansen),#4C72B0" --coco-alg "BIPOP-saACM-k_loshchilov_noiseless,BIPOP-saACM-k (Loshchilov),#55A868" --coco-alg "lq-CMA-ES_Hansen,lq-CMA-ES (Hansen),#C44E52" --coco-alg "DTS-CMA-ES_005-2pop_v26_1model_Bajer,DTS-CMA-ES (Bajer),#D81B60" --coco-alg "RF5-CMAES_Bajer_2013instances,RF5-CMA-ES (Bajer),#8172B2" --out coco_tables_test/D5 --local-exp "pfns_sig_10_dim_5_test,Our approach,#F9A825"
```

## TODO
- check again overall correctness of algorithm
- choose appropriate surrogate models and evolution strategies
- run testing on dimension 5
- maybe (if neccesary) - adding out memory loading datasets during PFN training
- maybe (after the first tests) - adding fine-tuning training of PFN during optimization run

## Other commands
module load python/3.11
pip install -e . --no-build-isolation
pip install -e .

mkdir -p /storage/brno2/home/blahavo/hf_cache
mkdir -p /storage/brno2/home/blahavo/tmp
mkdir -p /storage/brno2/home/blahavo/torch_cache

export HF_HOME=/storage/brno2/home/blahavo/hf_cache
export HUGGINGFACE_HUB_CACHE=/storage/brno2/home/blahavo/hf_cache/hub
export HF_HUB_CACHE=/storage/brno2/home/blahavo/hf_cache/hub
export XDG_CACHE_HOME=/storage/brno2/home/blahavo/.cache
export TORCH_HOME=/storage/brno2/home/blahavo/torch_cache
export TMPDIR=/storage/brno2/home/blahavo/tmp

python -c "from tabpfn import TabPFNRegressor; TabPFNRegressor().fit([[0.0],[1.0]],[0.0,1.0])"

qsub -l select=1:ncpus=1:ngpus=1:mem=8gb:scratch_local=32gb -I

scp -r blahavo@zenith.metacentrum.cz:/storage/brno2/home/blahavo/CMA-ES/exdata C:\CMA-ES\exdata-meta
