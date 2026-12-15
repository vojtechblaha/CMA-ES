# Experiment plan

Draft specification for the paper. E00 has verified shared warm-up, matched improvement formulations, real V3 execution, a five-function resource sample, and 1,000-neighbor retrieval across all 24 held-out functions on MetaCentrum. The precomputed-bank cluster replay also passed for all three extractors, 24 folds, and three metrics, completing the E00 cluster checks. E01 has a two-function diagnostic; the production E01–E12 runs remain planned. See the [paper outline](outline.md) and [E00 evidence](e00_status.md).

# Research questions and claims

| Question | Comparison that answers it | Evidence required |
|---|---|---|
| RQ1 Does the prediction target matter? | Ranking regression versus improvement regression with the same architecture, data states, loss, portfolio, and control | E04 optimization outcomes, supported by E06 diagnostics |
| RQ2 Which ranking metric is useful? | Kendall, weighted Kendall, and NDCG within each selector family | E03 and the complete E05 matrix |
| RQ3 Can TabPFN replace the custom selector effectively? | Each TabPFN extractor against the custom PFN under each metric | E05 optimization outcomes and E07 overhead |
| RQ4 Does adaptive selection add value? | Learned selectors against five fixed policies, round robin, uniform random, and pure CMA-ES | E02 through E05 |
| RQ5 Why does a method succeed or fail? | Selection regret, ties, action frequencies, and computational cost | E01, E06, and E07 |

A claim of better optimization requires better fixed-budget optimization outcomes. Lower offline ranking error alone supports a prediction-quality claim. Report negative results and all three metrics.

# Common protocol proposed for the primary study

E00 is complete. Freeze these settings with the production corpus and run manifests.

| Item | Specification |
|---|---|
| Benchmark | Noiseless BBOB, f1–f24, D=5 |
| Collection | Instances 1–20, CMA-ES seed 42, population 10, mean zero, sigma 2; at most 1,000 generations or 10,000 true trajectory evaluations |
| Evaluation | Instances 1–15, CMA-ES seed 42, population 10, mean zero, sigma 2; at most 10,000 generations or 1,000 true evaluations |
| Shared initialization | First 100 true evaluations use pure CMA-ES for every compared selector and fixed-surrogate policy; these evaluations count within the 1,000 budget |
| Subsequent control | Top fraction 0.5 for every surrogate and selector; five true evaluations per population of ten |
| Portfolio order | lq_linear, lq_quadratic, gp_matern, rf, svm_rank |
| Validation | 24 leave-one-function-out folds; a held-out function is excluded across instances, seeds, and dimensions |
| PFN training | Seed 42, hidden size 128, history cap 128, 25 epochs, batch size 32, Adam learning rate 0.001, weight decay 0.00001, shuffle buffer 10,000, at most 10,000 batches per epoch |
| Ranking criteria | kendall, weighted_kendall, ndcg; report all three |
| TabPFN | Explicit V3 weights, frozen foundation parameters, two estimators, context size 1,000; use versioned banks with precomputed labels and log actual context count |
| Features | Last 100 true evaluations in objective-call order; feature seed 42; attention output width 64 |
| Pure CMA-ES reference | True evaluation of the entire population throughout |
| Reported budgets | 50, 100, 200, 500, 1,000 raw true evaluations |
| Primary endpoint | Function-balanced target-hit ratio at 1,000 true evaluations |
| Secondary endpoints | Complete budget curves and the previous five-budget mean, with warm-up behavior identified |
| Targets | Same 51 target precisions from 1e2 through 1e-8 as the previous analysis |

Shared warm-up is enabled with `--warmup_true_evals 100` on every online evaluation command. Its default remains zero for compatibility with existing runs. It makes budgets 50 and 100 initialization checks rather than evidence of selector differences. E08 supplies a bridge to the previous PFN protocol without the additional 100-point warm-up.

All methods share seeds and settings, not identical later trajectories: after selection begins, their search paths can diverge.

# Method matrix and run counts

| Method IDs | Variants | Role |
|---|---:|---|
| CMAES | 1 | Pure true-evaluation reference |
| FIX_LL, FIX_LQ, FIX_GP, FIX_RF, FIX_SVM | 5 | Each surrogate held fixed under common control |
| RR | 1 | Round robin over the ordered five-surrogate portfolio |
| UR | 10 selector seeds, 1000–1009 | Uniform-random selection; optimizer seed stays 42 |
| I_BCE | 1 | Matched five-surrogate improvement target with the previous multilabel formulation |
| I_MSE | 1 | Matched improvement target with the same regression training and decision rule as ranking models |
| R_K, R_WK, R_NDCG | 3 | Custom PFN ranking models |
| T_ELA_K, T_ELA_WK, T_ELA_NDCG | 3 | TabPFN with ELA |
| T_DEEP_K, T_DEEP_WK, T_DEEP_NDCG | 3 | TabPFN with DeepELA |
| T_ATTN_K, T_ATTN_WK, T_ATTN_NDCG | 3 | TabPFN with 64 attention features |

At 24 functions × 15 instances, each method/selector-seed variant has 360 online runs. The primary matrix contains 31 variants, hence **11,160 online runs**. Uniform random contributes 3,600 runs and is reported as one method averaged across its ten selector seeds.

Training consists of 120 custom-PFN checkpoints: 24 folds × five targets/formulations. Attention requires 24 learned encoder folds, each reused across the three ranking metrics. ELA and DeepELA require no offline selector-weight training; TabPFN constructs regression contexts at inference.

Collect the ranking labels once per raw state, not once per metric. Feature/token corpora are collected or derived once per extractor with state identities checked. Matched improvement labels need counterfactual evaluations on those same states. Dataset trajectories, offline label evaluations, and optional experiments are additional to the 11,160 online runs.

# Ordered experiment checklist

Execution order is E00 → collect/version the corpora → E01 → E02 and E03 → E04 → E05 → E06 → E07. Instrument cost throughout, so E07 is an analysis of the preceding runs. E06 diagnostics can begin as each model finishes. E08 through E12 are separate follow-ups.

| Order | Experiment | What it establishes | Paper location |
|---|---|---|---|
| E00 | Correctness and cost pilot | The protocol executes without leakage or accounting mismatches | Section 4 and reproducibility supplement |
| E01 | Portfolio opportunity | How much selection headroom exists and whether the best model varies | Section 5.1 |
| E02 | Fixed and simple-policy baselines | Reference performance under the same portfolio and control | Sections 5.2–5.4 |
| E03 | Custom PFN across three metrics | Whether ranking-based selection helps and how metrics compare | Section 5.2 |
| E04 | Matched target comparison | Target effect versus training-formulation effect | Section 5.3 |
| E05 | TabPFN across extractors and metrics | Feature-based foundation selector competitiveness | Section 5.4 |
| E06 | Held-out selector diagnostics | Prediction, selection regret, ties, and policy behavior | Section 5.5 |
| E07 | Computational cost | Practical tradeoff beyond objective-evaluation savings | Section 5.6 |
| E08 | Warm-up bridge | Sensitivity to the shared initialization and relation to the previous protocol | Section 5.7 and supplement |
| E09 | Additional optimizer seeds | Sensitivity to optimizer randomness | Section 5.7 and supplement |
| E10 | Context-size sensitivity | Accuracy/cost dependence on retrieved context size | Supplement |
| E11 | Attention-training ablation | Added value of learning the attention head | Section 5.7 or supplement |
| E12 | Dimension extension | Whether the conclusions persist after retraining in D=10 | Supplement or expanded paper |

E00 provides the launch checks. E01–E07 form the primary study. E08 supplies the comparison to the old initialization protocol and E09 extends the optimizer seed coverage.

## E00 Correctness and cost pilot

**Purpose:** establish that implementations match the specification before expensive collection or training.

**Design:** start with f1 and f8, D=5, one instance each, population ten, twenty collection generations/200 true evaluations, and one training step for plumbing. Run all three ranking criteria and all three actual feature extractors with real pretrained weights. Tiny pilots may use fewer than 1,000 available context records and must log that count. Then time a representative sample from f1, f8, f12, f15, and f21 before estimating full-run resources.

**Checks:** stored ranks align with candidate rows; features use only preceding true observations; all trained components and retrieval exclude the held-out function; a shared 100-point initialization produces the same true-evaluation prefix across methods; subsequent true usage is five per generation; models and labels are finite; all ranking criteria select minimum predicted loss; checkpoint/control/protocol mismatches fail visibly. Verify actual context count is 1,000 for the full study and the evaluation budget is respected.

**Deliverable:** environment lock, corpus schema, correctness report, and measured seconds/step, peak memory, and bytes/record. Estimate full compute and storage from measured quantities; no unmeasured duration promise.

**Placement:** Section 4 implementation details and supplement. **Done when:** pilot checks pass for every path and the primary protocol is frozen.

**Implementation entry point:** [E00 launcher](../scripts/local/run_e00_pilot.py), with [usage and report semantics](../scripts/README.md#e00-pilot). The launcher first exercises the custom-PFN path with common 100-evaluation warm-up; real feature paths are opt-in. The [matched-target launcher](../scripts/local/run_matched_controls_pilot.py) verifies joint labels, both improvement formulations, and shared training states. Reports distinguish passed pilot paths from pending full-study gates.

**Progress:** all 18 local f1/f8 V3 evaluations passed across three extractors and three metrics. The five-function resource sample and the separate CUDA capacity tests passed. MetaCentrum verified one Kendall decision with 1,000 distinct real neighbors per extractor and held-out function, for 72 decisions. Precomputed banks preserve labels, fold preprocessing, source IDs, and retrieval order in 45 local checks and nine f21 checks using the saved 1,000-context cluster data. Nine local f21 V3 decisions replayed with matching predictions and choices. On the local copy of the f21 cluster corpus, bank loading took 8–26 ms versus 3.6–9.6 s for raw loading. MetaCentrum jobs `26524617` (ELA), `26524619` (DeepELA), and `26524620` (attention) then rebuilt the banks: ELA on an NVIDIA L40, DeepELA on an RTX A4000, and attention on a Quadro RTX 5000. Each passed 72 raw-versus-bank parity checks (24 folds × three metrics) and replayed one 1,000-neighbor Kendall decision per fold. Median fold loading took 10–14 ms from the bank versus 2.1–3.3 s from raw JSONL. Measured costs are summarized under E07. See [E00 status](e00_status.md), [resource measurements](e00_resource_check.md), and the [cluster job record](e00_metacentrum_commands.md).

## E01 Portfolio opportunity

**Question:** does the identity of the best-ranking surrogate vary enough to make selection useful?

**Design:** analyze metric-independent held-out ranking records for all three criteria. For each state, compare the five losses, record ties and the best set, and calculate the best-versus-average loss gap. Compare the per-state oracle with uniform selection and with a fixed model chosen using non-held-out data only. Aggregate within each function before averaging functions.

**Measurements:** oracle-best share per surrogate; tie frequency; loss spread; selection-regret headroom by function group and evaluation stage. Report variation without treating successive generations as independent observations.

**Deliverable:** Figure 2 and a complete per-function diagnostic table. **Interpretation:** headroom supports the possibility of useful selection; it does not prove a learned selector can exploit it or improve optimization. The offline oracle is not an executable online baseline.

**Dependencies:** E00 and complete ranking corpus. **Extra online runs:** zero.

**Implementation progress:** [analysis entry point](../scripts/local/analyze_portfolio_opportunity.py) and [pilot status](e01_status.md). The analyzer passed a two-function pilot with 20 post-initialization states; it uses equal run weights within functions and equal function weights overall, absolute oracle tie tolerance 1e-12, and strict leave-one-function-out fixed selection. Pilot oracle losses were 0.045556 (Kendall), 0.045616 (weighted Kendall), and 0.009776 (NDCG). Uniform-selection regrets were 0.164222, 0.182421, and 0.066032, and held-out fixed regrets were 0.123333, 0.132773, and 0.048102. Half of the states had tied best actions. GP Matérn held 70% of the fractional oracle-best credit, local quadratic 25%, and ranking SVR 5%. These are offline diagnostics on two functions, not evidence for the full benchmark. Full E01 findings still require the complete corpus.

## E02 Fixed and simple-policy baselines

**Question:** what does adaptation need to beat under the same conditions?

**Design:** run pure CMA-ES, all five fixed surrogate policies, round robin, and uniform random with selector seeds 1000–1009. Use the common initialization and top-50% protocol. Keep optimizer seed 42 and selector randomness separate.

**Measurements:** target-hit ratios at every declared budget, per-function and group outcomes, failures, and online cost. Average random-selector seeds within function/instance before function-level inference; their repeated seeds are not additional independent functions.

**Deliverable:** reference rows for Tables 3 and 4 and Figures 3 and 4. Show every fixed policy. A post-hoc best-fixed envelope may be shown descriptively, clearly marked as selected using test outcomes; it is not a deployable method or a strict upper bound on adaptation.

**Dependencies:** E00 and common-initialization support. **Online runs:** 17 variants × 360 = **6,120**.

## E03 Custom PFN with three ranking criteria

**Question:** does custom-PFN ranking selection outperform fixed/simple policies, and how does the criterion affect optimization?

**Design:** train R_K, R_WK, and R_NDCG on the same recorded states with identical backbone, features, training budget, and LOFO splits. Change only the ranking target. Evaluate each against the E02 policies.

**Measurements:** primary target-hit ratio at 1,000 true evaluations; all budget curves; paired differences by function/group; uncertainty intervals. Use optimization outcomes to compare criteria. The numerical scales of the three ranking losses are not interchangeable.

**Deliverable:** Figure 3 and Table 3. Report all three models even if none beats a fixed policy.

**Dependencies:** E00, ranking corpus, and E02 reference outputs. **Training:** 72 checkpoints. **Online runs:** 3 × 360 = **1,080**.

## E04 Matched improvement versus ranking targets

**Question:** does ranking supervision help after controlling the portfolio, control, backbone, loss, and training states?

**Design:** add two improvement controls on the same five surrogates and recorded states. Compute the previous one-step counterfactual utility with top-50% control. Advance the data-generating trajectory using its fully true-evaluated population; auxiliary label computation must not change its state or random-number stream.

I_BCE retains the previous positive-label rule: within 10% of the best-to-worst utility spread, trained with BCE and the legacy decision rule. For I_MSE, convert utility within each state to a bounded loss: one minus its min–max normalized utility. Assign zero loss to all actions if their utilities are equal. Train sigmoid outputs with MSE and choose the exact minimum, matching R_K, R_WK, and R_NDCG. Break exact ties by the same portfolio order.

**Comparisons:** I_MSE versus each E03 ranking model tests the target choice under a matched regression formulation. I_BCE versus I_MSE tests the change in training/selection formulation as a package; it does not isolate loss alone. Retain the old seven-bundle results only as historical context.

**Measurements:** paired online performance differences and selected-surrogate regret; report offline labeling cost separately.

**Deliverable:** Table 4 and Section 5.3. **Prerequisite:** joint ranking/improvement collection is implemented with `--collect_improvement_labels`; `--prediction_target improvement_bce` and `improvement_mse` passed the two-function correctness pilot. In that pilot, utilities were nonzero in 18 f1 and 17 f8 records and differed between actions in 17 records per function. The full matched corpus and study runs remain outstanding. **Training:** 48 checkpoints. **Extra online runs:** 2 × 360 = **720**; reuse E03 ranking runs.

## E05 TabPFN across all extractors and criteria

**Question:** how do the foundation selector and its landscape representation affect optimization?

**Design:** run the complete three-extractor × three-metric matrix: ELA, DeepELA medium 50D r10, and TabPFN attention; Kendall, weighted Kendall, and NDCG. Across the nine TabPFN configurations, hold the 100-point history window, control protocol, neighbor count, training-function exclusion, and TabPFN settings fixed. Compare each cell with the corresponding custom-PFN metric from E03 and all E02 controls. Custom PFN uses up to 128 observations plus candidate information, whereas TabPFN uses features of 100 observations and retrieved training states. This comparison tests complete selection pipelines rather than isolating architecture from input representation.

Train each attention head once per held-out function, using only eligible non-held-out trajectories. Build its bank with all three ranking losses and reuse it across criteria and evaluation instances. Select the matching bank by encoder checkpoint hash. For ELA and DeepELA, build one bank per representation from the versioned feature corpus and exclude the held-out function before imputation and scaling. Foundation weights remain frozen.

**Measurements:** online target-hit performance, paired differences, extraction/inference cost, and context counts. Show the complete matrix rather than only its best cell.

**Deliverable:** Figure 4 with budget-specific panels and the nine-row numerical table in the supplement.

**Dependencies:** E00, feature/token corpora, attention training, and E02/E03 results. **Extra online runs:** 9 × 360 = **3,240**.

## E06 Held-out selection diagnostics

**Question:** do better predictions translate into choosing better-ranking surrogates, and does that explain the optimization results?

**Design:** score models on the same fully labeled held-out collection states, after freezing them. Keep these records outside training and retrieval. Use the same eligible-state subset with at least 100 preceding true observations when directly comparing custom and feature-based selectors.

**Measurements:** ranking-loss MAE/MSE for models trained to predict that loss; tie-aware membership in the oracle-best set; selected loss minus the minimum available loss; top-k diagnostics; action frequencies and stage-specific behavior. Evaluate improvement controls through their selected actions rather than treating utility predictions as ranking-error predictions. On the fully labeled held-out states, also calculate the ranking loss after substituting true values for the top predicted half and retaining surrogate values for the rest. Comparing this mixed-value ranking with the raw surrogate ranking tests whether numerical scale errors undermine otherwise accurate ordering. This diagnostic uses saved truth and adds no benchmark evaluations. Record on-policy action usage from the online logs separately.

**Deliverable:** Figure 5 and per-function diagnostic tables. Label the pure-CMA-ES held-out-state distribution separately from online deployment states. Additional true evaluations of unselected online candidates would be a separate diagnostic and must not enter benchmark curves or optimizer history.

**Dependencies:** completed models and stored ranking labels. **Extra online runs:** zero.

## E07 Computational cost

**Question:** what computational price is paid for objective-evaluation performance?

**Design:** instrument E00 through E05 on the same hardware or report hardware strata separately. Do not mix CPU/GPU timings as one comparable quantity. Include the complete online path: surrogate fitting, feature extraction, neighbor search, five TabPFN regression fits/predictions, and optimizer update.

**Measurements:** total wall time/run; median and p95 selection time; first-use loading versus steady-state cost; peak RAM/VRAM; raw and encoded corpus storage; model/attention training time; offline objective calls for improvement labeling. Record actual true evaluations independently of wall time.

**Deliverable:** Table 5 and a cost-versus-performance plot if space permits. A method can save objective calls yet be slower on inexpensive BBOB functions; describe that tradeoff directly.

**Dependencies:** timing/memory instrumentation from E00. **Extra optimizer runs:** none if instrumentation is complete; any profiling reruns are reported separately.

**E00 measurements (sizing only):** warm five-call V3 decisions on 1,000 synthetic rows took 2.76–3.18 s on an RTX 3050 (0.78–1.35 GiB reserved VRAM) and 71–117 s on one CPU thread. Retrieving 1,000 neighbors from a synthetic 455,400-row bank took 0.43 s. Precomputed fold banks loaded in 10–14 ms on MetaCentrum versus 2.1–3.3 s from raw JSONL. Projections: about 492 GPU-hours (RTX 3050) for warm V3 inference over 583,200 decisions, and about 389 GB of storage for the current layout. The cluster replay ran on three different GPU models, so production timings must be grouped by hardware type. See the [resource check](e00_resource_check.md) and outline Section 5.6.

# Follow-up experiments

## E08 Warm-up bridge to the earlier protocol

Repeat the five custom-PFN formulations from E03/E04 without the added common 100-evaluation warm-up, using their normal existing initialization and top-50% control. Keep the 1,000 total budget, seeds, models, and all other settings. Pair each with its shared-warm-up counterpart.

**Shows:** whether target conclusions depend on initialization, and which comparisons remain comparable to the prior PFN protocol. It does not remove TabPFN’s feature-history requirement. **Placement:** Section 5.7/supplement. **Extra runs:** 5 × 360 = **1,800**. Required for claims about the old initialization protocol.

## E09 Optimizer-seed robustness

Repeat the entire primary evaluation matrix with optimizer seeds 43 and 44; retain training seed 42, feature seed 42, checkpoints, and the ten selector seeds. Use function/instance/optimizer-seed pairs in the analysis.

**Shows:** sensitivity to optimization randomness, not uncertainty from retraining models. **Placement:** Section 5.7/supplement. **Extra runs:** 31 × 360 × 2 = **22,320**, bringing the primary study plus this extension to **33,480** runs.

## E10 Retrieved context size

For all nine TabPFN configurations, add context sizes 100, 250, and 500, reusing the 1,000-context runs and the same eligible banks. Hold extractor, metric, weights, estimators, and benchmark settings fixed.

**Shows:** dependence on context size and its accuracy/cost tradeoff. **Placement:** supplement. **Extra runs:** 9 × 3 × 360 = **9,720**.

## E11 Learned attention versus untrained attention

Replace each learned attention head with its frozen initialization at seed 42, retaining the same architecture, 64 output dimensions, foundation tokens, eligible data, and context protocol. Construct matching context/query features for this control and evaluate all three ranking criteria.

**Shows:** value of training the attention head within that architecture; it does not isolate attention architecture versus other pooling mechanisms. **Placement:** Section 5.7/supplement. **Extra runs:** 3 × 360 = **1,080**. Requires a separate control checkpoint/bank protocol.

## E12 Dimension extension

Repeat E02–E05 at D=10, retraining dimension-specific LOFO models and attention heads. Keep population ten, 100-point history/warm-up, instances and seeds. Use at most 2,000 collection generations/20,000 true trajectory evaluations and a 2,000-true-evaluation test budget. Report budgets 100, 200, 400, 1,000, and 2,000, matching the original dimension-normalized budgets.

**Shows:** persistence of conclusions after retraining in another dimension, not zero-shot transfer. **Placement:** supplement or a longer paper. **Extra online runs:** **11,160**, plus new collection and training.

# Analysis rules and release checklist

Use the function as the main unit of generalization. Average instance outcomes within functions; for uniform random, first average selector seeds for each matched function/instance. Report paired method differences with a declared function-level or hierarchical bootstrap that preserves method pairing. If adding significance tests, define the comparison family in advance and control multiplicity. Avoid treating successive generations as independent experimental replicates.

The primary planned contrasts are I_MSE against each custom ranking target, custom PFN against each corresponding TabPFN extractor/metric, and learned policies against the five fixed and simple selectors. Report effect sizes and uncertainty for the full declared family. A best-on-test method is descriptive; tune settings using non-held-out data or a separate development protocol.

- [x] Shared warm-up and the real V3 paths passed the correctness pilots. Each extractor exercised all 24 folds with 1,000 real context records on MetaCentrum.

- [x] The precomputed-bank cluster replay passed for each extractor, all 24 folds and all three label metrics, with a successful 1,000-neighbor Kendall decision per fold (MetaCentrum jobs `26524617` (ELA), `26524619` (DeepELA), and `26524620` (attention), 15 December 2026).

- [x] Matched improvement labels and I_MSE are implemented and verified on identical states in E00; full-study collection/training remains pending.

- [ ] Corpus IDs, feature protocols, model hashes, source revision, environments, and hardware are frozen.

- [ ] Every full-study context has 1,000 eligible records; counts and exclusions are auditable.

- [ ] All required 24-function/15-instance runs are present; failures and restarts are identified.

- [ ] Duplicate appended logs are excluded by run identity; missing runs are not silently dropped or treated as zero.

- [ ] E02–E05 results are analyzed once and reused across paper sections.

- [ ] E06 distinguishes offline-state diagnostics from online action logs.

- [ ] E07 includes feature extraction, retrieval, inference, training, and storage.

- [ ] Every reported claim points to its experiment, artifact, effect size, and uncertainty.

- [ ] All three ranking criteria and all nine foundation-selector cells are reported.

- [ ] Abstract and conclusions are filled only after results are available.

For each experiment retain: status; configuration ID; code/environment/corpus/checkpoint hashes; exact command; function/instance/seed manifest; start/end times; output paths; missing/failed runs; analysis command; and paper asset produced. Store raw artifacts in results/<study>/<method>, derived tables/figures in eval_results/<study>, and keep the compact manifests with the code.

Create a fresh run directory before starting every attempt. Keep logs, raw
outputs and any partial results from failed or interrupted attempts. Link each
retry to its predecessor and keep the original files. Copy compute-node
outputs to persistent storage before cleaning scratch.

# Current implementation and next action

Ranking collection, matched improvement controls, shared initialization, and
all three V3 feature paths have passed correctness pilots. The reusable bank
replay passed on MetaCentrum. Next, freeze the production collection and run manifests, assemble the
24-function corpus, and audit each fold's eligible context count. Use the
verified corpus for E01, then launch the matched E02/E03 batches. Use the
resource sample to size jobs and measure complete-path cost on MetaCentrum.

Implementation reference: [merged repository README](https://github.com/vojtechblaha/CMA-ES/blob/ced62f9/README.md), [experiment loop](https://github.com/vojtechblaha/CMA-ES/blob/ced62f9/src/pfn_cmaes/experiment.py), [training targets](https://github.com/vojtechblaha/CMA-ES/blob/ced62f9/src/pfn_cmaes/training/decision_model_trainer.py), [attention training](https://github.com/vojtechblaha/CMA-ES/blob/ced62f9/src/pfn_cmaes/training/attention_trainer.py).
