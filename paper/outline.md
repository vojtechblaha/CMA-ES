# Paper outline

Working title: **Predicting Ranking Accuracy for Dynamic Surrogate Selection in CMA-ES**

This working manuscript contains the implemented method and verified engineering evidence. The full benchmark protocol is planned; E01–E12 results remain to be collected. The [experiment plan](experiments.md) defines comparisons and paper placement; the [E00 status report](e00_status.md) records completed checks and remaining launch gates.

## Abstract

We investigate predicting a surrogate's ordering accuracy to select among five models during surrogate-assisted CMA-ES. The proposed study compares Kendall, weighted Kendall, and NDCG supervision under common top-50% evolution control, using a custom prior-data fitted network and a pretrained TabPFN selector with landscape representations. Matched improvement-target controls separate the prediction target from changes in the portfolio and training formulation. A shared, budgeted 100-evaluation initialization gives policies the same starting observations. A two-function engineering pilot has verified the custom ranking pipeline, matched improvement formulations, initialization equality, evaluation accounting, and seeded CPU training repeatability. Optimization effectiveness and the foundation-selector comparison remain to be established on the planned 24-function BBOB study.

To complete after E03–E07: the primary quantitative result, uncertainty, reference comparison, and scope.

## 1 Introduction

CMA-ES adapts its sampling distribution through comparisons among candidate solutions, making the ordering induced by an approximation a natural quantity to examine when selecting a surrogate. Different approximations may suit different observed landscapes or search stages; whether a learned selector can exploit that variation is an empirical question. The optimization framework follows [Hansen's CMA-ES tutorial](https://arxiv.org/abs/1604.00772).

Our earlier study, [Blaha, Furda, and Holena (2026)](https://ceur-ws.org/Vol-4323/paper5.pdf), selected seven surrogate/evolution-control bundles using counterfactual improvement supervision. It reported early-budget advantages over state-free switching, while the strongest fixed policies remained better overall and at later budgets. The present study asks whether ranking accuracy provides a more useful decision signal. It fixes a five-surrogate portfolio and applies the same evolution control throughout. Comparing only with the earlier seven-bundle configuration would change several factors simultaneously, motivating matched improvement controls.

The research questions concern the prediction target, ranking criterion, foundation-selector competitiveness, and value of adaptive selection over fixed/simple policies. Selection regret, action frequencies, and computational overhead provide a fifth, explanatory question. Claims of a better selector require completed optimization experiments.

To complete: an E01-supported motivating example and final contributions supported by E03–E07. The previous article supplies historical context; its results are not a controlled comparison of prediction targets.

## 2 Related work

The study connects surrogate-assisted evolutionary optimization, evolution control, and algorithm selection. Its ask/tell implementation replaces part of a candidate population's true evaluations with surrogate values. The literature discussion must distinguish selecting a surrogate from adapting the true-evaluation fraction: the primary comparison holds the latter fixed.

The foundation comparison uses TabPFN to predict surrogate ranking losses from landscape features, rather than as an objective-function surrogate. [Hollmann et al.](https://doi.org/10.1038/s41586-024-08328-6) provide background on the tabular foundation-model approach; the 2025 paper is not the version-specific reference for our V3 implementation.

To complete: verified sources for surrogate-assisted CMA-ES, adaptive selection, ranking criteria, PFNs, ELA, DeepELA, and TabPFN V3. Novelty and state-of-the-art claims remain pending literature review and experiments.

## 3 Method

### 3.1 Common optimization framework

We minimize a noiseless objective f(x). At generation t, CMA-ES proposes ten candidates X_t from its current distribution. H_t contains preceding true observations; current candidate values are unavailable to the selector. The ordered actions are:

| Action | Implemented approximation | Subsequent evolution control |
|---|---|---|
| lq_linear | Local linear model | Top predicted half |
| lq_quadratic | Local quadratic model | Top predicted half |
| gp_matern | Gaussian process with Matérn kernel | Top predicted half |
| rf | Random forest | Top predicted half |
| svm_rank | SVR-based score model used for ranking | Top predicted half |

The first 100 true evaluations use pure CMA-ES without selector queries or surrogate predictions. They count within the online budget, giving ten complete initialization generations. Subsequent surrogate-assisted generations consume five true evaluations. Policies share this prefix; their trajectories can diverge after selection begins. The CLI enables initialization with `--warmup_true_evals 100`; zero preserves earlier behavior.

### 3.2 Ranking targets and data collection

For each collection state, every surrogate predicts the same X_t using H_t. The collector evaluates all candidates truly and advances the main optimizer using that fully evaluated population. Stored true and predicted ranks remain aligned with candidate rows. Ranks are ascending, one-based average ranks, so ties receive equal ranks. Saving raw ranks, predictions, and truth lets all three criteria reuse the same states.

For true ranks r and surrogate ranks s, Kendall loss is (1 − tau_b(r,s))/2. Weighted Kendall transforms the additive hyperbolic weighted correlation similarly. An item has weight 1/(1+q_i), where q_i is its zero-based minimum true rank; pair weights sum their item weights. Tied true values have equal importance. NDCG loss is 1 − NDCG over the complete population, with relevance n − r_i, discount 1/log2(j+1) at one-based predicted position j, and expected gain over predicted ties. Exact conventions are implemented in [ranking.py](../src/pfn_cmaes/ranking.py).

All losses lie in [0,1], with zero best. Constant truth has zero ordering loss. A constant predictor against nonconstant truth receives Kendall loss 0.5; NDCG retains its expected tied-order loss. Nonfinite or malformed ranks fail validation.

### 3.3 Custom PFN selector

The selector represents evaluated points and targets, candidate coordinates, action identities, and optimizer descriptors as sets and action tokens. The planned primary configuration caps history at 128 observations and uses the existing backbone with hidden width 128. Current true candidate values and oracle ranking labels are supervision only. Sigmoid-transformed action outputs are trained by mean squared error against ranking loss. Online selection takes the exact minimum predicted loss, breaking exact ties by portfolio order. Raw-logit ordering preserves this rule when sigmoid outputs saturate.

The implemented matched controls use the same five actions, states, backbone, and control. Let u_j be positive improvement in the best objective over a one-generation counterfactual look-ahead, divided by the current true-evaluation count. I_BCE labels actions within 10% of the best-to-worst utility spread and retains the earlier multilabel BCE and decision formulation. I_MSE predicts 1 − (u_j − min(u))/(max(u) − min(u)), assigning zero to every action when utilities are equal. It uses sigmoid outputs, MSE, and exact minimum selection. I_MSE versus ranking tests the target under matched regression; I_BCE versus I_MSE compares the training/selection formulation as a package.

Joint collection is enabled with `--prediction_target ranking --generate_dataset --collect_improvement_labels`. One record contains the same state and ranking labels together with all five utility scores. A clone receives each action's merged population and proposes one look-ahead population. Already observed current-population truth is reused; only the ten look-ahead points per action require extra evaluations. Each action starts from the same NumPy random state, which is restored afterward. Auxiliary evaluations bypass the chronological feature recorder and are counted separately. The empty-history initial record carries neutral utilities and is excluded from all five training formulations.

The matched CLI targets are `improvement_bce` and `improvement_mse`. Their checkpoints are distinct from each other, from ranking checkpoints, and from the legacy seven-bundle `improvement` mode. Metadata checks reject incompatible targets, controls, action order, and training formulations. These controls passed the small pilot; their optimization comparison remains E04.

### 3.4 TabPFN selector and landscape representations

The planned foundation path computes features from the last 100 true observations in objective-call order. This window is separate from objective-sorted surrogate history. Representations are classical ELA features, the `deepela_medium_50d_r10` checkpoint, and a 64-dimensional learned attention representation of frozen TabPFN V3 tokens.

For attention, a learned query pools tokens through multi-head attention, LayerNorm, and a projection. An auxiliary four-class future-improvement task trains the head, using a horizon of ten times the trajectory dimension in subsequent true evaluations. Only the pooling head and temporary classifier receive gradients. The classifier is discarded; foundation weights remain frozen. This supervision is distinct from the selector's ranking targets.

Each held-out function is excluded before representation training, bank preprocessing, or retrieval. Context-only median imputation and standardization precede Euclidean nearest-neighbor search. The same 1,000 retrieved states supply one ranking-regression context per surrogate; TabPFN predicts five losses and chooses the minimum. Tiny pilots may use fewer neighbors and must report that count. Actual V3 weights and all three extractors have not passed the local E00 execution gate.

### 3.5 Online selection and evaluation accounting

After initialization, the selector chooses one surrogate. Its five best predicted candidates are evaluated truly; the other five retain predictions. The existing [value-merging rule](../src/pfn_cmaes/stubs/evolution_controls.py) sorts this mixture before the CMA-ES update. Correct raw-surrogate ordering therefore need not imply correct ordering after substitution if numerical scales disagree. E06 will examine both rankings.

Online history and benchmark budgets include true deployment evaluations only. Counterfactual improvement labeling is an offline cost and must not enter online histories, feature windows, or budgets. Auxiliary computations must preserve the main optimizer state and random-number stream. Initialization is logged without surrogate attribution. Explicit warm-up runs stop before an update that cannot fit the remaining budget instead of changing the population or control fraction.

Planned assets: Figure 1, collection/training/deployment flow; Table 1, portfolio and control; the shared collection and deployment pseudocode below.

```text
Collection, repeated for each fully true-evaluated CMA-ES state:
    Predict the same candidates with all five surrogates using preceding history.
    Evaluate all ten candidates truly and store candidate-aligned ranks.
    For each surrogate in a state with preceding observations, reuse current truth;
        update an optimizer clone, sample ten look-ahead points with common draws,
        and store positive look-ahead improvement divided by five.
    Restore the trajectory RNG; update the main optimizer with all ten true values.

Training and deployment, separately for each held-out function:
    Exclude that function; train every custom formulation on identical eligible rows.
    Initialize deployment with 100 true evaluations inside the online budget.
    Repeatedly select one surrogate, truly evaluate its top five candidates,
        merge true and predicted values, and update CMA-ES until stopping.
```

## 4 Experimental setup

### 4.1 Benchmark and splits

The planned primary study uses noiseless BBOB f1–f24 in dimension five through [COCO](https://arxiv.org/abs/1603.08785). Collection uses instances 1–20, up to 1,000 generations or 10,000 true trajectory evaluations. Evaluation uses instances 1–15 and a 1,000-true-evaluation budget. Population size is ten, initial mean zero, initial sigma two, and optimizer seed 42. Each of 24 leave-one-function-out folds excludes the evaluated function across dimensions, instances, and seeds from learned components and retrieval.

### 4.2 Compared methods

The primary matrix includes pure CMA-ES; all five fixed surrogates; round robin; uniform random with selector seeds 1000–1009; I_BCE and I_MSE; three custom ranking selectors; and nine TabPFN extractor-by-metric selectors. This gives 31 method/selector-seed variants and 11,160 planned online runs. Five custom target/formulation variants require 120 fold checkpoints. Uniform-random seeds are averaged as repetitions of one policy. Historical seven-bundle results do not replace the matched target comparison.

### 4.3 Metrics and statistical analysis

The planned primary endpoint is function-balanced target-hit ratio at 1,000 true evaluations, using 51 target precisions from 1e2 to 1e−8. Secondary curves report budgets 50, 100, 200, 500, and 1,000; the first two primarily check initialization. Average instance outcomes within functions and preserve method pairing in function-level or hierarchical bootstrap intervals. Generations are dependent observations, not independent replicates.

Primary contrasts are matched improvement regression against each ranking criterion, custom PFN against each corresponding foundation configuration, and learned policies against fixed/simple references. Report the full comparison family, effect sizes, uncertainty, failures, and all three criteria. E06 adds tie-aware oracle membership, selection regret, and action use; E07 measures complete overhead. Freeze statistical procedures before examining full-study outcomes.

### 4.4 Reproducibility

Each run retains source, environment, corpus and checkpoint hashes, exact commands, function/instance/seed identity, failure status, and resource sidecars. Collection, training, optimizer, feature, and selector seeds have distinct roles. Append-only JSONL outputs require fresh destinations. The trainer seeds PyTorch initialization and dropout; equal CPU seeds reproduced weights in separate processes.

The verified shared-initialization pilot used commit `00fddc3`, Python 3.10.11 and PyTorch 2.11.0 on CPU. Raw local evidence is in `results/e00/shared_warmup_verified/report.json`; compact evidence is retained in [E00 status](e00_status.md). Foundation preflight still reports sixteen version/package/source mismatches. Final hardware descriptions, V3 checkpoint fingerprints, frozen environments, and release artifact locations remain to be supplied.

### 4.5 Correctness pilot

The completed engineering pilot covers f1/f8, dimension five, instance one, seed 42, population ten. Six custom-PFN runs span all three ranking metrics. Each completed ten initialization populations and twenty selector decisions: 30 generations and exactly 200 true evaluations. All ten initialization states and incumbents matched independent pure-CMA-ES references in every run; all 120 later decisions selected minimum predicted loss and consumed five true evaluations. Eighty automated checks passed at the recorded revision. Repeated training produced bitwise-equal CPU weights and loss 0.056285.

The attempt took 205.26 seconds including startup and contracts, with maximum executing-worker RSS of 390.3 MiB and 96.26 MiB of output. Worker memory excludes the coordinator and separate descendants; VRAM and per-generation latency were not measured. One-batch training and two functions establish pipeline behavior, not optimization superiority, comparative foundation performance, or full-study resource requirements. E00 remains partial.

A subsequent matched-controls pilot trained and evaluated all five custom formulations on f1/f8: I_BCE, I_MSE, and the three ranking criteria. All formulations used the same 19 eligible states from the other function per fold. Ten online runs each completed 30 generations and exactly 200 true evaluations, including the shared 100-point initialization and 20 selector decisions. The joint f1 collection matched the ranking-only reference's candidates, history, truth, ranks, predictions, and optimizer states across all twenty collection generations. Unit checks also verified chronological feature windows and random-stream preservation.

Each joint collection used 200 trajectory evaluations plus 950 separately counted auxiliary evaluations (19 eligible states × five actions × ten look-ahead points). The complete matched pilot took 304.02 seconds including startup, contracts, reference collection, and training, with 391.9 MiB maximum executing-worker RSS outside contracts and 160.26 MiB output. This remains a one-batch correctness pilot. It supplies no statistically supported ranking-versus-improvement performance conclusion. Evidence is retained in `results/e00/matched_controls_verified/report.json` and summarized in [E00 status](e00_status.md).

## 5 Results and discussion

| Manuscript subsection | Evidence | Planned output | Question to answer |
|---|---|---|---|
| 5.1 Opportunity for surrogate selection | E01 | Figure 2 best-surrogate frequencies and ranking-regret headroom | Is there useful variation in which surrogate is best? |
| 5.2 Custom PFN and ranking metrics | E02 and E03 | Figure 3 fixed-budget curves; Table 3 all three custom-PFN metrics and baselines | Does learned ranking selection help, and which metric works? |
| 5.3 Prediction target under matched conditions | E04 | Table 4 paired improvement-versus-ranking differences | Is a gain attributable to the target or training formulation? |
| 5.4 TabPFN and feature extractors | E05 | Figure 4 the full extractor-by-metric comparison | How do the three feature representations compare with custom PFN? |
| 5.5 Selection quality and behavior | E06 | Figure 5 regret and action use; expanded tables in supplement | Do prediction and selection diagnostics explain online performance? |
| 5.6 Computational cost and practical tradeoffs | E07 | Table 5 objective usage, wall time, memory, and storage | Are gains worth the computational cost? |
| 5.7 Robustness and limitations | E08 through E12 when run | Compact sensitivity result; full results in supplement | Does the conclusion depend on warm-up, seeds, context, representation training, or dimension? |

E01–E12 findings remain open. Each subsection will report observations with uncertainty, the matched comparison, supported interpretation, and limitations. The study must examine deployment-state shift from collection trajectories, sensitivity to seeds, and the mixed-value ranking rule before assigning a mechanism to performance differences.

## 6 Conclusion

Current evidence establishes reproducible custom ranking and matched-improvement pipelines with common initialization and correct small-run evaluation accounting. It does not establish when ranking supervision improves optimization, which criterion is preferable, or whether TabPFN is competitive. Those conclusions require E02–E07. The final conclusion will answer the research questions within tested functions, dimensions, seeds, and resource conditions, including null results.

## References

- Vojtech Blaha, Vladyslav Furda, and Martin Holena. *PFN-Based Online Selection of Surrogate-Assisted CMA-ES Strategies*. IWCIDM at ITAT Workshops 2026, CEUR Workshop Proceedings 4323, pp. 67–79. [Paper](https://ceur-ws.org/Vol-4323/paper5.pdf), [proceedings](https://ceur-ws.org/Vol-4323/).
- Nikolaus Hansen. *The CMA Evolution Strategy: A Tutorial*. 2016, revised 2023. [arXiv:1604.00772](https://arxiv.org/abs/1604.00772).
- Nikolaus Hansen, Anne Auger, Raymond Ros, Olaf Mersmann, Tea Tušar, and Dimo Brockhoff. *COCO: A Platform for Comparing Continuous Optimizers in a Black-Box Setting*. 2016, revised 2020. [arXiv:1603.08785](https://arxiv.org/abs/1603.08785).
- Noah Hollmann et al. *Accurate predictions on small data with a tabular foundation model*. Nature 637, 319–326, 2025. [DOI:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6). Background for V2, not a V3 implementation citation.

To complete: verified method-specific references for surrogate assistance, algorithm selection, ranking criteria, PFNs, ELA, DeepELA, and TabPFN V3.

## Supplementary material

Retain per-function tables, all metrics, diagnostics and tie conventions, runtime distributions, commands, manifests, environments, and unsuccessful runs. E08 supplies the initialization bridge to the earlier protocol; E09 adds optimizer seeds; E10 varies context size; E11 compares trained and untrained attention; E12 repeats the study in dimension ten. Report these extensions separately from the primary matrix.
