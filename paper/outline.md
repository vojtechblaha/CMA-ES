# Paper outline

Working title: **Predicting Ranking Accuracy for Dynamic Surrogate Selection in CMA-ES**

This working manuscript contains the implemented method and verified engineering evidence from E00, including real 1,000-neighbor decisions across 24 held-out functions on MetaCentrum and their replay from precomputed context banks. E00 is complete. E01 has a two-function diagnostic. The full benchmark remains planned. See the [experiment plan](experiments.md) and [E00 evidence](e00_status.md).

## Abstract

We investigate predicting a surrogate's ordering accuracy to select among five models during surrogate-assisted CMA-ES. The proposed study compares Kendall, weighted Kendall, and NDCG supervision under common top-50% evolution control, using a custom prior-data fitted network and a pretrained TabPFN selector with landscape representations. Matched improvement-target controls separate the prediction target from changes in the portfolio and training formulation. A shared, budgeted 100-evaluation initialization gives policies the same starting observations. Engineering pilots verified budget accounting, matched initialization, and 1,000-neighbor V3 decisions for each extractor across all 24 held-out BBOB functions, including replay from precomputed context banks. The planned study will measure optimization outcomes across the full budget and instance set.

To complete after E03–E07: the primary quantitative result, uncertainty, reference comparison, and scope.

## 1 Introduction

CMA-ES adapts its sampling distribution through comparisons among candidate solutions, making the ordering induced by an approximation a natural quantity to examine when selecting a surrogate. Different approximations may suit different observed landscapes or search stages; whether a learned selector can exploit that variation is an empirical question. The optimization framework follows [Hansen's CMA-ES tutorial](https://arxiv.org/abs/1604.00772).

Our earlier study, [Blaha, Furda, and Holena (2026)](https://ceur-ws.org/Vol-4323/paper5.pdf), selected seven surrogate/evolution-control bundles using counterfactual improvement supervision. It reported early-budget advantages over state-free switching, while the strongest fixed policies remained better overall and at later budgets. The present study asks whether ranking accuracy provides a more useful decision signal. It fixes a five-surrogate portfolio and applies the same evolution control throughout. Comparing only with the earlier seven-bundle configuration would change several factors simultaneously, motivating matched improvement controls.

The study separates five research questions so that each comparison supports a specific claim.

| Question | Controlled comparison | Experiments |
|---|---|---|
| RQ1 Does the prediction target matter? | Ranking loss versus improvement utility with the same regression architecture, states, portfolio, and control | E04, interpreted with E06 |
| RQ2 Which ranking criterion is useful? | Kendall, weighted Kendall, and NDCG within each selector family | E03 and E05 |
| RQ3 Can a feature-based TabPFN selector replace the custom PFN effectively? | Complete selector pipelines under the same optimization protocol | E05 and E07 |
| RQ4 Does adaptive selection add value? | Learned policies versus every fixed surrogate, uniform random, round robin, and pure CMA-ES | E02–E05 |
| RQ5 What explains the observed behavior and cost? | Selection regret, ties, action frequencies, mixed-value rankings, and complete runtime | E01, E06, and E07 |

Better offline prediction supports a prediction-quality claim. A claim of improved optimization requires better fixed-budget optimization outcomes in the corresponding online experiment.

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

Each held-out function is excluded before representation training, fitted preprocessing, or retrieval. Reusable banks store unscaled features, row identities, and the three ranking losses for every surrogate. The loader filters by held-out function, drops columns missing from the eligible fold, and computes median imputation and standardization on that fold. Euclidean retrieval uses stable source order for ties. The same 1,000 states supply all five regression contexts. TabPFN predicts one loss per surrogate and chooses the minimum. The attention bank is selected by the trained head's checkpoint hash.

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

The primary study is planned on noiseless BBOB f1–f24 in dimension five through [COCO](https://arxiv.org/abs/1603.08785). The following settings define the working protocol; the full matrix starts after the production corpus and run manifests are frozen.

| Setting | Primary-study specification |
|---|---|
| Functions and dimension | f1–f24, D=5 |
| Collection instances | 1–20 for every function; 480 trajectories |
| Collection limits | At most 1,000 generations or 10,000 true trajectory evaluations per run; auxiliary labels counted separately |
| Evaluation instances | 1–15 for every function; 360 runs per method/selector-seed variant |
| Evaluation limits | At most 10,000 generations or 1,000 true evaluations per run |
| CMA-ES initialization | Mean zero, sigma 2, population ten, optimizer seed 42 |
| Shared online initialization | First 100 true evaluations use pure CMA-ES and count inside the 1,000 budget |
| Subsequent evolution control | Top fraction 0.5; five true evaluations per ten-candidate population |
| Reported budgets | 50, 100, 200, 500, and 1,000 true evaluations |
| Primary endpoint | Function-balanced target-hit ratio at 1,000 true evaluations |
| Data split | 24 leave-one-function-out folds |
| Training and feature seeds | 42; separate from optimizer and random-selector seeds |
| Uniform-random selector seeds | 1000–1009; optimizer seed stays 42 |

A surrogate-assisted run that reaches the complete 1,000-evaluation budget has ten initialization generations followed by 180 five-evaluation decisions, or 190 generations in total. Pure CMA-ES evaluates all ten candidates throughout and would use 100 generations at the same budget. These counts assume no earlier optimizer stopping. Budgets 50 and 100 measure shared initialization, so they cannot demonstrate differences between selectors under this protocol.

For fold f, every record from function f is excluded from selector training, attention-head training, fitted preprocessing, and retrieval, regardless of instance, seed, or dimension. Evaluation uses that fold's checkpoint and eligible context bank. Different BBOB instances do not replace the held-out-function exclusion. The study measures transfer within BBOB; it is not an out-of-distribution benchmark-family test.

The joint corpus provides the same eligible raw states for all five custom target/formulation variants. Initial records with empty history are excluded. Feature-based contexts require 100 preceding true observations; attention-head training additionally requires its complete future-label horizon. Consequently, the custom-versus-TabPFN comparison concerns complete pipelines with different input representations and eligible training subsets. E06 uses their common eligible state subset when comparing decisions directly.

### 4.2 Compared methods

The complete planned matrix is below. Every surrogate policy uses the same ordered five-model portfolio and top-50% control after initialization. The pure-CMA-ES reference evaluates the complete population instead.

| Method IDs | Variants | What changes | Online runs |
|---|---:|---|---:|
| CMAES | 1 | No surrogate substitution | 360 |
| FIX_LL, FIX_LQ, FIX_GP, FIX_RF, FIX_SVM | 5 | Surrogate identity held fixed | 1,800 |
| RR | 1 | Cycle through the ordered portfolio | 360 |
| UR | 10 | Uniform selection with ten independent selector seeds | 3,600 |
| I_BCE | 1 | Matched improvement utility with the previous BCE formulation | 360 |
| I_MSE | 1 | Matched improvement utility converted to a regression loss | 360 |
| R_K, R_WK, R_NDCG | 3 | Custom PFN; change only ranking criterion | 1,080 |
| T_ELA_K, T_ELA_WK, T_ELA_NDCG | 3 | TabPFN with ELA; all criteria | 1,080 |
| T_DEEP_K, T_DEEP_WK, T_DEEP_NDCG | 3 | TabPFN with DeepELA; all criteria | 1,080 |
| T_ATTN_K, T_ATTN_WK, T_ATTN_NDCG | 3 | TabPFN with learned attention features; all criteria | 1,080 |
| **Total** | **31** | Primary evaluation matrix | **11,160** |

Uniform-random seeds are repetitions of one method, not ten independent algorithms. Round robin and random selection retain absolute generation indexing, so their first decision follows generation index ten in the shared-initialization protocol. The old seven-bundle article remains historical context; its changing portfolio/control combinations cannot isolate the target effect.

Custom training requires 120 checkpoints: 24 folds × (three ranking criteria, I_BCE, I_MSE). Attention requires 24 learned heads, each reused across the three ranking criteria. ELA and DeepELA do not train a new supervised pooling head. All TabPFN foundation parameters remain frozen; regression contexts are constructed during inference.

### 4.3 Metrics and statistical analysis

Let g_m,f,i(B) be the best truly observed objective value minus the known optimum for method m, function f, and instance i by budget B. For target precisions tau_k = 10^(2 − 0.2k), k=0,…,50, define the run's target-hit ratio as the fraction of targets satisfying g_m,f,i(B) ≤ tau_k. Average the fifteen instance ratios within each function, then average the twenty-four function values. Higher values are better. This follows the target grid already used by the repository's [COCO analysis](../coco_eval_table.py).

The primary endpoint is this score at B=1,000. Secondary outputs are the complete budget curves and the mean of the five declared budget scores. Uniform-random results first average its ten selector seeds within each function/instance. Results are also broken down by function and the existing BBOB groups: separable f1–f5, low/moderate conditioning f6–f9, ill-conditioned unimodal f10–f14, multimodal with global structure f15–f19, and multimodal with weak global structure f20–f24.

Primary contrasts are I_MSE against each custom ranking target, custom PFN against each corresponding TabPFN extractor/criterion, and learned policies against every fixed/simple reference. Preserve method pairing when estimating function-level or hierarchical bootstrap intervals. Functions are the main unit of generalization; successive generations, instances, and selector seeds must not be presented as independent functions. Confidence level, resampling count, and any multiplicity-controlled significance tests remain items to freeze before examining full-study outcomes.

For a held-out labeled state with true ranking losses L_j, define selection regret as L_selected − min_j L_j. Oracle membership is tie-aware: any action in the minimum-loss set counts as optimal. Report ranking-loss MAE/MSE only for models trained to predict that loss. Improvement selectors are compared through their selected actions, not by interpreting their utility outputs as ranking-loss estimates. Keep each ranking criterion's diagnostics separate because the three loss scales have different meanings.

Missing or failed runs are identified and rerun or reported as incomplete; they are neither silently dropped nor assigned artificial zero scores. Early stopping is recorded separately from execution failure. Report the entire declared comparison family, all three criteria, and every foundation cell, including null or unfavorable results. A best-fixed envelope selected after observing test outcomes is descriptive rather than a deployable baseline.

### 4.4 Training and data protocol

The following configuration is planned for all five custom formulations. The small pilots used the same hidden width but only one batch per model; they did not exercise the full training budget.

| Component | Primary-study configuration |
|---|---|
| Backbone | Existing set-conditioned PFN; hidden width 128, eight heads |
| Layers | Four context layers, two candidate layers, two action layers |
| Feed-forward and regularization | Multiplier four, GELU, dropout 0.1, type embeddings |
| History representation | At most 128 observations; normalized objective targets, ranks, recency, and optimizer descriptors |
| Optimizer | Adam; learning rate 0.001, weight decay 0.00001 |
| Training budget | 25 epochs, batch size 32, at most 10,000 batches per epoch |
| Streaming | Shuffle buffer 10,000; training seed 42 |
| Ranking and I_MSE output/loss | Sigmoid outputs with MSE; exact minimum selection |
| I_BCE output/loss | BCE with logits; positive margin 0.10 of utility spread, class weight 1; legacy selection rule |
| TabPFN selector | Explicit V3 weights, two estimators, context size 1,000; frozen foundation weights |
| Landscape representations | ELA, DeepELA medium 50D r10, and 64 attention features; feature seed 42 |

Save ranking labels once per raw state, then derive each criterion during training. Joint improvement labels use the same states. Under the collection caps, 480 trajectories would contain at most 480,000 records and 4,800,000 true trajectory evaluations. Excluding one initial record per trajectory leaves at most 479,520 utility-labeled states; at 50 additional calls per state, their auxiliary labeling costs at most 23,976,000 true evaluations. These are configuration-derived upper bounds, not completed collection counts or runtime estimates. Feature corpora, reference runs, and optional experiments are additional costs.

Corpora are versioned using run/generation identity, source revision, control metadata, feature protocol, and file hashes. All custom formulations must agree on eligible-state identities within a fold. The learned attention head is fitted without the held-out function and reused across criteria; context and query features must use the matching head and protocol. A full-study context must contain 1,000 eligible neighbors. Small-bank pilot success does not satisfy this coverage requirement.

Collection is fully true-evaluated, but surrogate fitting can consume the ambient optimizer random stream. The auxiliary utility computation is verified not to change the corresponding ranking-only collection trajectory. Independent pure-CMA-ES runs therefore provide the online initialization reference; collection itself is not used as that reference.

### 4.5 Correctness pilot

The completed engineering pilot covers f1/f8, dimension five, instance one, seed 42, population ten. Six custom-PFN runs span all three ranking metrics. Each completed ten initialization populations and twenty selector decisions: 30 generations and exactly 200 true evaluations. All ten initialization states and incumbents matched independent pure-CMA-ES references in every run; all 120 later decisions selected minimum predicted loss and consumed five true evaluations. Eighty automated checks passed at the recorded revision. Repeated training produced bitwise-equal CPU weights and loss 0.056285.

The attempt took 205.26 seconds including startup and contracts, with maximum executing-worker RSS of 390.3 MiB and 96.26 MiB of output. Worker memory excludes the coordinator and separate descendants; VRAM and per-generation latency were not measured. One-batch training and two functions establish pipeline behavior, not optimization superiority, comparative foundation performance, or full-study resource requirements. The later checks below complete E00.

A subsequent matched-controls pilot trained and evaluated all five custom formulations on f1/f8: I_BCE, I_MSE, and the three ranking criteria. All formulations used the same 19 eligible states from the other function per fold. Ten online runs each completed 30 generations and exactly 200 true evaluations, including the shared 100-point initialization and 20 selector decisions. The joint f1 collection matched the ranking-only reference's candidates, history, truth, ranks, predictions, and optimizer states across all twenty collection generations. Unit checks also verified chronological feature windows and random-stream preservation.

Each joint collection used 200 trajectory evaluations plus 950 separately counted auxiliary evaluations (19 eligible states × five actions × ten look-ahead points). The complete matched pilot took 304.02 seconds including startup, contracts, reference collection, and training, with 391.9 MiB maximum executing-worker RSS outside contracts and 160.26 MiB output. This remains a one-batch correctness pilot. It supplies no statistically supported ranking-versus-improvement performance conclusion. Evidence is retained in `results/e00/matched_controls_verified/report.json` and summarized in [E00 status](e00_status.md).

| Component | Current evidence | Next required work |
|---|---|---|
| Custom ranking pipeline | All three criteria passed collection, training, and online checks on f1/f8 | Full corpus and benchmark runs |
| Common initialization | Exact objective-input equality in policy contracts; all pilot initialization states/incumbents match independent references | Retain checks in full-run manifests |
| Matched improvement controls | I_BCE and I_MSE passed; all five formulations share 19 eligible states per pilot fold | Full matched corpus and study training |
| Auxiliary evaluation isolation | Joint f1 states equal ranking-only states; feature windows and RNG restoration tested, including objective failure | Retain separate offline cost totals |
| Foundation paths | All 18 f1/f8 runs passed across the three extractors and three metrics | Run the complete E05 matrix |
| Context coverage | 72 MetaCentrum Kendall decisions used exactly 1,000 distinct real neighbors at one decision per fold for each extractor | Audit coverage on the frozen production corpus |
| Precomputed banks | Exact loader parity on 45 small fold-and-metric checks and nine real 1,000-context f21 checks. Nine f21 V3 decisions reproduced the saved predictions and choices. The MetaCentrum replay passed 72 fold/metric checks per extractor and one 1,000-neighbor decision per fold | Rebuild and recheck banks on the frozen production corpus |
| Resource sample | Five-function CPU sample, CUDA capacity at 1,000 rows, and real f21 CUDA replay passed | Measure complete-path timing, memory, and storage on production-sized banks |

On the local copy of the f21 cluster corpus, all three extractors had
1,092 eligible records. The precomputed path selected the same 1,000 rows
with the same labels and distances. Loading took 8–26 ms, compared with
3.6–9.6 seconds for raw JSONL on the same workstation. These timings cover
bank loading and preprocessing. GPU inference, feature extraction, and
full-study storage are measured separately. See the [resource check](e00_resource_check.md)
and [cluster audit](e00_metacentrum_commands.md).

The MetaCentrum replay rebuilt the banks for all three extractors:
ELA on an NVIDIA L40, DeepELA on an RTX A4000, and attention on a Quadro RTX 5000. All 72 fold/metric parity checks passed for each extractor, with
pools of 1,092–1,136 eligible rows. Median fold loading took 10–14 ms from
the bank versus 2.1–3.3 s from raw JSONL.

The recorded shared-initialization source revision is `00fddc3`; the matched-controls source revision is `9d864b3`. They are separate attempts with different scopes and command counts. Their timings must not be interpreted as a speed comparison between prediction targets.

The E01 analysis has also been exercised on 20 post-initialization states from this pilot corpus. It produces audited function-balanced summaries, a fixed-action comparator chosen strictly on other functions, and a provisional figure. Its [pilot diagnostic](e01_status.md) verifies the analysis workflow; full-corpus E01 conclusions remain outstanding.

### 4.6 Execution environment and reproducibility

The early custom-model pilots ran on CPU with Python 3.10.11 and PyTorch 2.11.0. The MetaCentrum V3 pilot used a separate Python 3.11/CUDA environment, with the checkpoint downloaded to compute-node scratch and verified by SHA-256. The ELA job ran on an NVIDIA L40 with Python 3.11.18 and PyTorch 2.5.1+cu121, and the DeepELA and attention context jobs also ran on L40 nodes. The bank replay ran ELA on an NVIDIA L40, DeepELA on an RTX A4000, and attention on a Quadro RTX 5000. All cluster jobs used TabPFN 9.2.0 and PyTorch 2.5.1+cu121. PBS assigned these GPUs, so production jobs must request a GPU type or report hardware strata separately. Record the installed packages, node model, runtime, and peak host and device memory for each production hardware stratum. The local five-function resource sample records worker RSS, and the CUDA probe records PyTorch allocator peaks.

The collaborator published `landscape_analysis` inside CMA-ES at commit `888f4064898fb9f1617872477d38aedcccaccf6b`. It supplies the ELA and DeepELA implementations and the attention head's auxiliary-label helpers. Archive the source revision, feature protocol, foundation checkpoint hash, attention checkpoint hash, and built-bank digest with each experiment.

Each run manifest retains method/formulation, criterion, function, instance, dimension, optimizer/training/feature/selector seeds, source and environment identity, corpus and model hashes, exact command, start/end times, stopping reason, output paths, and true/auxiliary evaluation totals. Use fresh run destinations because JSONL logs append. Preserve failed attempts and distinguish retries from independent runs. Dataset/control, checkpoint/formulation, and feature-protocol mismatches must fail visibly.

Training seeds initialize the PyTorch RNG as well as the streaming shuffle. The shared-initialization pilot reproduced one model's CPU weights and loss in a fresh process. This demonstrates that repeat on the tested CPU environment, not bitwise equivalence across CUDA versions or hardware. Archive model/checkpoint files rather than relying on regeneration alone.

Raw artifacts stay under `results/`, derived analyses under `eval_results/`, and compact specifications/manifests with the source. The [E00 launchers](../scripts/README.md#e00-pilot) and [matched-controls launcher](../scripts/README.md#matched-target-pilot) retain exact commands and resource sidecars. Cost instrumentation must accompany the main runs so E07 can reuse them.

## 5 Results and discussion

E00 provides correctness and resource evidence, and E01 has a two-function diagnostic. The cluster bank replay passed. The production order is to freeze and version the corpora, then run E01 → E02/E03 → E04 → E05 → E06 → E07. E06 diagnostics can begin as models finish. Capture E07 measurements throughout collection, training, and evaluation.

| Manuscript subsection | Evidence | Planned output | Question to answer |
|---|---|---|---|
| 5.1 Opportunity for surrogate selection | E01 | Figure 2 best-surrogate frequencies and ranking-regret headroom | Is there useful variation in which surrogate is best? |
| 5.2 Custom PFN and ranking metrics | E02 and E03 | Figure 3 fixed-budget curves; Table 3 all three custom-PFN metrics and baselines | Does learned ranking selection help, and which metric works? |
| 5.3 Prediction target under matched conditions | E04 | Table 4 paired improvement-versus-ranking differences | Is a gain attributable to the target or training formulation? |
| 5.4 TabPFN and feature extractors | E05 | Figure 4 the full extractor-by-metric comparison | How do the three feature representations compare with custom PFN? |
| 5.5 Selection quality and behavior | E06 | Figure 5 regret and action use; expanded tables in supplement | Do prediction and selection diagnostics explain online performance? |
| 5.6 Computational cost and practical tradeoffs | E07 | Table 5 objective usage, wall time, memory, and storage | Are gains worth the computational cost? |
| 5.7 Robustness and limitations | E08 through E12 when run | Compact sensitivity result; full results in supplement | Does the conclusion depend on warm-up, seeds, context, representation training, or dimension? |

### 5.1 Portfolio opportunity — E01

Analyze the five true surrogate losses on fully labeled held-out collection states, separately for Kendall, weighted Kendall, and NDCG. Record oracle-best sets, tie frequency, the loss gap between the best action and uniform selection, and how the best action varies by function group and search stage. Compare with a fixed action selected using non-held-out data only. Aggregate within functions before averaging functions.

Figure 2 will show best-surrogate frequencies and ranking-regret headroom, with complete per-function tables in the supplement. State statistics are averaged within runs, runs equally within functions, then functions equally. Oracle sets use absolute loss tolerance 1e-12 and split best-action credit equally across ties. Stage summaries use preceding true-evaluation counts. The held-out fixed action is selected using other functions' overall eligible-state means and is retained across stages.

This establishes whether there is an opportunity for useful state-dependent selection. It cannot establish that a learned policy exploits that opportunity or improves optimization. The offline oracle is a diagnostic, not an executable online baseline. E01 adds no optimizer runs. **Status:** analysis implemented and exercised on the two-function pilot; full ranking corpus and primary E01 findings remain pending.

Pilot diagnostic (f1/f8, one instance, 20 post-initialization states). These are function-balanced offline ranking-loss values, not optimization results:

| Criterion | Oracle loss | Uniform-selection regret | Held-out fixed regret | States with tied best actions |
|---|---:|---:|---:|---:|
| Kendall | 0.045556 | 0.164222 | 0.123333 | 50% |
| Weighted Kendall | 0.045616 | 0.182421 | 0.132773 | 50% |
| NDCG | 0.009776 | 0.066032 | 0.048102 | 50% |

Under all three criteria, the fractional oracle-best shares were GP Matérn 70%, local quadratic 25%, ranking SVR 5%, and 0% for local linear and random forest. The held-out fixed action was GP for f1, chosen using f8, and local quadratic for f8, chosen using f1. The fixed comparator therefore changes with the training functions, and it leaves regret above the oracle in both folds. Two functions and one instance support no full-BBOB conclusion or uncertainty estimate. Figure 2 will be rebuilt from the complete corpus. Evidence: `eval_results/e01/pilot_verified/`.

### 5.2 Baselines and custom ranking selectors — E02 and E03

E02 produces the common reference rows: pure CMA-ES, all five fixed surrogate policies, round robin, and ten uniform-random selector seeds. Its seventeen variants require 6,120 online runs. Hold portfolio, initialization, control, instances, optimizer seed, and budget fixed. Report every fixed policy rather than choosing a winner after looking at test results.

E03 trains R_K, R_WK, and R_NDCG with the same backbone, data states, training seed, and training budget. Only the ranking criterion changes. It requires 72 checkpoints and 1,080 online runs. Figure 3 and Table 3 will compare the three learned policies with the E02 references at all declared budgets, with the primary contrast at 1,000 evaluations. Include per-function differences and uncertainty.

This comparison answers whether custom ranking-based selection improves optimization and whether its criterion matters. It does not follow from lower offline ranking error alone. Report all three criteria even if none improves on the strongest fixed policy. **Status:** the three custom paths passed E00; primary E02/E03 runs remain planned.

### 5.3 Prediction target under matched conditions — E04

Train I_BCE and I_MSE on the same recorded states and five actions as E03, using the joint-label corpus. I_MSE uses the same sigmoid MSE architecture and exact-minimum rule as the ranking models; only the supervised target changes. I_BCE retains the earlier positive-label and decision formulation while matching the new portfolio and control.

Compare I_MSE with each ranking model to assess the target under matched regression. Compare I_BCE with I_MSE to assess the training/selection formulation as a package; this contrast does not isolate loss alone. Reuse E03 outputs rather than rerunning ranking selectors for this section. E04 adds 48 checkpoints and 720 online runs. Table 4 will report paired target-hit differences, while E06 will provide selected-action regret on common labeled states. Report auxiliary labeling cost separately in E07.

An improvement claim here requires better online outcomes under the matched protocol. The older seven-bundle paper is not the control for this inference. **Status:** both new formulations and shared-state construction passed the ten-run E00 pilot; full training and E04 optimization results remain planned. In the pilot, utilities were nonzero in 18 f1 and 17 f8 records and differed between actions in 17 records per function. The improvement target therefore varied between actions on these states, but the pilot says nothing about its value for selection.

### 5.4 TabPFN and feature representations — E05

Evaluate the complete three-by-three matrix: ELA, DeepELA medium 50D r10, and learned attention features, each with Kendall, weighted Kendall, and NDCG. Hold V3 weights, two estimators, context count 1,000, held-out exclusion, feature seed, common initialization, and top-50% control fixed. Train one attention head per held-out function and reuse it across criteria; context and query features must use the same head.

Compare each cell with the corresponding custom-PFN ranking model and the E02 baselines. This tests complete selector pipelines: the custom model sees evaluated points/candidates and up to 128 observations, while TabPFN sees features of 100 observations and a retrieved context. A difference cannot be attributed to architecture alone. E05 adds nine variants and 3,240 online runs. Figure 4 and its numerical supplement will show all nine cells at the declared budgets, with overhead supplied by E07.

The main question is whether a frozen foundation selector is competitive and which representation and criterion combinations are useful. **Status:** real V3 execution and 1,000-neighbor retrieval passed in E00. The local f1/f8 pilot covered all nine cells with ten context rows per fold. That job, which also ran six custom-PFN evaluations, took 39.6 minutes on CPU. The production corpus and full-budget E05 comparisons remain planned. Publication scope relative to the separate meta-feature adaptation paper still needs agreement.

### 5.5 Selection quality and behavior — E06

Freeze models, then score the same fully labeled held-out states. For cross-family comparisons, use states with at least 100 preceding true observations. Measure criterion-specific prediction MAE/MSE, oracle-set membership, selection regret, top-k diagnostics, and action frequencies by function and search stage. Evaluate improvement controls through the actions they select. Keep these records outside training and retrieval.

Using saved current-population truth, also form the mixed-value ranking obtained by replacing the predicted top half with true values. Compare its ranking loss with the original surrogate ranking loss. This tests whether numerical scale differences undermine useful raw ordering without adding benchmark objective calls. Keep offline-state diagnostics separate from on-policy action usage read from deployment logs.

Figure 5 and supplementary tables will describe whether model prediction and action behavior are consistent with the online outcomes. Collection and deployment distributions differ after decisions begin, so associations do not by themselves establish a causal mechanism. Additional true evaluation of unselected online candidates would require a separately identified diagnostic budget. E06 adds no online runs under the saved-state design. **Status:** planned after full models and held-out labels are available.

### 5.6 Computational cost — E07

Measure the complete online path: surrogate fitting, feature extraction, context retrieval, five TabPFN regression fits/predictions, and optimizer update. Separate startup/model loading from steady-state cost. Report total run time, median and p95 selection time, peak RAM/VRAM, corpus/model storage, custom/attention training time, and auxiliary objective calls. Compare methods on matching hardware, or report separate hardware strata.

Table 5 will relate these costs to online target-hit performance. A policy may save objective calls yet be slower on inexpensive BBOB functions. Report both quantities and account for the one-time bank build separately from online bank loading. E07 reuses instrumented E00–E05 runs, with profiling reruns counted separately. **Status:** five-function wall time, CUDA capacity, and bank-loading measurements are available. Complete-path production measurements remain planned.

E00 measurements available for sizing. Each warm decision is five V3 fit/predict calls on 1,000 synthetic rows with two estimators, excluding first-call model loading:

| Extractor (width) | Warm decision, single-thread CPU | Warm decision, RTX 3050 | Peak CUDA reserved |
|---|---:|---:|---:|
| DeepELA (24) | 71.29 s | 2.76 s | 0.78 GiB |
| ELA (55) | 112.48 s | 3.17 s | 1.20 GiB |
| Attention (64) | 116.72 s | 3.18 s | 1.35 GiB |

| Quantity | Measurement |
|---|---|
| Five-function CPU sample | 45 commands in 24.8 min; peak evaluation-worker RAM 1.59 GiB; 40.0 MiB output |
| Real f21 ELA CUDA replay | Three decisions on the 40-row real bank in 32.6 s including startup; 0.47 GiB reserved VRAM |
| Retrieval | 1,000 neighbors from a synthetic 455,400-row, 64-feature bank in 0.43 s (median) |
| Fold bank loading, MetaCentrum replay | 10–14 ms from precomputed banks versus 2.1–3.3 s from raw JSONL (medians, 1,092–1,136-row pools) |
| Ranking-label rebuild | 22–49 CPU-minutes per full fold bank if labels were not precomputed |
| Auxiliary labeling | 950 extra objective calls per 20-state matched collection (19 eligible states × five actions × ten look-ahead points) |

At the planned 583,200 V3 decisions, warm inference alone projects to about 492 GPU-hours on the RTX 3050 or 16,200 single-thread CPU-hours. The current output layout projects to about 389 GB, so the plan reserves at least 500 GB. These are projections from small samples on one workstation, not production measurements. The cluster replay ran on three different GPU models, so production timings must be grouped by hardware type. Details: [resource check](e00_resource_check.md).

### 5.7 Robustness and limitations — E08–E12

These follow-ups are separate from the 11,160-run primary matrix. Their order reflects the current plan; they are not silently included in primary run counts.

| Experiment | Change held against the primary protocol | What it establishes | Additional online runs | Placement |
|---|---|---|---:|---|
| E08 Initialization bridge | Repeat the five custom formulations with zero additional shared warm-up | Whether target conclusions depend on initialization; does not reproduce the old seven-bundle study | 1,800 | Section 5.7 and supplement |
| E09 Optimizer seeds | Repeat all 31 variants with optimizer seeds 43 and 44; retain checkpoints and other seeds | Sensitivity to optimizer randomness, not retraining uncertainty | 22,320 | Section 5.7 and supplement |
| E10 Context size | Add 100, 250, and 500 neighbors for all nine TabPFN cells; reuse 1,000-context runs | Context accuracy/cost dependence | 9,720 | Supplement |
| E11 Attention training | Replace each learned head with its frozen seed-42 initialization and recompute matching bank/query features | Value of training within the same attention architecture | 1,080 | Section 5.7 or supplement |
| E12 Dimension | Repeat the primary matrix in D=10 with new dimension-specific collection and training | Persistence after retraining in another dimension, not zero-shot transfer | 11,160 | Supplement or expanded paper |

E12 uses up to 2,000 collection generations/20,000 trajectory evaluations and a 2,000-evaluation online budget, reporting budgets 100, 200, 400, 1,000, and 2,000. Population ten and the 100-observation history/warm-up remain fixed. E08 is required if we claim comparability to the earlier initialization protocol; E09 is the first general optimizer-randomness extension. **Status:** all follow-ups planned.

For every results subsection, fill the measured effect and uncertainty, the comparison it answers, and the supported interpretation. The final discussion must account for collection-to-deployment state shift, a single primary dimension/training seed, differing custom/feature inputs, mixed-value merging, and unmeasured hardware/context regimes. Keep unsuccessful and null outcomes in the corresponding tables.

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
