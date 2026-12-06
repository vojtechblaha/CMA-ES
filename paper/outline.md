# Paper outline

See the [experiment plan](experiments.md) for the protocol, experiment IDs, comparisons, and run counts.

Working title: **Predicting Ranking Accuracy for Dynamic Surrogate Selection in CMA-ES**

The numbered sections below are the manuscript structure. Experiment IDs refer to the checklist later in this Page. Draft the methods and setup first; fill the results after analysis; write the abstract and conclusion last.

## Abstract

Fill five elements in order: the surrogate-selection problem; ranking prediction with common evolution control; custom PFN and TabPFN with landscape representations; the benchmark protocol; the principal measured result and its limitation.

To fill: [main quantitative result], [comparison baseline], [scope of the finding].

## 1 Introduction

Explain why surrogate choice changes during optimization, motivate ordering quality for CMA-ES, and introduce the earlier improvement-target approach. State RQ1 through RQ4 and the differences from the previous paper: ranking targets, a five-surrogate portfolio, common top-50% evolution control, and the TabPFN feature-based selector.

To fill: [motivating example], [verified related citations], [final contributions supported by E03 through E07].

## 2 Related work

Cover surrogate-assisted CMA-ES and evolution control, adaptive surrogate selection, ranking criteria, and PFN/TabPFN approaches with landscape features. Distinguish TabPFN used as the decision model from TabPFN used as an objective-function surrogate.

To fill: [short comparison with the previous article], [literature table if needed], [specific novelty supported by the final experiments].

## 3 Method

### 3.1 Common optimization framework

Define the CMA-ES state, population, history, true-evaluation budget, five surrogate implementations, and initialization. Describe the shared 100-evaluation warm-up separately from top-50% control after initialization. Table 1 specifies the portfolio and common settings.

### 3.2 Ranking targets and data collection

Explain how all five surrogates predict the same population using preceding history. Save true and predicted ranks in candidate order, including ties. Define Kendall, weighted Kendall, and NDCG losses using the implemented conventions. Explain why collection is metric-independent and why ranking labels are computed before evolution control.

### 3.3 Custom PFN selector

Describe the existing point/history representation, backbone, sigmoid outputs, MSE training, and minimum predicted-loss decision. Distinguish the matched improvement controls and their targets.

### 3.4 TabPFN selector and landscape representations

Describe the last 100 true observations, ELA, DeepELA, and learned attention pooling; held-out-function exclusion; context-only preprocessing; retrieval of 1,000 neighbors; and one regression task per surrogate. TabPFN foundation weights remain frozen. The attention pooling head is trained on the existing auxiliary four-class future-improvement task over 10D future evaluations; its supervision is distinct from the selector’s ranking targets.

### 3.5 Online selection and evaluation accounting

Describe choosing one surrogate, evaluating its five best predicted candidates truly, merging values, and updating CMA-ES. Separate offline labeling cost from online objective evaluations. The implemented merge compares true objective values with remaining surrogate predictions, so accurate raw-surrogate ordering does not guarantee accurate ordering after substitution. Document the [existing value-merging rule](https://github.com/vojtechblaha/CMA-ES/blob/ced62f9/src/pfn_cmaes/stubs/evolution_controls.py) and analyze this distinction in E06.

Planned assets: Figure 1 method/data-flow diagram; Table 1 portfolio and controls. To fill: [notation], [pseudocode], [exact package/checkpoint versions].

## 4 Experimental setup

### 4.1 Benchmark and splits

State BBOB functions 1–24, dimension 5, collection instances 1–20, evaluation instances 1–15, and leave-one-function-out training. Exclude every record from the evaluated function before representation training, normalization, retrieval, and selector fitting.

### 4.2 Compared methods

List the complete method matrix, including both matched improvement controls, all twelve ranking selectors, the five fixed policies, simple selectors, and pure CMA-ES. Explain why the old seven-bundle paper is historical context rather than a controlled target comparison.

### 4.3 Metrics and statistical analysis

Define the fixed-budget target-hit ratio, function-balanced aggregation, selected-surrogate ranking regret, and overhead. Predeclare the primary budget and comparisons. Distinguish optimizer seeds from selector seeds and training seeds.

### 4.4 Reproducibility

Record code revision, environment, hardware, corpus and model hashes, seed lists, run manifests, and failure handling.

Planned asset: Table 2 protocol and method matrix. To fill: [final run counts], [hardware], [artifact locations].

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

For each subsection fill: [observation with uncertainty], [comparison], [supported interpretation], [limitation]. Keep explanations of mechanisms tentative unless the corresponding ablation supports them. Combine or move assets to the supplement to fit the venue.

## 6 Conclusion

Answer the research questions within the tested scope. State when ranking prediction helps, whether TabPFN is competitive, and the cost of the best-performing approaches. Identify limitations such as a single dimension, a single training seed, or shift from pure-CMA-ES collection states to online states.

To fill: [three evidence-backed conclusions], [practical implication], [next research step].

## References

To fill with verified primary sources and the previous article.

## Supplementary material

Include complete per-function tables, all metrics, diagnostics and tie handling, expanded runtime distributions, optional experiments, and commands/configuration manifests. Preserve null and unsuccessful results.
