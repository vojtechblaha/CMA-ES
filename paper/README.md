# Ranking based surrogate selection paper

Working title: **Predicting Ranking Accuracy for Dynamic Surrogate Selection in CMA-ES**.

This folder contains the working manuscript structure and the experiment specification we will fill in together.

- [Paper outline](outline.md): drafted abstract, introduction, methods, detailed setup/training protocol, full method/run matrix, verified pilot evidence, and experiment-by-experiment design and interpretation; remaining research results are marked explicitly.
- [Experiment plan](experiments.md): research questions, common protocol, method matrix, E00–E12 experiment checklist, execution order, comparisons, measurements, dependencies, and paper placement.
- [E00 status](e00_status.md): verified custom-PFN, shared initialization, and real V3 evidence, plus the [five-function resource check](e00_resource_check.md).
- [E01 status](e01_status.md): implemented portfolio-opportunity analysis, pilot diagnostics, aggregation/tie conventions, and remaining full-corpus work.

The primary study covers the correctness pilot and E01–E07. Its proposed evaluation matrix contains 11,160 online runs. E08–E12 separately cover warm-up compatibility, optimizer seeds, context size, attention-head training, and a dimension extension.

Common initialization and both matched five-surrogate improvement controls passed their small custom-PFN pilots. The real V3 f1/f8 pilot passed all three extractors and metrics. The 24-fold 1,000-record context run and the precomputed-bank replay passed on MetaCentrum. The next step is the production corpus.

The draft reports engineering evidence, with no claim of improved optimization performance. Raw results belong in `results/`, derived reports in `eval_results/`, and the manuscript remains outside ignored artifact directories.

## Inputs needed before the full study

- The landscape source and V3 weights have been verified locally. Stage the pinned CUDA runtime and licensed V3 weights for compute nodes before submitting the cluster check.
- Agree the boundary with the separate “Adaptive CMA-ES using meta-features” paper before allocating full runs to the overlapping feature-selector matrix.

## Previous article and publication plan

The previous article is [*PFN-Based Online Selection of Surrogate-Assisted CMA-ES Strategies*](https://ceur-ws.org/Vol-4323/paper5.pdf), by Vojtech Blaha, Vladyslav Furda, and Martin Holena, published in ITAT Workshops 2026, CEUR-WS 4323, pp. 67–79. It is now cited in the draft.

The user confirmed IEEE CEC 2027 as the target for this fourth article. The collaboration message assigns the other three articles as follows; the proposed distinction below still needs agreement with the collaborators.

| Article | Main question or role | Planned venue |
|---|---|---|
| Landscape analysis using TabPFN in BBOB | Landscape representations and the information captured by TabPFN-derived features | NeurIPS, proposed |
| Adaptive CMA-ES using meta-features | Exact adaptation/selection scope to confirm; overlaps this work if it also selects surrogates from landscape features | GECCO, proposed |
| TabPFN as a surrogate model in CMA-ES | Use TabPFN to approximate objective values inside optimization | NeurIPS, proposed |
| Predicting ranking accuracy for surrogate selection | Compare ranking and improvement supervision under a fixed portfolio/control; custom PFN and planned feature-based TabPFN selectors | CEC 2027, confirmed target |

The fourth article's central question is the prediction target. Its TabPFN component is a decision model that selects a surrogate, whereas the third article uses TabPFN as the objective surrogate itself. The nine extractor-by-metric variants remain in the approved experiment plan. Their placement and distinct claims relative to the second article should be agreed before the full matrix is launched.

Verified conference dates, checked on 6 December 2026:

| Venue | Official information | Relationship to the collaboration message |
|---|---|---|
| [GECCO 2027](https://gecco-2027.sigevo.org/Important%2BDates) | Abstract: 18 January; full paper: 25 January 2027 | The quoted 18 January is the abstract deadline |
| [IEEE CEC 2027](https://ieeecec.org/2027/authors/call-for-papers) | Full paper: 28 February; short paper: 15 March 2027 | Keep the quoted 20 February as a proposed internal completion deadline; it is not the currently published full-paper deadline |
| [NeurIPS 2027](https://neurips.cc/Conferences/FutureMeetings) | Official future-meeting information lists Europe; a 2027 submission deadline was not verified | May 2027 remains a planning assumption |

CEC's [full-paper instructions](https://ieeecec.org/2027/initial-paper-submission-instructions) currently allow eight pages including figures, tables, and references. The working manuscript will need to be condensed after the primary results and figures are available.

## Why the landscape source is needed

`landscape_analysis` is an external Python project reused by the current CMA-ES implementation, not another experiment we must independently reproduce. It preserves the same feature definitions and preprocessing as the collaborator's landscape work.

| Path | Imported component | Purpose |
|---|---|---|
| ELA feature extraction | `landscape_embeddings.embedders.ela._compute_feature_payload` | Convert the last 100 real observations into classical landscape meta-features |
| DeepELA feature extraction | `landscape_embeddings.embedders.deepela.DeepELAMedium50DR10Embedder` | Apply the agreed DeepELA wrapper/preprocessing and official checkpoint |
| Attention-head training | `landscape_embeddings.data.future_improvement.robust_objective_scale` and `FUTURE_IMPROVEMENT_CLASS_THRESHOLDS` | Construct the same normalized four-class auxiliary training target as the landscape project |

The point/history custom PFN, fixed/simple policies, and matched improvement controls do not require this project. Attention token extraction and the pooling network are implemented in CMA-ES; the external helpers are needed when training its attention head. Once a compatible head is trained, attention inference does not import these target helpers. TabPFN pretrained weights and DeepELA checkpoints are separate model artifacts.

The source is now available in [CMA-ES at commit 888f406](https://github.com/vojtechblaha/CMA-ES/tree/888f4064898fb9f1617872477d38aedcccaccf6b/landscape_analysis)
and merged locally on `furdav/foundation-extractor-pilot`. ELA, DeepELA, and
attention-label helper interfaces are present. Use the CMA-ES V3 runtime rather
than the landscape project's TabPFN 2.2.1 requirements. See the latest
[E00 status](e00_status.md) for what has actually executed.

## MetaCentrum readiness

This section records the 6 December 2026 checks. GPU jobs have since been submitted from the user's login shell and passed. See the [runbook](e00_metacentrum_commands.md). Noninteractive SSH still cannot query PBS (error 15010), so check jobs through their persistent `status.txt` files.

Read-only checks on 6 December 2026 confirmed SSH login as `furdav` on `skirit.metacentrum.cz`, the project at `/storage/brno2/home/furdav/CMA-ES`, PBS client tools, Singularity, and `pytorch_env.sif`. The remote checkout reports commit `a9c0b58`, so it is behind the locally tested feature branches. Its host Python is 3.13.5; the existing container's Python is 3.10.13. A separate compatible Python 3.11 foundation environment is still needed.

SSH and filesystem access are confirmed. Automated scheduler queries have not yet produced a usable queue snapshot, so current queue availability and account limits remain unverified. Per the user's instruction, ticket troubleshooting is deferred and is not a prerequisite for preparing the experiment environment and scripts. Scheduler status can be checked in the user's existing server session when job submission is needed.

The public [GPU inventory](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/clusters) lists suitable candidate hardware including A100, L40/L40S, and H100 nodes; inventory is not a reservation or proof of account-specific access. Existing job scripts already request CPU evaluation jobs and one-GPU training jobs. No jobs or remote project changes were made during these checks.

Subsequently, a bounded CPU pilot was prepared in an isolated source snapshot
and a fresh output directory; the existing checkout and results were preserved.
Automated submission was rejected by the scheduler, so it is **staged, not queued**.
See [E00 cluster status and the manual submission command](e00_status.md#metacentrum-cpu-pilot-staged-not-queued).
