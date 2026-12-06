# E01 portfolio opportunity status

**The analysis is implemented and exercised on the existing pilot corpus. Full-study E01 evidence remains pending.** This work does not require the external landscape project, new selector training, or additional objective evaluations.

## Reproduce the pilot diagnostic

```bash
python scripts/local/analyze_portfolio_opportunity.py --corpus-root results/e00/matched_controls_verified/artifacts/e00_matched_train --output-dir eval_results/e01/pilot_verified
```

Choose a fresh output directory for another attempt. The source is the verified E00 joint ranking/improvement corpus: f1/f8, D=5, instance 1, optimizer seed 42, population ten. All 40 source records are validated; the default filter retains the 20 states with at least 100 preceding true evaluations. Each function contributes ten states, at generation indices 10–19 and preceding true-evaluation counts 100–190.

Local, Git-ignored outputs are `report.json`, `per_function.csv`, `summary.csv`, and `portfolio_opportunity.png`/`.pdf` under `eval_results/e01/pilot_verified`. The report records source hashes, analysis-source hashes, coverage, configuration, per-function summaries, and every held-out fixed-action choice. Vector CSV columns contain JSON arrays in the declared portfolio order.

## Analysis conventions

- Recompute Kendall, weighted Kendall, and NDCG losses from candidate-aligned saved ranks. Check predictions against those ranks, the common top-50% control, run identity, contiguous generations, and the preceding true history.
- Average state statistics within each run, runs equally within each function, and functions equally in the overall summary. Function groups use equal function weights too.
- Compute uniform-selection loss as the exact average of the five action losses; it is not a sampled random-policy run. Oracle loss is the minimum available loss at each state.
- Choose the fixed comparator separately for each held-out function and criterion using only other functions' mean losses across all eligible stages. The chosen action then stays fixed throughout the held-out function's stage summaries. Exact fixed-score ties use portfolio order.
- Treat losses within absolute tolerance 1e-12 of the minimum as an oracle-best set. Split one unit of best-action credit equally among its members; also report membership and unique-best shares. Best-set change counts adjacent states whose best sets are disjoint, avoiding apparent switches caused solely by arbitrary tie-breaking.
- Stage boundaries use the optimizer's preceding true-evaluation count, not the history array's capped length. The current collector serializes at most 512 history rows.

The report fails on malformed or appended records, mismatched controls/portfolio, leaked or wrong history, nonfinite predictions, aliased run identities, insufficient functions for held-out fixed selection, or a corpus that changes during analysis. Existing output directories are preserved.

## Observed pilot values

These are function-balanced **offline ranking-loss diagnostics**, not target-hit improvements or learned-selector results. Criterion scales are interpreted separately.

| Criterion | Oracle loss | Uniform-selection regret | Held-out fixed regret | States with tied best actions |
|---|---:|---:|---:|---:|
| Kendall | 0.045556 | 0.164222 | 0.123333 | 50% |
| Weighted Kendall | 0.045616 | 0.182421 | 0.132773 | 50% |
| NDCG | 0.009776 | 0.066032 | 0.048102 | 50% |

For all three criteria in this small subset, fractional oracle-best shares are GP Matérn 70%, local quadratic 25%, ranking SVR 5%, local linear 0%, and random forest 0%. The held-out fixed action is GP for f1, selected using f8; it is local quadratic for f8, selected using f1. These frequencies do not identify the best online optimizer or a generally best fixed surrogate.

The figure displays fractional best-action shares and the gap between each offline reference and the statewise oracle. Nonzero gaps demonstrate headroom on these saved states; they do not prove that a learned policy exploits it or improves optimization. Two functions and one instance per function do not support full-BBOB conclusions or uncertainty estimates for the primary study.

## Verification and next work

Focused checks cover known losses, strict held-out exclusion, unequal function/run counts, tied and overlapping oracle sets, truncated history, record corruption, changing sources, and preservation of existing outputs. The pilot PNG/PDF are inspected for readability; source and artifact identity are retained in the report.

Next, prepare the independent fixed/simple-policy baseline workflow and representative custom-path resource sample. Full E01 interpretation needs the versioned 24-function corpus. Real TabPFN/extractor execution, full context coverage, and the remaining E00 gates stay separate from this preliminary diagnostic.
