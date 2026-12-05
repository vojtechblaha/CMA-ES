# Ranking based surrogate selection paper

Working title: **Predicting Ranking Accuracy for Dynamic Surrogate Selection in CMA-ES**.

This folder contains the working manuscript structure and the experiment specification we will fill in together.

- [Paper outline](outline.md): abstract, six main sections, results subsections, planned figures/tables, and placeholders for findings and references.
- [Experiment plan](experiments.md): research questions, common protocol, method matrix, E00–E12 experiment checklist, execution order, comparisons, measurements, dependencies, and paper placement.
- [E00 status](e00_status.md): verified custom-PFN pilot evidence, the training-seed fix, measured costs, and remaining gates.

The primary study covers the correctness pilot and E01–E07. Its proposed evaluation matrix contains 11,160 online runs. E08–E12 separately cover warm-up compatibility, optimizer seeds, context size, attention-head training, and a dimension extension.

The common 100-evaluation warm-up and the matched five-surrogate improvement controls are proposed protocol additions. They are not already implemented for every path. Start with E00 to verify correctness and measure compute/storage requirements before committing to the full matrix.

These are draft planning documents, with no new experimental findings claimed. Raw results belong in `results/`, derived reports in `eval_results/`, and these compact planning documents remain outside the ignored artifact directories.
