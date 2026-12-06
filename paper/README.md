# Ranking based surrogate selection paper

Working title: **Predicting Ranking Accuracy for Dynamic Surrogate Selection in CMA-ES**.

This folder contains the working manuscript structure and the experiment specification we will fill in together.

- [Paper outline](outline.md): drafted abstract, introduction, methods, setup, engineering evidence, results map, and verified background references; remaining research results are marked explicitly.
- [Experiment plan](experiments.md): research questions, common protocol, method matrix, E00–E12 experiment checklist, execution order, comparisons, measurements, dependencies, and paper placement.
- [E00 status](e00_status.md): verified custom-PFN and shared-initialization evidence, the training-seed fix, measured costs, and remaining gates.

The primary study covers the correctness pilot and E01–E07. Its proposed evaluation matrix contains 11,160 online runs. E08–E12 separately cover warm-up compatibility, optimizer seeds, context size, attention-head training, and a dimension extension.

Common initialization and both matched five-surrogate improvement controls passed their small custom-PFN correctness pilots. Real foundation execution, full context coverage, and representative resource checks remain E00 gates. Finish those checks before committing to the full matrix.

The draft reports engineering evidence, with no claim of improved optimization performance. Raw results belong in `results/`, derived reports in `eval_results/`, and the manuscript remains outside ignored artifact directories.

## Inputs needed before the full study

- Previous article title/DOI/link, to cite and describe the earlier method and results accurately.
- Available compute: active cluster or machine, CPU/GPU model and memory, storage, and approximate allocation. Existing PBS scripts target MetaCentrum; availability and access for these runs are unconfirmed.
- Location of the external `landscape_analysis` source and any private attention/DeepELA artifacts required by it. The foundation runtime can then be prepared separately from the verified CPU environment.
- Target venue and deadline. As checked on 6 December 2026, [IEEE CEC 2027](https://ieeecec.org/2027/authors/call-for-papers) lists 28 February 2027 for full papers and 15 March 2027 for short papers. Its [full-paper instructions](https://ieeecec.org/2027/initial-paper-submission-instructions) specify a maximum of eight pages including references. This is a candidate venue, not a confirmed submission plan.
