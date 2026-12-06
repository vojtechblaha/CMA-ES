# State-free dynamic baselines

These jobs evaluate all methods on BBOB dimension 5, functions 1--24,
instances 1--15, a maximum of 1,000 true evaluations, and CMA-ES seed 42.

## Submit

Uniform random uses ten selector seeds (1000--1009). Its 240 array elements
encode 24 functions by 10 seeds:

```bash
qsub scripts/remote/pbs/jobs/eval_uniform_random_matched.sh
```

Round robin is deterministic and therefore needs one 24-function array:

```bash
qsub scripts/remote/pbs/jobs/eval_round_robin_matched.sh
```

Outputs are collected under:

```text
results/dynamic_baselines_v1_matched_i1_15/
  uniform_random/seed_1000/ ... seed_1009/
  round_robin/
```

## Transfer

After both arrays finish:

```bash
tar -C results -czf dynamic_baselines_v1_matched_i1_15.tar.gz \
  dynamic_baselines_v1_matched_i1_15
sha256sum dynamic_baselines_v1_matched_i1_15.tar.gz
```

## Analyze locally

Extract the archive into the repository's `results` directory, then run:

```bash
python scripts/local/analyze_dynamic_baselines.py
```

The analysis checks that every experiment contains 15 instances and all ten
uniform-random seeds. It writes CSV tables, a Markdown summary, and PDF/PNG
performance curves to `eval_results/dynamic_baselines_v1_matched`.
