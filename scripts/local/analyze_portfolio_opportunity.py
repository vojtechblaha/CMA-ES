"""E01: function-balanced ranking headroom, with a strictly held-out fixed baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from pfn_cmaes.ranking import MATCHED_CONTROL, RANKING_METRICS, objective_ranks, ranking_distance  # noqa: E402
from pfn_cmaes.storage.provenance import source_metadata  # noqa: E402
from scripts.local.e00_validation import PORTFOLIO, file_hash, require  # noqa: E402

TIE_ATOL = 1e-12
RUN_PATTERN = re.compile(r"f(\d+)_i(\d+)_d(\d+)_s(\d+)")
MEAN_FIELDS = (
    "mean_loss",
    "fractional_best_share",
    "best_membership",
    "unique_best_share",
    "oracle_loss",
    "uniform_loss",
    "loss_spread",
    "tie_rate",
    "uniform_regret",
)


def stage_for(prior: int) -> str:
    for boundary, label in ((100, "0_to_99"), (200, "100_to_199"), (500, "200_to_499"), (1000, "500_to_999")):
        if prior < boundary:
            return label
    return "1000_plus"


def group_for(function: int) -> str:
    for boundary, label in (
        (5, "separable"),
        (9, "low_moderate_conditioning"),
        (14, "high_conditioning_unimodal"),
        (19, "multimodal_adequate_structure"),
        (24, "multimodal_weak_structure"),
    ):
        if function <= boundary:
            return label
    raise ValueError(f"Not a BBOB function: {function}")


@dataclass
class Totals:
    states: int = 0
    loss: np.ndarray = field(default_factory=lambda: np.zeros(5))
    shares: np.ndarray = field(default_factory=lambda: np.zeros(5))
    membership: np.ndarray = field(default_factory=lambda: np.zeros(5))
    unique: np.ndarray = field(default_factory=lambda: np.zeros(5))
    oracle: float = 0.0
    spread: float = 0.0
    ties: int = 0
    changes: int = 0
    transitions: int = 0
    previous_best: set[int] | None = None
    previous_generation: int | None = None

    def add(self, loss: np.ndarray, generation: int) -> None:
        best = set(np.flatnonzero(loss <= loss.min() + TIE_ATOL).tolist())
        indices = sorted(best)
        self.loss += loss
        self.membership[indices] += 1
        self.shares[indices] += 1 / len(best)
        if len(best) == 1:
            self.unique[indices] += 1
        if self.previous_generation == generation - 1:
            self.transitions += 1
            self.changes += int(self.previous_best.isdisjoint(best))
        self.previous_best, self.previous_generation = best, generation
        self.states += 1
        self.oracle += float(loss.min())
        self.spread += float(np.ptp(loss))
        self.ties += int(len(best) > 1)

    def finish(self) -> dict:
        mean = self.loss / self.states
        oracle = self.oracle / self.states
        return {
            "n_states": self.states,
            "n_runs": 1,
            "mean_loss": mean.tolist(),
            "fractional_best_share": (self.shares / self.states).tolist(),
            "best_membership": (self.membership / self.states).tolist(),
            "unique_best_share": (self.unique / self.states).tolist(),
            "oracle_loss": oracle,
            "uniform_loss": float(mean.mean()),
            "uniform_regret": float(mean.mean() - oracle),
            "loss_spread": self.spread / self.states,
            "tie_rate": self.ties / self.states,
            "disjoint_best_change_rate": self.changes / self.transitions if self.transitions else None,
        }


def average(rows: list[dict], *, include_fixed: bool = False) -> dict:
    fields = (*MEAN_FIELDS, "lofo_fixed_loss", "lofo_fixed_regret") if include_fixed else MEAN_FIELDS
    result = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in fields}
    rates = [row["disjoint_best_change_rate"] for row in rows if row["disjoint_best_change_rate"] is not None]
    result.update(
        n_states=sum(row["n_states"] for row in rows),
        n_runs=sum(row["n_runs"] for row in rows),
        disjoint_best_change_rate=float(np.mean(rates)) if rates else None,
    )
    return result


def validate_row(row: dict, identity: tuple[int, int, int, int], generation: int, history_x, history_y) -> int:
    function, instance, dimension, _ = identity
    require(row["prediction_target"] == "ranking", "Expected a ranking corpus")
    require(row["generation_index"] == generation, "Duplicate, appended, or missing generation")
    require(row["run_id"] == f"f{function}_i{instance}_d{dimension}_s{identity[3]}", "Run identity mismatch")
    require((row["function_id"], row["instance_id"], row["dimension"]) == identity[:3], "Record identity mismatch")
    require(row["metadata"]["common_evolution_control"] == MATCHED_CONTROL, "Expected common top fraction 0.5")
    require(row["optimizer_state"]["evaluations"] == generation * 10, "Wrong prior true-evaluation count")
    require(np.array_equal(row["history_x"], list(history_x)), "History points do not match preceding truth")
    require(np.array_equal(row["history_y"], list(history_y)), "History values do not match preceding truth")
    x, y = np.asarray(row["candidate_x"]), np.asarray(row["true_y"])
    require(x.shape == (10, dimension) and np.isfinite(x).all(), "Expected ten finite candidate points")
    require(y.shape == (10,), "Truth must align with ten candidates")
    require(np.array_equal(row["true_ranks"], objective_ranks(y)), "Truth ranks are not candidate-aligned")
    require(tuple(row["surrogate_ranks"]) == PORTFOLIO, "Surrogate rank portfolio/order mismatch")
    require(tuple(row["surrogate_predictions"]) == PORTFOLIO, "Prediction portfolio/order mismatch")
    for name in PORTFOLIO:
        prediction = np.asarray(row["surrogate_predictions"][name])
        require(prediction.shape == (10,), "Prediction shape mismatch")
        require(np.array_equal(row["surrogate_ranks"][name], objective_ranks(prediction)), "Prediction rank mismatch")
    for index in np.argsort(y, kind="stable"):  # the collector appends ties in candidate order
        history_x.append(x[index].tolist())
        history_y.append(float(y[index]))
    return generation * 10


def analyze(corpus: Path, *, dimension: int = 5, min_true_evals: int = 100) -> dict:
    require(dimension > 0 and min_true_evals >= 0, "Invalid dimension or minimum true-evaluation count")
    totals: dict[tuple, Totals] = defaultdict(Totals)
    sources, identities = [], []
    seen = analyzed = 0
    for path in sorted(corpus.glob("f*_i*_d*_s*/dataset.jsonl")):
        match = RUN_PATTERN.fullmatch(path.parent.name)
        require(match is not None, f"Malformed run directory: {path.parent}")
        identity = tuple(map(int, match.groups()))
        if identity[2] != dimension:
            continue
        require(
            path.parent.name == f"f{identity[0]}_i{identity[1]}_d{identity[2]}_s{identity[3]}",
            "Noncanonical run identity",
        )
        require(identity not in identities, "Duplicate run identity")
        require(identity[0] in range(1, 25) and identity[1] > 0, "Invalid BBOB function or instance")
        identities.append(identity)
        history_x, history_y = deque(maxlen=512), deque(maxlen=512)
        count = kept = 0
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for line_number, line in enumerate(stream, 1):
                digest.update(line)
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    prior = validate_row(row, identity, count, history_x, history_y)
                    if prior >= min_true_evals:
                        for metric in RANKING_METRICS:
                            loss = np.asarray(
                                [
                                    ranking_distance(row["true_ranks"], row["surrogate_ranks"][name], metric)
                                    for name in PORTFOLIO
                                ]
                            )
                            for stage in ("all", stage_for(prior)):
                                totals[(identity, metric, stage)].add(loss, count)
                        kept += 1
                    count += 1
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
        require(count > 0, f"Empty dataset: {path}")
        require(file_hash(path) == digest.hexdigest(), f"Dataset changed during analysis: {path}")
        sources.append(
            {"path": str(path.resolve()), "sha256": digest.hexdigest(), "records": count, "eligible_records": kept}
        )
        seen += count
        analyzed += kept
    require(sources and analyzed, "No eligible ranking records; check corpus root, dimension, and minimum count")
    by_function = defaultdict(list)
    for (identity, metric, stage), total in totals.items():
        by_function[(identity[0], metric, stage)].append(total.finish())
    functions = sorted({key[0] for key in by_function})
    require(len(functions) >= 2, "At least two eligible functions are required for held-out fixed selection")
    function_rows = [
        {"function_id": function, "group": group_for(function), "metric": metric, "stage": stage, **average(rows)}
        for (function, metric, stage), rows in sorted(by_function.items())
    ]
    fixed_choices = []
    for function in functions:
        for metric in RANKING_METRICS:
            training = [
                row
                for row in function_rows
                if row["function_id"] != function and row["metric"] == metric and row["stage"] == "all"
            ]
            losses = np.mean([row["mean_loss"] for row in training], axis=0)
            chosen = int(np.argmin(losses))
            fixed_choices.append(
                {
                    "held_out_function": function,
                    "metric": metric,
                    "training_functions": [row["function_id"] for row in training],
                    "training_mean_losses": losses.tolist(),
                    "surrogate": PORTFOLIO[chosen],
                }
            )
            for row in function_rows:
                if row["function_id"] == function and row["metric"] == metric:
                    row["lofo_fixed_surrogate"] = PORTFOLIO[chosen]
                    row["lofo_fixed_loss"] = row["mean_loss"][chosen]
                    row["lofo_fixed_regret"] = row["lofo_fixed_loss"] - row["oracle_loss"]
    groups = defaultdict(list)
    for row in function_rows:
        for group in ("all_functions", row["group"]):
            groups[(group, row["metric"], row["stage"])].append(row)
    summaries = [
        {
            "group": group,
            "metric": metric,
            "stage": stage,
            "n_functions": len(rows),
            **average(rows, include_fixed=True),
        }
        for (group, metric, stage), rows in sorted(groups.items())
    ]
    expected = {(f, i, dimension, 42) for f in range(1, 25) for i in range(1, 21)}
    return {
        "scope": "Offline corpus opportunity; no learned-selector or online-performance claim",
        "coverage": {
            "functions": functions,
            "runs": len(identities),
            "records_seen": seen,
            "records_analyzed": analyzed,
            "primary_collection_grid_present": set(identities) == expected,
        },
        "protocol": {
            "dimension": dimension,
            "min_prior_true_evaluations": min_true_evals,
            "population": 10,
            "control": MATCHED_CONTROL,
            "portfolio": PORTFOLIO,
            "metrics": RANKING_METRICS,
            "tie_atol": TIE_ATOL,
            "aggregation": "state mean within run, equal runs within function, equal functions",
            "fixed_selection": "Other-function mean loss across eligible stages; raw minimum, portfolio-order ties",
            "change_rate": "Adjacent eligible states with disjoint best sets; average defined run rates",
        },
        "sources": sources,
        "fixed_choices": fixed_choices,
        "by_function": function_rows,
        "summary": summaries,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()}
            )


def plot(report: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        next(
            row
            for row in report["summary"]
            if row["group"] == "all_functions" and row["stage"] == "all" and row["metric"] == metric
        )
        for metric in RANKING_METRICS
    ]
    labels = ["Kendall", "Weighted Kendall", "NDCG"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
    bottom = np.zeros(3)
    for index, name in enumerate(PORTFOLIO):
        values = np.asarray([row["fractional_best_share"][index] for row in rows])
        axes[0].bar(labels, values, bottom=bottom, label=name)
        bottom += values
    axes[0].set(ylim=(0, 1), ylabel="Fractional oracle-best share", title="(a) Best surrogate, with ties split equally")
    axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.15), ncol=3)
    x = np.arange(3)
    axes[1].bar(x - 0.18, [row["uniform_regret"] for row in rows], width=0.36, label="Uniform minus oracle")
    axes[1].bar(x + 0.18, [row["lofo_fixed_regret"] for row in rows], width=0.36, label="Held-out fixed minus oracle")
    axes[1].set(xticks=x, xticklabels=labels, ylabel="Mean ranking-loss regret", title="(b) Offline selection headroom")
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.15))
    coverage = report["coverage"]
    scope = "E01 corpus diagnostic" if coverage["primary_collection_grid_present"] else "E01 pilot corpus diagnostic"
    fig.suptitle(
        f"{scope}: {len(coverage['functions'])} functions, {coverage['records_analyzed']} states\n"
        "Function-balanced; ranking criteria interpreted separately",
        fontsize=12,
    )
    for extension in ("png", "pdf"):
        fig.savefig(output / f"portfolio_opportunity.{extension}", dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dimension", type=int, default=5)
    parser.add_argument("--min-true-evals", type=int, default=100)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("Choose a fresh --output-dir; existing results are preserved")
    report = analyze(args.corpus_root, dimension=args.dimension, min_true_evals=args.min_true_evals)
    revision = source_metadata(REPO_ROOT)
    report["git_commit"] = revision["commit"]
    report["script_sha256"] = file_hash(Path(__file__))
    report["git_dirty"] = revision["dirty"]
    report["git_metadata_provider"] = revision["provider"]
    report["source_sha256"] = {
        str(path.relative_to(REPO_ROOT)): file_hash(path)
        for path in (
            Path(__file__).resolve(),
            REPO_ROOT / "src/pfn_cmaes/ranking.py",
            REPO_ROOT / "scripts/local/e00_validation.py",
            REPO_ROOT / "src/pfn_cmaes/storage/provenance.py",
        )
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "per_function.csv", report["by_function"])
    write_csv(args.output_dir / "summary.csv", report["summary"])
    plot(report, args.output_dir)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Analyzed {report['coverage']['records_analyzed']} states; report: {args.output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
