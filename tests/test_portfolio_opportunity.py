import json
from pathlib import Path

import numpy as np
import pytest

from pfn_cmaes.ranking import MATCHED_CONTROL, objective_ranks
from scripts.local.analyze_portfolio_opportunity import PORTFOLIO, analyze, main


def write_run(root, function, *, instance=1, generations=12, predictions=None, true_y=None):
    run_id = f"f{function}_i{instance}_d5_s42"
    path = root / run_id / "dataset.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, history_x, history_y = [], [], []
    for generation in range(generations):
        x = np.arange(50).reshape(10, 5) + generation * 100 + instance
        y = np.arange(10, dtype=float) if true_y is None else np.asarray(true_y, dtype=float)
        values = predictions(generation) if predictions else [y, *[y[::-1]] * 4]
        values = {name: np.asarray(value).tolist() for name, value in zip(PORTFOLIO, values, strict=True)}
        rows.append(
            {
                "run_id": run_id,
                "function_id": function,
                "instance_id": instance,
                "dimension": 5,
                "generation_index": generation,
                "prediction_target": "ranking",
                "metadata": {"common_evolution_control": MATCHED_CONTROL},
                "optimizer_state": {"evaluations": generation * 10},
                "candidate_x": x.tolist(),
                "true_y": y.tolist(),
                "true_ranks": objective_ranks(y).tolist(),
                "history_x": list(history_x[-512:]),
                "history_y": list(history_y[-512:]),
                "surrogate_predictions": values,
                "surrogate_ranks": {name: objective_ranks(value).tolist() for name, value in values.items()},
            }
        )
        order = np.argsort(y, kind="stable")  # as the collector appends evaluated points
        history_x.extend(x[order].tolist())
        history_y.extend(y[order].tolist())
    save(path, rows)
    return path, rows


def save(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def function_row(report, function, metric="kendall", stage="all"):
    return next(
        row
        for row in report["by_function"]
        if (row["function_id"], row["metric"], row["stage"]) == (function, metric, stage)
    )


def test_known_headroom_and_strict_held_out_choice(tmp_path):
    y = np.arange(10)
    write_run(tmp_path, 1)
    path, rows = write_run(tmp_path, 8, predictions=lambda g: [y[::-1], y, *[y[::-1]] * 3])
    result = analyze(tmp_path)
    assert result["coverage"]["records_seen"] == 24
    assert result["coverage"]["records_analyzed"] == 4
    assert result["coverage"]["primary_collection_grid_present"] is False
    first = function_row(result, 1)
    assert first["oracle_loss"] == pytest.approx(0, abs=1e-12)
    assert first["uniform_regret"] == pytest.approx(0.8)
    assert first["lofo_fixed_surrogate"] == PORTFOLIO[1]
    assert first["lofo_fixed_regret"] == pytest.approx(1)
    assert first["fractional_best_share"] == [1, 0, 0, 0, 0]
    # Altering held-out f8 cannot change the action trained for f8 using f1.
    before = function_row(result, 8)["lofo_fixed_surrogate"]
    for row in rows:
        row["surrogate_predictions"] = {name: y.tolist() for name in PORTFOLIO}
        row["surrogate_ranks"] = {name: objective_ranks(y).tolist() for name in PORTFOLIO}
    save(path, rows)
    assert function_row(analyze(tmp_path), 8)["lofo_fixed_surrogate"] == before == PORTFOLIO[0]
    assert all(choice["held_out_function"] not in choice["training_functions"] for choice in result["fixed_choices"])


@pytest.mark.parametrize("count", [2, 5])
def test_ties_split_credit_and_do_not_create_switches(tmp_path, count):
    y = np.arange(10)

    def predictions(generation):
        return [y] * count + [y[::-1]] * (5 - count)

    for function in (1, 8):
        write_run(tmp_path, function, predictions=predictions)
    row = function_row(analyze(tmp_path), 1)
    assert row["tie_rate"] == 1
    np.testing.assert_allclose(row["fractional_best_share"], [1 / count] * count + [0] * (5 - count))
    assert sum(row["fractional_best_share"]) == pytest.approx(1)
    assert row["best_membership"] == [1] * count + [0] * (5 - count)
    assert row["unique_best_share"] == [0] * 5
    assert row["disjoint_best_change_rate"] == 0


@pytest.mark.parametrize("overlap,expected", [(False, 1), (True, 0)])
def test_best_set_change_is_tie_aware(tmp_path, overlap, expected):
    y = np.arange(10)

    def predictions(generation):
        best = {0, 1} if generation % 2 == 0 else ({1, 2} if overlap else {2, 3})
        return [y if index in best else y[::-1] for index in range(5)]

    for function in (1, 8):
        write_run(tmp_path, function, predictions=predictions)
    assert function_row(analyze(tmp_path), 1)["disjoint_best_change_rate"] == expected


def test_training_fixed_action_balances_functions_not_record_counts(tmp_path):
    y = np.arange(10)
    write_run(tmp_path, 1)
    write_run(tmp_path, 8)  # f8 favors first surrogate.
    for instance in range(1, 6):
        write_run(tmp_path, 12, instance=instance, predictions=lambda g: [np.ones(10), y, *[y[::-1]] * 3])
    result = analyze(tmp_path)
    audit = next(row for row in result["fixed_choices"] if row["held_out_function"] == 1 and row["metric"] == "kendall")
    np.testing.assert_allclose(audit["training_mean_losses"][:2], [0.25, 0.5])
    assert audit["surrogate"] == PORTFOLIO[0]
    assert function_row(result, 12)["n_runs"] == 5


@pytest.mark.parametrize("corruption", ["append", "truth", "prediction", "history", "control", "identity", "nonfinite"])
def test_corrupt_corpus_is_rejected_with_source_location(tmp_path, corruption):
    write_run(tmp_path, 1)
    path, rows = write_run(tmp_path, 8)
    if corruption == "append":
        rows.append(rows[0])
    elif corruption == "truth":
        rows[10]["true_ranks"].reverse()
    elif corruption == "prediction":
        rows[10]["surrogate_ranks"][PORTFOLIO[0]].reverse()
    elif corruption == "history":
        rows[10]["history_x"][0][0] = 99999
    elif corruption == "control":
        rows[10]["metadata"]["common_evolution_control"] = {}
    elif corruption == "identity":
        rows[10]["function_id"] = 1
    else:
        rows[10]["surrogate_predictions"][PORTFOLIO[0]][0] = float("nan")
    save(path, rows)
    with pytest.raises(ValueError, match="dataset.jsonl:"):
        analyze(tmp_path)


def test_stages_use_true_count_not_truncated_history(tmp_path):
    for function in (1, 8):
        write_run(tmp_path, function, generations=102)
    result = analyze(tmp_path, min_true_evals=1000)
    assert result["coverage"]["records_analyzed"] == 4
    assert function_row(result, 1, stage="1000_plus")["n_states"] == 2


def test_missing_training_functions_and_empty_eligibility_fail(tmp_path):
    write_run(tmp_path, 1)
    with pytest.raises(ValueError, match="two eligible functions"):
        analyze(tmp_path)
    with pytest.raises(ValueError, match="No eligible"):
        analyze(tmp_path, min_true_evals=10000)


def test_existing_output_is_preserved(tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("original")
    with pytest.raises(SystemExit):
        main(["--corpus-root", str(tmp_path), "--output-dir", str(tmp_path)])
    assert marker.read_text() == "original"


def test_alias_directory_cannot_duplicate_a_run(tmp_path):
    original, _ = write_run(tmp_path, 1)
    write_run(tmp_path, 8)
    alias = tmp_path / "f01_i1_d5_s42/dataset.jsonl"
    alias.parent.mkdir()
    alias.write_bytes(original.read_bytes())
    with pytest.raises(ValueError, match="run identity"):
        analyze(tmp_path)


def test_changing_corpus_is_rejected(tmp_path, monkeypatch):
    write_run(tmp_path, 1)
    write_run(tmp_path, 8)
    monkeypatch.setattr("scripts.local.analyze_portfolio_opportunity.file_hash", lambda path: "changed")
    with pytest.raises(ValueError, match="changed during analysis"):
        analyze(tmp_path)


def test_report_uses_the_validated_stream_digest(tmp_path, monkeypatch):
    from scripts.local.analyze_portfolio_opportunity import file_hash

    write_run(tmp_path, 1)
    write_run(tmp_path, 8)
    calls = {}

    def once(path):
        calls[path] = calls.get(path, 0) + 1
        return file_hash(path) if calls[path] == 1 else "different later file"

    monkeypatch.setattr("scripts.local.analyze_portfolio_opportunity.file_hash", once)
    report = analyze(tmp_path)
    assert all(value == 1 for value in calls.values())
    assert all(row["sha256"] == file_hash(Path(row["path"])) for row in report["sources"])


def test_tied_true_values_keep_candidate_order_in_history(tmp_path):
    tied = [3.0, 1.0, 1.0, 1.0, 0.0, 2.0, 1.0, 5.0, 4.0, 1.0]
    write_run(tmp_path, 1, true_y=tied)
    write_run(tmp_path, 8, true_y=tied)
    assert analyze(tmp_path)["coverage"]["records_analyzed"] == 4
