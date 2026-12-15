import json
from dataclasses import replace

import numpy as np
import pytest

from examples.run_coco_experiment import build_bootstrap_state, maybe_train_decision_model, parse_args
from pfn_cmaes.decision.precomputed_context import build_context_bank
from pfn_cmaes.decision.tabpfn_model import LandscapeContextBank, TabPFNV3DecisionModel
from pfn_cmaes.landscape_features import HISTORY_WINDOW, LandscapeFeatureExtractor
from pfn_cmaes.ranking import RANKING_METRICS

PROTOCOL = {"name": "ela", "window": 100, "schema": 1}
EC = {"class": "EvaluateTopFraction", "kwargs": {"fraction": 0.5}}


def write_rows(root, count=12):
    folder = root / "f1_i1_d2_s42"
    folder.mkdir()
    with (folder / "dataset.jsonl").open("w") as stream:
        for i in range(count):
            row = {
                "run_id": "f1",
                "function_id": 1,
                "dimension": 2,
                "generation_index": i,
                "prediction_target": "ranking",
                "true_ranks": [1, 2, 3],
                "surrogate_ranks": {"a": [1, 2, 3], "b": [3, 2, 1]},
                "metadata": {"feature_protocol": PROTOCOL, "common_evolution_control": EC},
                "landscape_features": {"x": float(i), "missing": None},
            }
            stream.write(json.dumps(row) + "\n")
        # Poisoned held-out row must not affect the schema, mean, labels or protocol validation.
        row.update(function_id=2, landscape_features={"leaked": 1e30}, metadata={}, true_ranks=None)
        stream.write(json.dumps(row) + "\n")


def bank(root, context_size=1000):
    return LandscapeContextBank(
        root,
        dimension=2,
        excluded_function=2,
        surrogate_names=["a", "b"],
        feature_protocol=PROTOCOL,
        common_evolution_control=EC,
        ranking_metric="kendall",
        context_size=context_size,
    )


def test_retrieval_excludes_function_before_statistics_and_caps_context(tmp_path):
    write_rows(tmp_path, 1010)
    context = bank(tmp_path)
    assert context.feature_names == ["x"]
    assert context.mean[0] == pytest.approx(504.5)
    x, y, query, indices, distances = context.nearest({"x": 1009})
    assert x.shape == (1000, 1) and y.shape == (1000, 2)
    assert indices[0] == 1009 and indices[-1] == 10
    assert np.all(distances[:-1] <= distances[1:])
    assert all(context.ids[i]["function_id"] != 2 for i in indices)
    assert query.shape == (1, 1)


def test_context_uses_all_dimensions_but_never_heldout_function(tmp_path):
    write_rows(tmp_path, 3)
    source = tmp_path / "f1_i1_d2_s42" / "dataset.jsonl"
    row = json.loads(source.read_text().splitlines()[0])
    row.update(dimension=5, run_id="f1_d5", landscape_features={"x": 1.1})
    directory = tmp_path / "f1_i1_d5_s42"
    directory.mkdir()
    (directory / "dataset.jsonl").write_text(json.dumps(row) + "\n")
    # The exclusion is by function, across all dimensions/instances/seeds.
    row.update(function_id=2, dimension=10, landscape_features={"leaked": 1e30}, metadata={})
    with source.open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    context = bank(tmp_path)
    assert len(context.x) == 4
    _, _, _, indices, _ = context.nearest({"x": 1.1})
    assert context.ids[indices[0]]["dimension"] == 5
    assert {item["function_id"] for item in context.ids} == {1}
    assert context.feature_names == ["x"]


def test_in_context_regression_uses_same_neighbors_and_selects_minimum(tmp_path):
    write_rows(tmp_path, 12)
    context = bank(tmp_path)
    calls = []

    class Regressor:
        def fit(self, x, y):
            calls.append((x.copy(), y.copy()))

        def predict(self, x):
            return [0.8 if len(calls) == 1 else 0.2]

    model = TabPFNV3DecisionModel(context, regressor_factory=Regressor)
    state = replace(build_bootstrap_state(2, 6, 42), metadata={"landscape_features": {"x": 8.0}})
    result = model.score(state, ["a", "b"])
    assert result.chosen_surrogate_name == "b"
    assert result.metadata["context_count"] == 12
    np.testing.assert_array_equal(calls[0][0], calls[1][0])
    np.testing.assert_array_equal(calls[0][1], 0.0)
    np.testing.assert_array_equal(calls[1][1], 1.0)
    with pytest.raises(ValueError, match="order"):
        model.score(state, ["b", "a"])
    with pytest.raises(ValueError, match="100"):
        model.score(replace(state, metadata={}), ["a", "b"])


def test_feature_window_and_numpy_rng_preserved():
    extractor = object.__new__(LandscapeFeatureExtractor)
    extractor.name, extractor.seed = "ela", 42
    seen = []

    def compute(x, y, seed, scale):
        seen.append((x.copy(), y.copy()))
        np.random.normal(size=4)
        return {"a": 1.0, "b": np.nan}, {}

    extractor._ela_compute = compute
    x = np.arange(280).reshape(140, 2)
    y = np.arange(140)
    assert extractor.extract(x[:99], y[:99]) is None
    np.random.seed(7)
    expected = np.random.random(5)
    np.random.seed(7)
    assert extractor.extract(x, y) == {"a": 1.0, "b": None}
    np.testing.assert_array_equal(np.random.random(5), expected)
    np.testing.assert_array_equal(seen[0][0], x[-HISTORY_WINDOW:])
    np.testing.assert_array_equal(seen[0][1], y[-HISTORY_WINDOW:])


def test_foundation_training_is_noop_without_dependencies(tmp_path, capsys):
    args = parse_args(
        [
            "--experiment_name",
            "test",
            "--output_dir",
            str(tmp_path),
            "--prediction_target",
            "ranking",
            "--model_type",
            "tabpfn_v3",
            "--train_decision_model",
        ]
    )
    maybe_train_decision_model(args)
    assert "No offline training" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_empty_context_and_mismatched_protocol_fail(tmp_path):
    with pytest.raises(ValueError, match="No eligible"):
        bank(tmp_path)
    write_rows(tmp_path)
    with pytest.raises(ValueError, match="protocol mismatch"):
        LandscapeContextBank(
            tmp_path,
            dimension=2,
            excluded_function=2,
            surrogate_names=["a", "b"],
            feature_protocol={**PROTOCOL, "window": 99},
            common_evolution_control=EC,
            ranking_metric="kendall",
        )


def test_precomputed_bank_preserves_fold_statistics_and_labels(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    write_rows(source, 5)
    path = source / "f1_i1_d2_s42/dataset.jsonl"
    lines = path.read_text().splitlines()[:-1]
    heldout = json.loads(lines[0])
    heldout.update(function_id=2, dimension=5, run_id="heldout", landscape_features={"leak": 1e30})
    path.write_text("\n".join([lines[0], "", *lines[1:], json.dumps(heldout)]) + "\n")
    destination = tmp_path / "bank.npz"
    build_context_bank(source, destination)
    cases = [
        dict(
            dimension=5,
            excluded_function=2,
            surrogate_names=["b", "a"],
            feature_protocol=PROTOCOL,
            common_evolution_control=EC,
            ranking_metric=metric,
            context_size=3,
        )
        for metric in RANKING_METRICS
    ]
    expected = [LandscapeContextBank(source, **options) for options in cases]
    monkeypatch.setattr(
        "pfn_cmaes.decision.tabpfn_model.ranking_distance",
        lambda *args: pytest.fail("Precomputed loading must never recompute a ranking label"),
    )
    for raw, options in zip(expected, cases, strict=True):
        precomputed = LandscapeContextBank(tmp_path / "missing_source", precomputed=destination, **options)
        assert precomputed.ids == raw.ids
        assert precomputed.feature_names == ["x"]
        for a, b in zip(precomputed.nearest({"x": 1.5}), raw.nearest({"x": 1.5}), strict=True):
            np.testing.assert_array_equal(a, b)

    with pytest.raises(ValueError, match="Feature protocol mismatch"):
        LandscapeContextBank(source, precomputed=destination, **(cases[0] | {"feature_protocol": {"name": "other"}}))
    with pytest.raises(FileExistsError):
        build_context_bank(source, destination)


def test_precomputed_bank_refuses_appended_duplicate_records(tmp_path):
    write_rows(tmp_path, 3)
    path = tmp_path / "f1_i1_d2_s42/dataset.jsonl"
    first = path.read_text().splitlines()[0]
    path.write_text(first + "\n" + first + "\n")
    target = tmp_path / "bank.npz"
    with pytest.raises(ValueError, match="Duplicate context identity"):
        build_context_bank(tmp_path, target)
    assert not target.exists()
