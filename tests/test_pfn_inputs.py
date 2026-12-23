from dataclasses import replace

import numpy as np
import pytest
import torch

from pfn_cmaes.decision.pfn_model import PFNDecisionConfig, PFNDecisionModel, PFNStateFeaturizer
from pfn_cmaes.decision.recent_accuracy import RECENT_WINDOWS, RecentLosses
from pfn_cmaes.ranking import MATCHED_CONTROL
from pfn_cmaes.training.decision_model_trainer import DecisionTrainingConfig, train_decision_model
from pfn_cmaes.types import GenerationState
from scripts.local.analyze_greedy_baseline import analyze as analyze_greedy
from scripts.local.analyze_pfn_offline import PORTFOLIO
from scripts.local.analyze_pfn_pilot import SPLITS, VARIANTS, score, summarize
from tests.test_portfolio_opportunity import save, write_run


def make_state(shift=0.0, scale=1.0, y_offset=0.0):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 5)), rng.random(40)
    return GenerationState(
        generation_index=4,
        evaluated_history_x=x * scale + shift,
        evaluated_history_y=y * scale + y_offset,
        candidate_x=rng.normal(size=(10, 5)) * scale + shift,
        incumbent_x=x[np.argmin(y)] * scale + shift,
        incumbent_y=float(y.min() * scale + y_offset),
        optimizer_state={"sigma": 1.0, "dimension": 5, "population_size": 10},
    )


def test_scaled_inputs_ignore_shift_scale_and_objective_offset():
    build = PFNStateFeaturizer(PFNDecisionConfig(scale_inputs=True)).build
    context, targets, candidates, *_ = build(make_state(), list(PORTFOLIO))
    # A converged run: spread 1e-5 around a point, objective offset 1000 (lost in float32).
    small = build(make_state(shift=2.0, scale=1e-5, y_offset=1000.0), list(PORTFOLIO))
    np.testing.assert_allclose(small[0], context, atol=1e-3)
    np.testing.assert_allclose(small[1], targets, atol=1e-3)
    np.testing.assert_allclose(small[2][:, 5:10], candidates[:, 5:10], atol=1e-3)
    assert max(np.abs(a).max() for a in small[:3]) <= 10


def test_recent_losses_use_only_earlier_generations(tmp_path):
    y = np.arange(10)
    # rf is perfect only in generation 12.
    _, rows = write_run(
        tmp_path, 1, generations=14, predictions=lambda g: [y if (i == 3) == (g == 12) else y[::-1] for i in range(5)]
    )
    recent, seen = RecentLosses("f1_i1_d5_s42", PORTFOLIO, "kendall"), []
    for row in rows:
        seen.append(recent.features().reshape(len(RECENT_WINDOWS), 5))
        recent.update(row)
    assert (seen[0] == 0.5).all()
    np.testing.assert_allclose(seen[12][0], [0, 0, 0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(seen[13][0], [1, 1, 1, 0, 1], atol=1e-12)
    assert seen[13][1][3] == pytest.approx(4 / 5)
    with pytest.raises(ValueError, match="consecutive"):
        recent.update(rows[0])
    with pytest.raises(ValueError, match="recent_losses"):
        PFNStateFeaturizer(PFNDecisionConfig(recent_losses=True)).build(make_state(), list(PORTFOLIO))


def test_pilot_trains_scores_and_summarizes_every_variant(tmp_path):
    torch.set_num_threads(1)
    y = np.arange(10)
    everything, folders = tmp_path / "all", {}
    for function in (1, *SPLITS["A"], *SPLITS["B"]):
        split = next((s for s, members in SPLITS.items() if function in members), "train")
        for root in (everything, tmp_path / split):
            # gp_matern is right except in every third generation, where rf is.
            path, rows = write_run(
                root,
                function,
                generations=13,
                predictions=lambda g: [y if i == (2 if g % 3 else 3) else y[::-1] for i in range(5)],
            )
            for row in rows:
                row.update(incumbent_x=[0.0] * 5, incumbent_y=0.0)
            save(path, rows)
    greedy = {(r["function_id"], r["metric"]): r for r in analyze_greedy(everything)["per_function"]}
    for variant in VARIANTS:
        pfn_config = PFNDecisionConfig(
            max_history=128, scale_inputs=variant in ("scaled", "both"), recent_losses=variant in ("recent", "both")
        )
        path = train_decision_model(
            experiment_root=tmp_path / "train",
            target_dimension=5,
            held_out_function_id=3,
            surrogate_names=PORTFOLIO,
            pfn_config=pfn_config,
            training_config=DecisionTrainingConfig(
                prediction_target="ranking",
                common_evolution_control=MATCHED_CONTROL,
                epochs=1,
                hidden_dim=16,
                cache_samples=True,
            ),
        )
        if variant == "scaled":
            wrong = PFNDecisionConfig(checkpoint_path=str(path), prediction_target="ranking")
            with pytest.raises(ValueError, match="scale_inputs"):
                PFNDecisionModel(config=wrong)
            PFNDecisionModel(config=replace(wrong, scale_inputs=True))
        for split in SPLITS:
            folders[(variant, split)] = tmp_path / f"{variant}_{split}.npz"
            score(tmp_path / split, path, split, folders[(variant, split)], "cpu")
    report = summarize(folders, greedy)
    assert set(report) == set(VARIANTS)
    for result in report.values():
        assert result["oracle_loss"] == pytest.approx(0) and result["sbs_loss"] == pytest.approx(1 / 3)
        assert result["gap_closed"] == pytest.approx(1 - result["pfn_loss"] * 3)
        assert len(result["gain_over_sbs_per_function"]) == 10
    broken = {k: {**v, "mean_loss": [0.5] * 5} for k, v in greedy.items()}
    with pytest.raises(ValueError, match="different states"):
        summarize(folders, broken)
