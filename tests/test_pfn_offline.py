from dataclasses import asdict

import numpy as np
import pytest
import torch

from pfn_cmaes.decision.pfn_model import PFNDecisionConfig, PFNDecisionModel
from pfn_cmaes.ranking import MATCHED_CONTROL, RANKING_METRICS
from pfn_cmaes.stubs.decision_models import PFNBackboneConfig, SetConditionedPFNBackbone
from pfn_cmaes.types import GenerationState
from scripts.local.analyze_greedy_baseline import analyze as analyze_greedy
from scripts.local.analyze_pfn_offline import PORTFOLIO, collect, holm, summarize
from tests.test_portfolio_opportunity import save, write_run


def make_run(losses, logits, function):
    losses, logits = np.asarray(losses, dtype=float), np.asarray(logits, dtype=float)
    return {
        "function": function,
        "instance": 1,
        "states": len(losses),
        "losses": dict.fromkeys(RANKING_METRICS, losses),
        "logits": dict.fromkeys(RANKING_METRICS, logits),
    }


def test_oracle_predictions_close_the_gap_and_constant_ones_do_not():
    # gp_matern is best on average, rf is best in every fourth state.
    losses = np.tile([[0.5, 0.5, 0.1, 0.4, 0.5]] * 3 + [[0.5, 0.5, 0.3, 0.1, 0.5]], (3, 1))
    perfect = np.log(losses / (1 - losses))
    constant = np.tile(perfect.mean(axis=0), (len(losses), 1))
    good = summarize([make_run(losses, perfect, f) for f in (1, 2, 3)], bootstrap=200)["summary"]["kendall"]
    assert good["sbs_loss"] == pytest.approx(0.15) and good["oracle_loss"] == pytest.approx(0.1)
    assert good["gap_closed"] == pytest.approx(1)
    assert good["centered_prediction"]["skill"] == pytest.approx(1)
    assert good["departs_from_sbs"] == pytest.approx(0.25)
    assert good["pfn_share"] == pytest.approx(good["oracle_share"])
    flat = summarize([make_run(losses, constant, f) for f in (1, 2, 3)], bootstrap=200)["summary"]["kendall"]
    assert flat["gap_closed"] == pytest.approx(0) and flat["departs_from_sbs"] == 0
    assert flat["vs_sbs"]["wilcoxon_p"] == 1
    assert flat["centered_prediction"]["skill"] <= 0


def test_holm_is_monotone_and_capped():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_batched_outputs_match_deployed_model_and_reject_wrong_fold(tmp_path):
    corpus, models = tmp_path / "corpus", tmp_path / "models"
    models.mkdir()
    for function in (1, 8):
        path, rows = write_run(corpus, function, generations=14)
        for row in rows:
            row.update(incumbent_x=[0.0] * 5, incumbent_y=0.0)
        save(path, rows)
        for metric in RANKING_METRICS:
            torch.manual_seed(function)
            config = PFNBackboneConfig(hidden_dim=16)
            pfn = PFNDecisionConfig(max_history=128, prediction_target="ranking", ranking_metric=metric)
            pfn_config = {k: v for k, v in asdict(pfn).items() if k != "checkpoint_path"}
            checkpoint = {
                "model_state_dict": SetConditionedPFNBackbone(13, 16, config).state_dict(),
                "context_dim": 13,
                "candidate_dim": 16,
                "backbone_config": asdict(config),
                "pfn_config": pfn_config,
                "surrogate_names": list(PORTFOLIO),
                "dimension": 5,
                "held_out_function_id": function,
                "prediction_target": "ranking",
                "ranking_metric": metric,
                "common_evolution_control": MATCHED_CONTROL,
            }
            torch.save(checkpoint, models / f"decision_model_dim5_heldout_f{function}_ranking_{metric}.pt")

    runs = collect(corpus, models)
    assert [run["states"] for run in runs] == [4, 4]
    # The last f8 state, scored alone by the model used online, gives the same distances.
    path = models / "decision_model_dim5_heldout_f8_ranking_kendall.pt"
    deployed = PFNDecisionModel(
        config=PFNDecisionConfig(checkpoint_path=str(path), max_history=128, prediction_target="ranking")
    )
    row = rows[-1]
    state = GenerationState(
        generation_index=row["generation_index"],
        evaluated_history_x=np.asarray(row["history_x"]),
        evaluated_history_y=np.asarray(row["history_y"]),
        candidate_x=np.asarray(row["candidate_x"]),
        incumbent_x=np.zeros(5),
        incumbent_y=0.0,
        optimizer_state=row["optimizer_state"],
        metadata=row["metadata"],
    )
    expected = list(deployed.score(state, list(PORTFOLIO)).metadata["predicted_distances"].values())
    assert 1 / (1 + np.exp(-runs[1]["logits"]["kendall"][-1])) == pytest.approx(expected, abs=1e-5)

    greedy = {(r["function_id"], r["metric"]): r for r in analyze_greedy(corpus)["per_function"]}
    # Every state repeats the same losses, so force a gap by checking only the state guard.
    greedy[(1, "kendall")] = {**greedy[(1, "kendall")], "oracle_loss": 0.5}
    with pytest.raises(ValueError, match="different states"):
        summarize(runs, greedy=greedy, bootstrap=10)

    wrong = models / "decision_model_dim5_heldout_f1_ranking_kendall.pt"
    wrong.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="holds out another function"):
        collect(corpus, models)
