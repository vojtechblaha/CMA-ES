from dataclasses import asdict

import torch

from pfn_cmaes.decision.pfn_model import PFNDecisionConfig, PFNDecisionModel
from pfn_cmaes.stubs.decision_models import PFNBackboneConfig, SetConditionedPFNBackbone


def test_nondefault_backbone_checkpoint_roundtrip(tmp_path):
    cfg = PFNBackboneConfig(
        hidden_dim=32,
        num_heads=4,
        num_context_layers=3,
        num_candidate_layers=1,
        num_action_layers=1,
        ff_multiplier=2,
        dropout=0.0,
        activation="relu",
        use_type_embeddings=False,
    )
    model = SetConditionedPFNBackbone(context_dim=17, candidate_dim=9, config=cfg)
    path = tmp_path / "model.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "context_dim": 17, "candidate_dim": 9, "backbone_config": asdict(cfg)},
        path,
    )
    loaded = PFNDecisionModel(config=PFNDecisionConfig(checkpoint_path=str(path)))
    assert loaded.backbone.config == cfg
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.backbone.state_dict()[key])
