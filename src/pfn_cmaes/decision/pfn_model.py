from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from ..interfaces import DecisionModel
from ..ranking import (
    MATCHED_CONTROL,
    MATCHED_IMPROVEMENT_TARGETS,
    PREDICTION_TARGETS,
    RANKING_METRICS,
    REGRESSION_TARGETS,
)
from ..types import GenerationState, SurrogateDecision


@dataclass(slots=True)
class PFNDecisionConfig:
    checkpoint_path: str | None = None
    device: str = "cpu"
    dtype: str = "float32"

    max_history: int = 256
    normalize_targets: bool = True
    include_ranks: bool = True
    include_recency: bool = True
    include_optimizer_features_in_context: bool = True
    tie_margin: float = 1e-3
    temperature: float = 1.0
    prediction_target: str = "improvement"
    ranking_metric: str = "kendall"
    # Shift- and scale-invariant inputs instead of raw coordinates, objective values and step sizes.
    scale_inputs: bool = False
    # Append lagged surrogate losses, read from state.metadata["recent_losses"].
    recent_losses: bool = False

    def __post_init__(self) -> None:
        if self.prediction_target not in PREDICTION_TARGETS or self.ranking_metric not in RANKING_METRICS:
            raise ValueError("Invalid prediction target or ranking metric.")


class PFNBackboneProtocol(Protocol):
    def __call__(
        self,
        context_x: "torch.Tensor",
        context_y: "torch.Tensor",
        candidate_x: "torch.Tensor",
        action_ids: "torch.Tensor",
        context_mask: "torch.Tensor | None" = None,
        candidate_mask: "torch.Tensor | None" = None,
    ) -> "torch.Tensor": ...


class PFNStateFeaturizer:
    """
    Build set-based PFN inputs:

    - context_x/context_y from evaluated history
    - candidate_x from current candidate set
    - action_ids from surrogate_names ordering
    """

    def __init__(self, config: PFNDecisionConfig) -> None:
        self.config = config

    def build(
        self,
        state: GenerationState,
        surrogate_names: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        x_hist, y_hist = self._extract_history(state)
        cand_x = self._extract_candidates(state)
        optimizer_features = self._extract_optimizer_features(state)
        if self.config.scale_inputs:
            optimizer_features = self._scale_optimizer_features(state, optimizer_features)
        if self.config.recent_losses:
            optimizer_features = np.concatenate([optimizer_features, self._extract_recent_losses(state)])
        if self.config.scale_inputs:
            x_hist, y_hist, cand_x, scaled_candidates = self._scale_geometry(state)

        context_x = self._build_context_features(
            x_hist=x_hist,
            y_hist=y_hist,
            optimizer_features=optimizer_features,
        )
        context_y = self._build_context_targets(
            y_hist=y_hist,
            incumbent_y=0.0 if self.config.scale_inputs else float(state.incumbent_y),
        )
        if self.config.scale_inputs:
            repeated = np.repeat(optimizer_features[None, :], len(cand_x), axis=0)
            candidate_x = np.concatenate([cand_x, scaled_candidates, repeated], axis=1)
        else:
            candidate_x = self._build_candidate_features(
                candidate_x=cand_x,
                incumbent_x=np.asarray(state.incumbent_x, dtype=np.float32),
                optimizer_features=optimizer_features,
            )
        action_ids = np.arange(len(surrogate_names), dtype=np.int64)

        context_x = self._sanitize_array(context_x)
        context_y = self._sanitize_array(context_y)
        candidate_x = self._sanitize_array(candidate_x)

        debug = {
            "history_size": int(len(y_hist)),
            "candidate_count": int(len(cand_x)),
            "context_dim": int(context_x.shape[1]) if context_x.ndim == 2 else 0,
            "candidate_dim": int(candidate_x.shape[1]) if candidate_x.ndim == 2 else 0,
        }
        return context_x, context_y, candidate_x, action_ids, debug

    @staticmethod
    def _sanitize_array(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

    def _extract_history(self, state: GenerationState) -> tuple[np.ndarray, np.ndarray]:
        x_hist = np.asarray(state.evaluated_history_x, dtype=np.float32)
        y_hist = np.asarray(state.evaluated_history_y, dtype=np.float32).reshape(-1)

        if x_hist.ndim != 2:
            raise ValueError(f"Expected evaluated_history_x shape [N, D], got {x_hist.shape}")
        if y_hist.ndim != 1:
            raise ValueError(f"Expected evaluated_history_y shape [N], got {y_hist.shape}")
        if len(x_hist) != len(y_hist):
            raise ValueError("evaluated_history_x and evaluated_history_y must have same length.")

        if len(y_hist) > self.config.max_history:
            x_hist = x_hist[-self.config.max_history :]
            y_hist = y_hist[-self.config.max_history :]

        return self._sanitize_array(x_hist), self._sanitize_array(y_hist)

    def _extract_candidates(self, state: GenerationState) -> np.ndarray:
        cand_x = np.asarray(state.candidate_x, dtype=np.float32)
        if cand_x.ndim != 2:
            raise ValueError(f"Expected candidate_x shape [Q, D], got {cand_x.shape}")

        hist_x = np.asarray(state.evaluated_history_x, dtype=np.float32)
        if hist_x.ndim == 2 and hist_x.shape[0] > 0 and cand_x.shape[1] != hist_x.shape[1]:
            raise ValueError("candidate_x and evaluated_history_x must have same feature dimension.")
        return self._sanitize_array(cand_x)

    def _extract_optimizer_features(self, state: GenerationState) -> np.ndarray:
        optimizer_state = state.optimizer_state or {}
        metadata = state.metadata or {}

        hist_x = np.asarray(state.evaluated_history_x, dtype=np.float32)
        cand_x = np.asarray(state.candidate_x, dtype=np.float32)

        if hist_x.ndim == 2 and hist_x.shape[1] > 0:
            inferred_dim = int(hist_x.shape[1])
        elif cand_x.ndim == 2 and cand_x.shape[1] > 0:
            inferred_dim = int(cand_x.shape[1])
        else:
            inferred_dim = 0

        feats = np.asarray(
            [
                float(state.generation_index),
                float(optimizer_state.get("dimension", metadata.get("dimension", inferred_dim))),
                float(optimizer_state.get("population_size", metadata.get("population_size", len(cand_x)))),
                float(state.incumbent_y) if np.isfinite(float(state.incumbent_y)) else 0.0,
                float(optimizer_state.get("sigma", metadata.get("sigma", 0.0))),
                float(optimizer_state.get("num_true_evals", len(np.asarray(state.evaluated_history_y).reshape(-1)))),
            ],
            dtype=np.float32,
        )
        return self._sanitize_array(feats)

    def _scale_geometry(self, state: GenerationState) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """History and candidates relative to the incumbent in units of the recent search spread.

        Uses float64: late in a run, coordinate and objective differences are below float32 resolution.
        """
        x = np.asarray(state.evaluated_history_x, dtype=np.float64)[-self.config.max_history :]
        y = np.asarray(state.evaluated_history_y, dtype=np.float64).reshape(-1)[-self.config.max_history :]
        candidates = np.asarray(state.candidate_x, dtype=np.float64)
        incumbent = np.asarray(state.incumbent_x, dtype=np.float64)
        if len(y) == 0:
            raise ValueError("scale_inputs needs evaluated history.")
        spread = np.maximum(x.std(axis=0), 1e-12)
        excess = y - y.min()
        positive = excess[excess > 0]
        excess = np.log1p(excess / np.median(positive)) if len(positive) else excess
        return (
            np.clip((x - incumbent) / spread, -10, 10),
            excess,
            candidates / 5.0,  # BBOB search domain is [-5, 5]
            np.clip((candidates - incumbent) / spread, -10, 10),
        )

    def _scale_optimizer_features(self, state: GenerationState, features: np.ndarray) -> np.ndarray:
        """Log scales, and stagnation in place of the raw incumbent value (which identifies the function)."""
        generation, dimension, population, _, sigma, evaluations = features.astype(np.float64)
        # Corpus records store at most 512 points; online runs must use the same window.
        y = np.asarray(state.evaluated_history_y, dtype=np.float64).reshape(-1)[-512:]
        stagnation = (len(y) - 1 - int(np.argmin(y))) / max(population, 1.0) if len(y) else 0.0
        return np.asarray(
            [
                np.log1p(generation) / 5,
                dimension,
                population / 10,
                np.log1p(stagnation) / 5,
                np.log10(max(sigma, 1e-12)) / 5,
                np.log1p(min(evaluations, 512.0)) / 5,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _extract_recent_losses(state: GenerationState) -> np.ndarray:
        values = (state.metadata or {}).get("recent_losses")
        if values is None:
            raise ValueError("recent_losses inputs are enabled but state.metadata has none.")
        return np.asarray(values, dtype=np.float32)

    def _build_context_features(
        self,
        x_hist: np.ndarray,
        y_hist: np.ndarray,
        optimizer_features: np.ndarray,
    ) -> np.ndarray:
        x_dim = x_hist.shape[1] if x_hist.ndim == 2 and x_hist.shape[1] > 0 else 0
        if x_dim == 0:
            x_dim = int(optimizer_features[1]) if len(optimizer_features) > 1 else 0

        extra_dim = 0
        if self.config.include_optimizer_features_in_context:
            extra_dim += len(optimizer_features)
        if self.config.include_ranks:
            extra_dim += 1
        if self.config.include_recency:
            extra_dim += 1

        total_dim = x_dim + extra_dim
        if len(x_hist) == 0:
            return np.zeros((0, total_dim), dtype=np.float32)

        parts: list[np.ndarray] = [x_hist]

        if self.config.include_optimizer_features_in_context:
            repeated_optimizer = np.repeat(optimizer_features[None, :], repeats=len(x_hist), axis=0)
            parts.append(repeated_optimizer)

        if self.config.include_ranks:
            parts.append(self._rank_normalize(y_hist)[:, None])

        if self.config.include_recency:
            parts.append(self._recency_feature(len(y_hist))[:, None])

        return np.concatenate(parts, axis=1).astype(np.float32)

    def _build_context_targets(
        self,
        y_hist: np.ndarray,
        incumbent_y: float,
    ) -> np.ndarray:
        y = y_hist.astype(np.float32).copy()

        if np.isfinite(incumbent_y):
            y = y - float(incumbent_y)

        if self.config.normalize_targets and len(y) > 1:
            mean = float(np.mean(y))
            std = float(np.std(y))
            if std > 1e-12:
                y = (y - mean) / std
            else:
                y = y - mean

        return y[:, None].astype(np.float32)

    def _build_candidate_features(
        self,
        candidate_x: np.ndarray,
        incumbent_x: np.ndarray,
        optimizer_features: np.ndarray,
    ) -> np.ndarray:
        if candidate_x.ndim != 2:
            raise ValueError(f"candidate_x must have shape [Q, D], got {candidate_x.shape}")

        q, d = candidate_x.shape
        extra_dim = d + len(optimizer_features)
        total_dim = d + extra_dim

        if q == 0:
            return np.zeros((0, total_dim), dtype=np.float32)

        if incumbent_x.ndim != 1 or len(incumbent_x) != d:
            incumbent_x = np.zeros(d, dtype=np.float32)

        deltas = candidate_x - incumbent_x[None, :]
        repeated_optimizer = np.repeat(optimizer_features[None, :], repeats=q, axis=0)

        return np.concatenate(
            [
                candidate_x,
                deltas.astype(np.float32),
                repeated_optimizer.astype(np.float32),
            ],
            axis=1,
        ).astype(np.float32)

    @staticmethod
    def _rank_normalize(y: np.ndarray) -> np.ndarray:
        if len(y) <= 1:
            return np.zeros_like(y, dtype=np.float32)
        order = np.argsort(np.argsort(y))
        return (order / (len(y) - 1)).astype(np.float32)

    @staticmethod
    def _recency_feature(n: int) -> np.ndarray:
        if n <= 1:
            return np.ones((n,), dtype=np.float32)
        return np.linspace(0.0, 1.0, num=n, dtype=np.float32)


class PFNDecisionModel(DecisionModel):
    """Set-based PFN surrogate bundle selector."""

    def __init__(
        self,
        backbone: PFNBackboneProtocol | None = None,
        config: PFNDecisionConfig | None = None,
    ) -> None:
        self.config = config or PFNDecisionConfig()
        self.featurizer = PFNStateFeaturizer(self.config)

        if torch is None:
            raise ImportError("PFNDecisionModel requires PyTorch.")

        self.device = torch.device(self.config.device)
        self.dtype = self._resolve_dtype(self.config.dtype)
        self.trained_surrogate_names: list[str] | None = None

        self.backbone = backbone
        if self.backbone is None:
            if self.config.checkpoint_path is None:
                raise ValueError("Either `backbone` or `checkpoint_path` must be provided.")
            self.backbone = self._load_backbone(self.config.checkpoint_path)

        if hasattr(self.backbone, "to"):
            self.backbone = self.backbone.to(self.device)
        if hasattr(self.backbone, "eval"):
            self.backbone.eval()

    @property
    def recent_loss_metric(self) -> str | None:
        """Loss the run must track for `recent_losses` inputs, or None when they are off."""
        return self.config.ranking_metric if self.config.recent_losses else None

    def score(
        self,
        state: GenerationState,
        surrogate_names: list[str],
    ) -> SurrogateDecision:
        if not surrogate_names:
            raise ValueError("surrogate_names must not be empty.")
        if self.trained_surrogate_names and surrogate_names != self.trained_surrogate_names:
            raise ValueError("Runtime surrogate_names do not match checkpoint surrogate_names.")

        context_x_np, context_y_np, candidate_x_np, action_ids_np, debug = self.featurizer.build(
            state=state,
            surrogate_names=surrogate_names,
        )

        context_x = self._to_tensor(context_x_np)[None, :, :]
        context_y = self._to_tensor(context_y_np)[None, :, :]
        candidate_x = self._to_tensor(candidate_x_np)[None, :, :]
        action_ids = torch.as_tensor(action_ids_np[None, :], device=self.device, dtype=torch.long)

        context_mask = None
        if context_x.shape[1] > 0:
            context_mask = torch.ones((1, context_x.shape[1]), device=self.device, dtype=self.dtype)

        candidate_mask = None
        if candidate_x.shape[1] > 0:
            candidate_mask = torch.ones((1, candidate_x.shape[1]), device=self.device, dtype=self.dtype)

        with torch.no_grad():
            scores_t = self.backbone(
                context_x=context_x,
                context_y=context_y,
                candidate_x=candidate_x,
                action_ids=action_ids,
                context_mask=context_mask,
                candidate_mask=candidate_mask,
            )

        scores = scores_t.detach().cpu().numpy().reshape(-1)

        if len(scores) != len(surrogate_names):
            raise ValueError(f"Backbone returned {len(scores)} scores, expected {len(surrogate_names)}.")
        if not np.isfinite(scores).all():
            raise ValueError(f"PFN backbone returned non-finite scores: {scores}")

        if self.config.prediction_target in REGRESSION_TARGETS:
            distances = torch.sigmoid(scores_t).detach().cpu().numpy().reshape(-1)
            predicted = {name: float(d) for name, d in zip(surrogate_names, distances, strict=True)}
            # Raw logits preserve ordering even when sigmoid saturates numerically.
            chosen_idx = int(np.argmin(scores))
            return SurrogateDecision(
                goodness={name: -distance for name, distance in predicted.items()},
                chosen_surrogate_name=surrogate_names[chosen_idx],
                metadata={
                    "model_type": "set_conditioned_pfn_decision_model",
                    "prediction_target": self.config.prediction_target,
                    "ranking_metric": self.config.ranking_metric,
                    "predicted_distances"
                    if self.config.prediction_target == "ranking"
                    else "predicted_utility_losses": predicted,
                    "debug": debug,
                },
            )

        scaled_scores = scores / max(float(self.config.temperature), 1e-8)
        goodness = {name: float(score) for name, score in zip(surrogate_names, scaled_scores, strict=True)}

        score_arr = np.asarray(scaled_scores, dtype=np.float32)
        best_idx = int(np.argmax(score_arr))
        best_score = float(score_arr[best_idx])
        near_best = np.flatnonzero(score_arr >= best_score - float(self.config.tie_margin))
        chosen_idx = int(near_best[0])
        chosen_name = surrogate_names[chosen_idx]

        ordered = sorted(goodness.items(), key=lambda kv: kv[1], reverse=True)
        top1_top2_margin = ordered[0][1] - ordered[1][1] if len(ordered) > 1 else 0.0

        probs = 1.0 / (1.0 + np.exp(-scores))
        binary_accept = {name: int(prob >= 0.5) for name, prob in zip(surrogate_names, probs, strict=True)}

        return SurrogateDecision(
            goodness=goodness,
            chosen_surrogate_name=chosen_name,
            metadata={
                "model_type": "set_conditioned_pfn_decision_model",
                "ordered_goodness": ordered,
                "top1_top2_margin": float(top1_top2_margin),
                "binary_accept": binary_accept,
                "debug": debug,
            },
        )

    def _load_backbone(self, checkpoint_path: str) -> PFNBackboneProtocol:
        checkpoint = torch.load(Path(checkpoint_path), map_location=self.device, weights_only=True)
        self.trained_surrogate_names = list(checkpoint.get("surrogate_names", []))
        saved_inputs = checkpoint.get("pfn_config", {})
        for option in ("scale_inputs", "recent_losses"):
            if bool(saved_inputs.get(option, False)) != getattr(self.config, option):
                raise ValueError(f"Checkpoint {option} does not match PFNDecisionConfig.")
        if checkpoint.get("prediction_target", "improvement") != self.config.prediction_target:
            raise ValueError("Checkpoint prediction target does not match PFNDecisionConfig.")
        if self.config.prediction_target in MATCHED_IMPROVEMENT_TARGETS:
            if checkpoint.get("common_evolution_control") != MATCHED_CONTROL:
                raise ValueError("Checkpoint evolution control does not match the matched protocol.")
            expected_mode = (
                "improvement_mse" if self.config.prediction_target == "improvement_mse" else "multilabel_bce"
            )
            if checkpoint.get("training_mode") != expected_mode:
                raise ValueError("Checkpoint training formulation does not match prediction target.")
        if (
            self.config.prediction_target == "ranking"
            and checkpoint.get("ranking_metric") != self.config.ranking_metric
        ):
            raise ValueError("Checkpoint ranking metric does not match PFNDecisionConfig.")

        if "model" in checkpoint:
            model = checkpoint["model"]
            if hasattr(model, "to"):
                model = model.to(self.device)
            if hasattr(model, "eval"):
                model.eval()
            return model

        if "model_state_dict" in checkpoint:
            from ..stubs.decision_models import PFNBackboneConfig, SetConditionedPFNBackbone

            context_dim = int(checkpoint["context_dim"])
            candidate_dim = int(checkpoint["candidate_dim"])

            raw_backbone_config = checkpoint.get("backbone_config", {})
            if raw_backbone_config is None:
                raw_backbone_config = {}
            if not isinstance(raw_backbone_config, dict):
                raise ValueError("`backbone_config` in checkpoint must be a dict if present.")

            backbone_config = PFNBackboneConfig(
                hidden_dim=int(raw_backbone_config.get("hidden_dim", 256)),
                num_heads=int(raw_backbone_config.get("num_heads", 8)),
                num_context_layers=int(raw_backbone_config.get("num_context_layers", 4)),
                num_candidate_layers=int(raw_backbone_config.get("num_candidate_layers", 2)),
                num_action_layers=int(raw_backbone_config.get("num_action_layers", 2)),
                ff_multiplier=int(raw_backbone_config.get("ff_multiplier", 4)),
                dropout=float(raw_backbone_config.get("dropout", 0.1)),
                activation=str(raw_backbone_config.get("activation", "gelu")),
                use_type_embeddings=bool(raw_backbone_config.get("use_type_embeddings", True)),
                max_action_tokens=int(raw_backbone_config.get("max_action_tokens", 64)),
            )

            model = SetConditionedPFNBackbone(
                context_dim=context_dim,
                candidate_dim=candidate_dim,
                config=backbone_config,
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model = model.to(self.device)
            model.eval()
            return model

        raise ValueError(
            "Checkpoint must contain either `model` or `model_state_dict` + `context_dim` + `candidate_dim`."
        )

    def _to_tensor(self, array: np.ndarray) -> "torch.Tensor":
        return torch.as_tensor(array, device=self.device, dtype=self.dtype)

    @staticmethod
    def _resolve_dtype(dtype_name: str) -> "torch.dtype":
        mapping = {
            "float32": torch.float32,
            "float64": torch.float64,
            "bfloat16": torch.bfloat16,
        }
        if dtype_name not in mapping:
            raise ValueError(f"Unsupported dtype: {dtype_name}")
        return mapping[dtype_name]
