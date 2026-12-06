from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from ..data.dataset import LandscapeSample
from ..data.targets import TargetSpec


PROBE_KINDS = (
    "linear",
    "ridge",
    "mlp",
    "random_forest",
    "extra_trees",
    "rbf_svm",
    "hist_gradient_boosting",
)
CLASSIFICATION_HEADS = PROBE_KINDS
REGRESSION_HEADS = PROBE_KINDS


@dataclass(frozen=True)
class ProbeConfig:
    """Configuration for the common downstream probing heads.

    The representation benchmark deliberately keeps the head family independent from
    the landscape embedder.  Classification and regression can be configured
    separately because the synthetic benchmark contains both task types.

    ``mlp`` is implemented in PyTorch rather than ``sklearn.neural_network`` so it can
    use the *same explicit validation split* as the representation learner.  This
    avoids an otherwise hidden random validation split inside every MLP target.
    """

    classification_kind: str = "linear"
    regression_kind: str = "linear"
    seed: int = 42

    # Shared regularization/capacity controls.
    alpha: float = 1.0
    max_iter: int = 1000
    n_jobs: int = -1
    device: str = "cpu"

    # MLP.
    hidden_layers: tuple[int, ...] = (128, 64)
    mlp_activation: str = "gelu"
    mlp_dropout: float = 0.1
    mlp_learning_rate: float = 1e-3
    mlp_weight_decay: float = 1e-4
    mlp_batch_size: int = 64
    mlp_patience: int = 30
    mlp_min_delta: float = 1e-5

    # Trees.
    n_estimators: int = 500
    tree_max_depth: int | None = None
    tree_min_samples_leaf: int = 1
    tree_max_features: str | float | int | None = "default"

    # RBF SVM.
    c: float = 1.0
    gamma: str | float = "scale"

    # Histogram gradient boosting.
    hgb_learning_rate: float = 0.05
    hgb_max_leaf_nodes: int = 31
    hgb_l2_regularization: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProbePredictions:
    values: dict[str, np.ndarray]


class _SafeStandardScaler(BaseEstimator, TransformerMixin):
    """Numerically safe train-fitted standardization for pathological embeddings.

    Some high-dimensional representations (notably TinyTLA persistence images) can
    contain nearly-constant columns. A vanilla StandardScaler can then divide by an
    extremely small non-zero scale and produce values that overflow float32 in
    downstream estimators. This transformer keeps the usual train-only mean/scale
    semantics, but floors the effective scale and clips only pathological standardized
    magnitudes.
    """

    def __init__(self, relative_scale_floor: float = 1e-12, max_abs_output: float = 1e6):
        self.relative_scale_floor = float(relative_scale_floor)
        self.max_abs_output = float(max_abs_output)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        base = StandardScaler().fit(X)
        self.mean_ = np.asarray(base.mean_, dtype=np.float64)
        raw_scale = np.asarray(base.scale_, dtype=np.float64)
        reference = np.maximum(1.0, np.abs(self.mean_))
        floor = self.relative_scale_floor * reference
        self.scale_ = np.maximum(raw_scale, floor)
        self.n_features_in_ = int(X.shape[1])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            out = (X - self.mean_) / self.scale_
        out = np.nan_to_num(
            out,
            nan=0.0,
            posinf=self.max_abs_output,
            neginf=-self.max_abs_output,
        )
        return np.clip(out, -self.max_abs_output, self.max_abs_output)


class _TorchMLP:
    """Small validation-driven PyTorch MLP used only as the downstream probe."""

    def __init__(self, task: str, n_classes: int | None, cfg: ProbeConfig):
        self.task = task
        self.n_classes = n_classes
        self.cfg = cfg
        self.x_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.x_scaler = _SafeStandardScaler()
        self.model = None
        self.classes_: np.ndarray | None = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.best_epoch_: int | None = None
        self.best_val_loss_: float | None = None

    @staticmethod
    def _activation(name: str):
        import torch.nn as nn

        key = name.lower()
        if key == "relu":
            return nn.ReLU
        if key == "gelu":
            return nn.GELU
        if key == "tanh":
            return nn.Tanh
        if key in {"silu", "swish"}:
            return nn.SiLU
        raise ValueError("--probe-mlp-activation must be one of relu, gelu, tanh, silu")

    def _prep_x_fit(self, X: np.ndarray) -> np.ndarray:
        Xi = self.x_imputer.fit_transform(np.asarray(X, dtype=np.float64))
        return self.x_scaler.fit_transform(Xi).astype(np.float32)

    def _prep_x(self, X: np.ndarray) -> np.ndarray:
        Xi = self.x_imputer.transform(np.asarray(X, dtype=np.float64))
        return self.x_scaler.transform(Xi).astype(np.float32)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "_TorchMLP":
        import copy
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        Xn = self._prep_x_fit(X)
        Xvn = self._prep_x(X_val) if X_val is not None and len(X_val) else None

        classification = self.task in {"binary", "multiclass"}
        if classification:
            classes = np.unique(np.asarray(y, dtype=int))
            self.classes_ = classes.astype(int)
            class_to_idx = {int(c): i for i, c in enumerate(self.classes_)}
            yn = np.asarray([class_to_idx[int(v)] for v in y], dtype=np.int64)
            yvn = None
            if y_val is not None and Xvn is not None:
                # Validation may contain a class absent from train only in pathological
                # tiny splits. Such samples cannot be scored by the trained classifier;
                # filter them from early-stopping loss while preserving them for final
                # benchmark evaluation through the common class remapping.
                mask = np.asarray([int(v) in class_to_idx for v in y_val], dtype=bool)
                if np.any(mask):
                    Xvn = Xvn[mask]
                    yvn = np.asarray([class_to_idx[int(v)] for v in np.asarray(y_val)[mask]], dtype=np.int64)
                else:
                    Xvn = None
            out_dim = len(self.classes_)
        else:
            yf = np.asarray(y, dtype=np.float64)
            self.y_mean_ = float(np.mean(yf))
            self.y_std_ = float(np.std(yf))
            if self.y_std_ < 1e-12:
                self.y_std_ = 1.0
            yn = ((yf - self.y_mean_) / self.y_std_).astype(np.float32)
            yvn = None
            if y_val is not None and Xvn is not None:
                yvn = ((np.asarray(y_val, dtype=np.float64) - self.y_mean_) / self.y_std_).astype(np.float32)
            out_dim = 1

        act = self._activation(self.cfg.mlp_activation)
        layers: list[nn.Module] = []
        in_dim = int(Xn.shape[1])
        for width in self.cfg.hidden_layers:
            if int(width) <= 0:
                raise ValueError("All --probe-hidden-layers widths must be positive")
            layers.extend([nn.Linear(in_dim, int(width)), act()])
            if self.cfg.mlp_dropout > 0:
                layers.append(nn.Dropout(float(self.cfg.mlp_dropout)))
            in_dim = int(width)
        layers.append(nn.Linear(in_dim, out_dim))
        device = torch.device(self.cfg.device)
        self.model = nn.Sequential(*layers).to(device)

        x_t = torch.from_numpy(Xn)
        if classification:
            y_t = torch.from_numpy(yn)
            # Balanced CE weighting mirrors class_weight='balanced' used by the linear
            # and tree classifiers and is important for sparse BBOB property labels.
            counts = np.bincount(yn, minlength=out_dim).astype(np.float64)
            weights = len(yn) / np.maximum(counts * out_dim, 1.0)
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
        else:
            y_t = torch.from_numpy(yn[:, None])
            criterion = nn.MSELoss()

        loader = DataLoader(
            TensorDataset(x_t, y_t),
            batch_size=max(1, min(int(self.cfg.mlp_batch_size), len(x_t))),
            shuffle=True,
            generator=torch.Generator().manual_seed(self.cfg.seed),
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.cfg.mlp_learning_rate),
            weight_decay=float(self.cfg.mlp_weight_decay),
        )

        xv_t = torch.from_numpy(Xvn).to(device) if Xvn is not None and len(Xvn) else None
        if xv_t is not None:
            if classification:
                yv_t = torch.from_numpy(yvn).to(device)
            else:
                yv_t = torch.from_numpy(yvn[:, None]).to(device)
        else:
            yv_t = None

        best_state = copy.deepcopy(self.model.state_dict())
        best_loss = np.inf
        best_epoch = 0
        stale = 0
        max_epochs = max(1, int(self.cfg.max_iter))
        patience = max(1, int(self.cfg.mlp_patience))

        for epoch in range(max_epochs):
            self.model.train()
            train_loss_sum = 0.0
            train_n = 0
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                xb = xb.to(device)
                yb = yb.to(device)
                pred = self.model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.detach()) * len(xb)
                train_n += len(xb)

            self.model.eval()
            with torch.no_grad():
                if xv_t is not None and yv_t is not None and len(xv_t):
                    monitor = float(criterion(self.model(xv_t), yv_t).detach())
                else:
                    monitor = train_loss_sum / max(train_n, 1)

            if monitor < best_loss - float(self.cfg.mlp_min_delta):
                best_loss = monitor
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        self.model.load_state_dict(best_state)
        self.best_epoch_ = int(best_epoch)
        self.best_val_loss_ = float(best_loss)
        self.model.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.task not in {"binary", "multiclass"}:
            raise AttributeError("predict_proba is only defined for classification")
        import torch

        assert self.model is not None
        device = next(self.model.parameters()).device
        Xn = torch.from_numpy(self._prep_x(X)).to(device)
        with torch.no_grad():
            logits = self.model(Xn)
            return torch.softmax(logits, dim=-1).cpu().numpy().astype(float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        assert self.model is not None
        device = next(self.model.parameters()).device
        Xn = torch.from_numpy(self._prep_x(X)).to(device)
        with torch.no_grad():
            out = self.model(Xn).cpu().numpy()
        if self.task in {"binary", "multiclass"}:
            assert self.classes_ is not None
            return self.classes_[np.argmax(out, axis=1)]
        return (out[:, 0] * self.y_std_ + self.y_mean_).astype(float)


class LandscapePropertyProbe:
    """Fit one independent downstream property head per target.

    Fairness guarantees:
      * every representation sees the same train/validation/test samples;
      * feature imputation/scaling is fitted on train only;
      * all regression targets are standardized from train only and transformed back
        for metrics (important for SVM/boosting/regularized heads);
      * the MLP uses the explicit benchmark validation split for early stopping.
    """

    def __init__(
        self,
        target_specs: tuple[TargetSpec, ...],
        kind: str | None = None,
        seed: int = 42,
        config: ProbeConfig | None = None,
        classification_kind: str | None = None,
        regression_kind: str | None = None,
    ):
        if config is None:
            shared = kind or "linear"
            config = ProbeConfig(
                classification_kind=classification_kind or shared,
                regression_kind=regression_kind or shared,
                seed=seed,
            )
        for family, probe_kind in (
            ("classification", config.classification_kind),
            ("regression", config.regression_kind),
        ):
            if probe_kind not in PROBE_KINDS:
                raise ValueError(f"Unknown {family} head {probe_kind!r}. Choices: {', '.join(PROBE_KINDS)}")
        self.config = config
        self.seed = config.seed
        self.target_specs = target_specs
        self.models: dict[str, Any] = {}
        self.constants: dict[str, float | int] = {}
        self.regression_normalization: dict[str, tuple[float, float]] = {}
        self.training_info: dict[str, dict[str, Any]] = {}

    def _kind_for(self, spec: TargetSpec) -> str:
        return self.config.classification_kind if spec.task in {"binary", "multiclass"} else self.config.regression_kind

    def _sklearn_estimator(self, spec: TargetSpec):
        cfg = self.config
        classification = spec.task in {"binary", "multiclass"}
        kind = self._kind_for(spec)

        if kind == "linear":
            if classification:
                return LogisticRegression(
                    max_iter=cfg.max_iter, class_weight="balanced", random_state=cfg.seed,
                    C=1e6, solver="lbfgs",
                ), True
            return LinearRegression(n_jobs=cfg.n_jobs), True

        if kind == "ridge":
            alpha = max(float(cfg.alpha), 1e-12)
            if classification:
                return LogisticRegression(
                    max_iter=cfg.max_iter, class_weight="balanced", random_state=cfg.seed,
                    C=1.0 / alpha, solver="lbfgs",
                ), True
            return Ridge(alpha=alpha), True

        if kind == "random_forest":
            max_features = ("sqrt" if classification else 1.0) if cfg.tree_max_features == "default" else cfg.tree_max_features
            common = dict(
                n_estimators=cfg.n_estimators,
                max_depth=cfg.tree_max_depth,
                min_samples_leaf=cfg.tree_min_samples_leaf,
                max_features=max_features,
                random_state=cfg.seed,
                n_jobs=cfg.n_jobs,
            )
            if classification:
                return RandomForestClassifier(class_weight="balanced_subsample", **common), False
            return RandomForestRegressor(**common), False

        if kind == "extra_trees":
            max_features = ("sqrt" if classification else 1.0) if cfg.tree_max_features == "default" else cfg.tree_max_features
            common = dict(
                n_estimators=cfg.n_estimators,
                max_depth=cfg.tree_max_depth,
                min_samples_leaf=cfg.tree_min_samples_leaf,
                max_features=max_features,
                random_state=cfg.seed,
                n_jobs=cfg.n_jobs,
            )
            if classification:
                return ExtraTreesClassifier(class_weight="balanced", **common), False
            return ExtraTreesRegressor(**common), False

        if kind == "rbf_svm":
            if classification:
                return SVC(
                    C=cfg.c, gamma=cfg.gamma, kernel="rbf", probability=True,
                    class_weight="balanced", random_state=cfg.seed,
                ), True
            return SVR(C=cfg.c, gamma=cfg.gamma, kernel="rbf"), True

        if kind == "hist_gradient_boosting":
            common = dict(
                learning_rate=cfg.hgb_learning_rate,
                max_iter=min(cfg.max_iter, 1000),
                max_leaf_nodes=cfg.hgb_max_leaf_nodes,
                l2_regularization=cfg.hgb_l2_regularization,
                early_stopping=False,  # external split is reserved for evaluation consistency
                random_state=cfg.seed,
            )
            if classification:
                return HistGradientBoostingClassifier(**common), False
            return HistGradientBoostingRegressor(**common), False

        if kind == "mlp":
            raise AssertionError("MLP uses _TorchMLP")
        raise AssertionError(kind)

    def _make_sklearn_model(self, spec: TargetSpec) -> Pipeline:
        est, needs_scaling = self._sklearn_estimator(spec)
        steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        if needs_scaling:
            steps.append(("scale", _SafeStandardScaler()))
        steps.append(("est", est))
        return Pipeline(steps)

    def fit(
        self,
        embeddings: np.ndarray,
        samples: list[LandscapeSample],
        val_embeddings: np.ndarray | None = None,
        val_samples: list[LandscapeSample] | None = None,
    ) -> "LandscapePropertyProbe":
        if len(embeddings) != len(samples):
            raise ValueError("embeddings and samples must have equal length")
        if val_embeddings is not None and val_samples is not None and len(val_embeddings) != len(val_samples):
            raise ValueError("val_embeddings and val_samples must have equal length")

        for spec in self.target_specs:
            y = np.asarray([s.targets[spec.name] for s in samples])
            y_val = None if not val_samples else np.asarray([s.targets[spec.name] for s in val_samples])

            if spec.task in {"binary", "multiclass"} and len(np.unique(y)) < 2:
                self.constants[spec.name] = int(y[0])
                self.training_info[spec.name] = {"constant": True, "value": int(y[0])}
                continue
            if spec.task == "regression" and float(np.std(y.astype(float))) < 1e-12:
                self.constants[spec.name] = float(y[0])
                self.training_info[spec.name] = {"constant": True, "value": float(y[0])}
                continue

            kind = self._kind_for(spec)
            if kind == "mlp":
                model = _TorchMLP(spec.task, spec.n_classes, self.config)
                model.fit(embeddings, y, val_embeddings, y_val)
                self.models[spec.name] = model
                self.training_info[spec.name] = {
                    "constant": False,
                    "kind": "mlp",
                    "best_epoch": model.best_epoch_,
                    "best_validation_loss": model.best_val_loss_,
                }
                continue

            model = self._make_sklearn_model(spec)
            if spec.task == "regression":
                yf = y.astype(float)
                mu, sd = float(np.mean(yf)), float(np.std(yf))
                if sd < 1e-12:
                    sd = 1.0
                self.regression_normalization[spec.name] = (mu, sd)
                y_fit = (yf - mu) / sd
            else:
                y_fit = y
            model.fit(embeddings, y_fit)
            self.models[spec.name] = model
            self.training_info[spec.name] = {"constant": False, "kind": kind}
        return self

    def predict(self, embeddings: np.ndarray) -> ProbePredictions:
        values: dict[str, np.ndarray] = {}
        n = embeddings.shape[0]
        for spec in self.target_specs:
            if spec.name in self.constants:
                c = self.constants[spec.name]
                if spec.task in {"binary", "multiclass"}:
                    probs = np.zeros((n, int(spec.n_classes or 2)), dtype=float)
                    probs[:, int(c)] = 1.0
                    values[spec.name] = probs
                else:
                    values[spec.name] = np.full(n, float(c), dtype=float)
                continue

            model = self.models[spec.name]
            if spec.task in {"binary", "multiclass"}:
                raw = np.asarray(model.predict_proba(embeddings), dtype=float)
                classes = np.asarray(model.classes_ if isinstance(model, _TorchMLP) else model.named_steps["est"].classes_, dtype=int)
                probs = np.zeros((n, int(spec.n_classes or 2)), dtype=float)
                probs[:, classes] = raw
                # Some estimators return float32 probabilities whose row sums differ
                # from one by a few ulps; after remapping into the full declared class
                # space normalize explicitly for stable log-loss/ROC metrics.
                row_sum = probs.sum(axis=1, keepdims=True)
                probs = np.divide(probs, row_sum, out=np.full_like(probs, 1.0 / probs.shape[1]), where=row_sum > 0)
                values[spec.name] = probs
            else:
                pred = np.asarray(model.predict(embeddings), dtype=float)
                if not isinstance(model, _TorchMLP):
                    mu, sd = self.regression_normalization[spec.name]
                    pred = pred * sd + mu
                values[spec.name] = pred
        return ProbePredictions(values=values)
