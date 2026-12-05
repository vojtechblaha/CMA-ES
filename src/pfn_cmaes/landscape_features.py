"""Frozen landscape representations for the retrieval-based TabPFN selector."""

from __future__ import annotations

import hashlib
import importlib
import random
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FEATURE_EXTRACTORS = ("tabpfn_attention", "ela", "deepela_medium_50d_r10")
HISTORY_WINDOW = 100


def new_tabpfn_v3(*, device: str, seed: int, n_estimators: int = 1):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    # Never rely on the library's moving default (currently a later model).
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V3,
        device=device,
        random_state=seed,
        n_estimators=n_estimators,
        fit_mode="low_memory",
        n_preprocessing_jobs=1,
        ignore_pretraining_limits=True,
    )


class LandscapeFeatureExtractor:
    """Extract from exactly the last 100 real evaluations, never from candidates.

    ELA and DeepELA reuse the previous project's implementations. Attention uses
    frozen V3 tokens and a separately trained, leave-one-function-out pooling head.
    """

    def __init__(
        self,
        name: str,
        *,
        project_dir: Path,
        device: str = "cpu",
        seed: int = 42,
        attention_checkpoint: Path | None = None,
    ):
        if name not in FEATURE_EXTRACTORS:
            raise ValueError(f"Unknown feature extractor: {name}")
        self.name, self.device, self.seed = name, device, seed
        self._model = None
        self._ela_compute = None
        self.pool = None
        self.last_tokens = None
        self.attention_dimension = None
        self.attention_held_out_function = None
        self.protocol = {
            "name": name,
            "window": HISTORY_WINDOW,
            "seed": seed,
            "schema": 2,
            "history_order": "true_evaluation_call_order",
        }
        if name == "tabpfn_attention":
            self.protocol.update({"implementation": "v3_tokens_learned_attention_v2", "tabpfn": version("tabpfn")})
            if attention_checkpoint is not None:
                import torch

                from .training.attention_trainer import AttentionPool

                checkpoint = torch.load(attention_checkpoint, map_location=device, weights_only=True)
                if checkpoint["token_protocol"] != self.protocol:
                    raise ValueError("Attention checkpoint token protocol mismatch.")
                self.attention_dimension = checkpoint["dimension"]
                self.attention_held_out_function = checkpoint["held_out_function"]
                self.pool = AttentionPool(**checkpoint["pool_config"]).to(device)
                self.pool.load_state_dict(checkpoint["pool_state_dict"])
                self.pool.eval()
                self.protocol["attention_checkpoint_sha256"] = hashlib.sha256(
                    attention_checkpoint.read_bytes()
                ).hexdigest()
        else:
            source = (Path(project_dir) / "src").resolve()
            if not (source / "landscape_embeddings").is_dir():
                raise FileNotFoundError(f"Landscape project source not found: {source}")
            if str(source) not in sys.path:
                sys.path.insert(0, str(source))
            module_name = "ela" if name == "ela" else "deepela"
            module = importlib.import_module(f"landscape_embeddings.embedders.{module_name}")
            if not Path(module.__file__).resolve().is_relative_to(source):
                raise ValueError("A different landscape_embeddings project is already imported.")
            self.protocol.update(
                {
                    "implementation_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
                    "pflacco": version("pflacco"),
                }
            )
            if name == "ela":
                self._ela_compute = module._compute_feature_payload
            else:
                self._model = module.DeepELAMedium50DR10Embedder(device=device)
                official = importlib.import_module("pflacco.deep_ela")
                official_root = Path(official.__file__).parent
                checkpoint_dir = official_root / "models" / "medium_50d_v1"
                digest = hashlib.sha256()
                for path in sorted(official_root.rglob("*.py")) + sorted(checkpoint_dir.glob("*")):
                    if path.is_file():
                        digest.update(path.relative_to(official_root).as_posix().encode())
                        digest.update(path.read_bytes())
                self.protocol["upstream_sha256"] = digest.hexdigest()

    def extract(self, history_x: np.ndarray, history_y: np.ndarray) -> dict[str, float | None] | None:
        self.last_tokens = None
        if len(history_y) < HISTORY_WINDOW:
            return None
        x = np.asarray(history_x[-HISTORY_WINDOW:], dtype=float)
        y = np.asarray(history_y[-HISTORY_WINDOW:], dtype=float)
        if x.ndim != 2 or y.shape != (HISTORY_WINDOW,) or len(x) != len(y):
            raise ValueError("Malformed landscape history.")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Landscape history must be finite.")
        # Extractor randomness must not perturb pycma's global NumPy RNG.
        np_state, py_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(self.seed)
            random.seed(self.seed)
            if self.name == "ela":
                payload, diagnostics = self._ela_compute(x, y, self.seed, False)
                if not payload:
                    raise RuntimeError(f"ELA produced no features: {diagnostics}")
                return {key: float(value) if np.isfinite(value) else None for key, value in sorted(payload.items())}
            import torch

            devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.seed)
                if self.name == "tabpfn_attention":
                    if self._model is None:
                        self._model = new_tabpfn_v3(device=self.device, seed=self.seed)
                    with torch.inference_mode():
                        self._model.fit(x, y)
                        tokens = np.asarray(self._model.get_embeddings(x, data_source="train"), dtype=float)
                    if tokens.ndim == 3 and tokens.shape[0] == 1:
                        tokens = tokens[0]
                    if tokens.ndim != 2 or tokens.shape[0] != HISTORY_WINDOW:
                        raise RuntimeError(f"Unexpected TabPFNv3 embedding shape: {tokens.shape}")
                    self.last_tokens = tokens.astype(np.float32)
                    if self.pool is None:
                        return None  # Collection saves tokens; no random pooling features.
                    vector = self.encode_tokens(self.last_tokens)
                else:
                    vector = self._model.transform([SimpleNamespace(X=x, y=y)])[0]
            if not np.isfinite(vector).all():
                raise RuntimeError(f"{self.name} returned nonfinite features.")
            return {f"x{i:04d}": float(value) for i, value in enumerate(vector)}
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)

    def encode_tokens(self, tokens: np.ndarray) -> np.ndarray:
        import torch

        if self.pool is None:
            raise ValueError("Train the attention pooling head before feature extraction.")
        with torch.inference_mode():
            return self.pool(torch.as_tensor(tokens, dtype=torch.float32, device=self.device)[None])[0].cpu().numpy()
