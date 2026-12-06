from __future__ import annotations

from .base import EmbedderConfig, LandscapeEmbedder


# Canonical names deliberately encode whether a method is an exact published extractor
# or an adaptation needed by the common point-set -> one-vector benchmark.
CANONICAL_APPROACHES = (
    "ela",
    "ela_scaled",
    "deepela_large_50d_r10",
    "deepela_large_50d_r1",
    "deepela_medium_50d_r10",
    "tinytla_original",
    "tinytla_2025",
    "doe2vec_cma_adapter",
    "doe2vec_2025_ls32_cma_adapter",
    "point_transformer_2022_supervised",
    "transoptas_2024_adapted",
    "transoptas_2025_features_adapted",
    "neurela_official_mean",
    "neurela_supervised",
    "tabpfn_mean",
    "tabpfn_attention",
    "tabpfn_attention_v2",
)

# Keep old CLI commands working, but never let an alias hide what is actually executed.
LEGACY_ALIASES = {
    "deepela": "deepela_large_50d_r10",
    "tinytla_approx": "tinytla_2025",
    "tinytla_5050": "tinytla_2025",
    "doe2vec_adapted": "doe2vec_cma_adapter",
    "doe2vec_cma_adapted": "doe2vec_cma_adapter",
    "doe2vec_2025": "doe2vec_2025_ls32_cma_adapter",
    "point_transformer": "point_transformer_2022_supervised",
    "fitness_cloud_pct": "point_transformer_2022_supervised",
    "transoptas_like": "transoptas_2024_adapted",
    "transoptas_adapted": "transoptas_2024_adapted",
    "transoptas_2025": "transoptas_2025_features_adapted",
    "neurela_like": "neurela_supervised",
    "neurela_adapted": "neurela_supervised",
    "neurela_official": "neurela_official_mean",
}

APPROACHES = CANONICAL_APPROACHES + tuple(LEGACY_ALIASES)


def canonical_approach_name(name: str) -> str:
    name = name.lower()
    return LEGACY_ALIASES.get(name, name)


def make_embedder(name: str, dimension: int, config: EmbedderConfig) -> LandscapeEmbedder:
    """Construct only the requested embedder.

    Imports are intentionally lazy.  Several embedders require optional and mutually
    incompatible dependency stacks (notably classical pflacco ELA versus TabPFN), and
    torch-backed embedders should not make ``--approach ela`` require PyTorch merely by
    importing this registry.
    """
    name = canonical_approach_name(name)

    if name == "ela":
        from .ela import ClassicalELAEmbedder

        return ClassicalELAEmbedder(seed=config.seed, n_jobs=config.ela_n_jobs, cache_dir=config.ela_cache_dir)
    if name == "ela_scaled":
        from .ela import ScaledClassicalELAEmbedder

        return ScaledClassicalELAEmbedder(seed=config.seed, n_jobs=config.ela_n_jobs, cache_dir=config.ela_cache_dir)
    if name == "deepela_large_50d_r10":
        from .deepela import DeepELALarge50DR10Embedder

        return DeepELALarge50DR10Embedder(device=config.device)
    if name == "deepela_large_50d_r1":
        from .deepela import DeepELALarge50DR1Embedder

        return DeepELALarge50DR1Embedder(device=config.device)
    if name == "deepela_medium_50d_r10":
        from .deepela import DeepELAMedium50DR10Embedder

        return DeepELAMedium50DR10Embedder(device=config.device)
    if name == "tinytla_original":
        from .tinytla import TinyTLAOriginalEmbedder

        return TinyTLAOriginalEmbedder()
    if name == "tinytla_2025":
        from .tinytla import TinyTLA2025Embedder

        return TinyTLA2025Embedder()
    if name == "doe2vec_cma_adapter":
        from .doe2vec import DoE2VecCMAAdapterEmbedder

        return DoE2VecCMAAdapterEmbedder(config)
    if name == "doe2vec_2025_ls32_cma_adapter":
        from .doe2vec import DoE2Vec2025LS32CMAAdapterEmbedder

        return DoE2Vec2025LS32CMAAdapterEmbedder(config)
    if name == "point_transformer_2022_supervised":
        from .set_transformers import PointCloudTransformer2022Embedder

        return PointCloudTransformer2022Embedder(dimension, config)
    if name == "transoptas_2024_adapted":
        from .set_transformers import TransOptAS2024Embedder

        return TransOptAS2024Embedder(dimension, config)
    if name == "transoptas_2025_features_adapted":
        from .set_transformers import TransOptAS2025FeaturesEmbedder

        return TransOptAS2025FeaturesEmbedder(dimension, config)
    if name == "neurela_official_mean":
        from .set_transformers import NeurELAOfficialEmbedder

        return NeurELAOfficialEmbedder(dimension, config)
    if name == "neurela_supervised":
        from .set_transformers import NeurELASupervisedEmbedder

        return NeurELASupervisedEmbedder(dimension, config)
    if name == "tabpfn_mean":
        from .tabpfn import TabPFNMeanEmbedder

        return TabPFNMeanEmbedder(device=config.device)
    if name == "tabpfn_attention":
        from .tabpfn import TabPFNAttentionEmbedder

        return TabPFNAttentionEmbedder(config)
    if name == "tabpfn_attention_v2":
        from .tabpfn_attention_v2 import TabPFNAttentionV2Embedder

        return TabPFNAttentionV2Embedder(config)

    raise KeyError(f"Unknown approach {name!r}. Choices: {', '.join(APPROACHES)}")
