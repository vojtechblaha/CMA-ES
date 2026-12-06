from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BBOBTargets:
    group: int
    is_separable_group: int
    is_multimodal_group: int
    has_weak_global_structure: int
    is_high_conditioning_unimodal_group: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def bbob_noiseless_group(function_id: int) -> int:
    """Official five coarse BBOB landscape groups, encoded as 0..4."""
    fid = int(function_id)
    if 1 <= fid <= 5:
        return 0
    if 6 <= fid <= 9:
        return 1
    if 10 <= fid <= 14:
        return 2
    if 15 <= fid <= 19:
        return 3
    if 20 <= fid <= 24:
        return 4
    raise ValueError(f"No noiseless BBOB coarse-group mapping for f{fid}")


def bbob_noisy_group(function_id: int) -> int:
    """Map legacy ``bbob-noisy`` functions to the coarse group of their source landscape.

    The 30 noisy functions are *not* five consecutive blocks of six.  They are
    three noise variants of a smaller set of source landscapes:
      * f101-103, f107-109: Sphere (bbob f1, group 0),
      * f104-106, f110-112: Rosenbrock (bbob f8/f9, group 1),
      * f113-115: Step Ellipsoid (bbob f7, group 1),
      * f116-118: Ellipsoid (bbob f10, group 2),
      * f119-121: Different Powers (bbob f14, group 2),
      * f122-124: Schaffer F7 (bbob f17/f18, group 3),
      * f125-127: Composite Griewank-Rosenbrock/F8F2 (bbob f19, group 3),
      * f128-130: Gallagher 101 Peaks (bbob f21, group 4).

    A current Noisifier fallback keeps ordinary BBOB IDs 1..24, which are mapped
    directly by :func:`bbob_noiseless_group`.
    """
    fid = int(function_id)
    if 1 <= fid <= 24:
        return bbob_noiseless_group(fid)
    if 101 <= fid <= 103 or 107 <= fid <= 109:
        return 0
    if 104 <= fid <= 106 or 110 <= fid <= 115:
        return 1
    if 116 <= fid <= 121:
        return 2
    if 122 <= fid <= 127:
        return 3
    if 128 <= fid <= 130:
        return 4
    raise ValueError(f"No noisy BBOB coarse-group mapping for f{fid}")


def targets_for_function(function_id: int, dataset: str = "coco-noiseless") -> BBOBTargets:
    group = bbob_noisy_group(function_id) if dataset == "coco-noisy" else bbob_noiseless_group(function_id)
    return BBOBTargets(
        group=group,
        is_separable_group=int(group == 0),
        is_multimodal_group=int(group in {3, 4}),
        has_weak_global_structure=int(group == 4),
        is_high_conditioning_unimodal_group=int(group == 2),
    )
