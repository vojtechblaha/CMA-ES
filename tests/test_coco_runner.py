from __future__ import annotations

from pfn_cmaes.coco.runner import coco_safe_token


def test_coco_safe_token_sanitizes_and_limits_observer_values() -> None:
    value = "Surrogate-assisted CMA-ES; selection_policy=uniform_random; " * 4

    safe = coco_safe_token(value, max_length=80)

    assert len(safe) == 80
    assert all(character.isalnum() or character in "._-" for character in safe)


def test_coco_safe_token_rejects_empty_values() -> None:
    try:
        coco_safe_token("", max_length=80)
    except ValueError:
        return
    raise AssertionError("Expected an empty COCO observer value to be rejected.")
