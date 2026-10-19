"""Compatibility exports for the bottom-up tree builder."""

from auht.bottom_up import (
    _find_best_merge_index,
    _get_contrast_score,
    _make_leaf_nodes,
    _merge_pair,
    _validate_build_inputs,
    build_bottom_up_tree,
)

__all__ = ["build_bottom_up_tree"]
