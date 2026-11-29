"""Zero-gradient static weight-space editing (WSP) utilities for ResCSA C0."""

from .build_fwcal_patch import (
    BESPOKE_9_TENSOR_NAMES,
    ROPE_BAND_DIMS,
    apply_ck_rope_band_reshape,
    apply_qk_common_mode_proj,
    apply_wo_nullspace_gain,
    assert_zero_gradient_files,
    audit_zero_gradient_source,
    build_fwcal_patch,
    build_ridge_nullspace_filter,
    get_recipe_config,
)

__all__ = [
    "BESPOKE_9_TENSOR_NAMES",
    "ROPE_BAND_DIMS",
    "apply_ck_rope_band_reshape",
    "apply_qk_common_mode_proj",
    "apply_wo_nullspace_gain",
    "assert_zero_gradient_files",
    "audit_zero_gradient_source",
    "build_fwcal_patch",
    "build_ridge_nullspace_filter",
    "get_recipe_config",
]
