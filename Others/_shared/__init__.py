"""Shared data/protocol layer for the external SR baseline reproduction."""

from .protocol import (  # noqa: F401
    CLINICAL_PROFILE,
    CURRICULUM,
    DATA_ROOT,
    EVAL_LEVEL,
    METADATA_CSV,
    SPLIT_CSV,
    WORK1_ROOT,
    build_degrader,
    load_nifti_dhw,
)

__all__ = [
    "CLINICAL_PROFILE",
    "CURRICULUM",
    "DATA_ROOT",
    "EVAL_LEVEL",
    "METADATA_CSV",
    "SPLIT_CSV",
    "WORK1_ROOT",
    "build_degrader",
    "load_nifti_dhw",
]
