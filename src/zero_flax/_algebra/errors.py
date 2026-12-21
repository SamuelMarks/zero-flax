"""Re-export of the closed `ZeroFlaxDomainError` ADT and boundary projectors for `zero_flax._algebra`."""

from __future__ import annotations

from ml_switcheroo_types import format_ir_domain_error

from zero_flax._errors import (
    ZERO_FLAX_ERROR_EQ,
    ZERO_FLAX_ERROR_PRETTY,
    ActivationResolutionDomainFault,
    BatchExtractionDomainFault,
    BatchZeroFlaxFault,
    CompilerUpstreamDomainFault,
    DTypeResolutionDomainFault,
    EinsumEquationDomainFault,
    FilterPartitionDomainFault,
    HyperparameterDomainFault,
    IrUpstreamDomainFault,
    PaddingModeDomainFault,
    RngStreamLookupDomainFault,
    ShapeDimensionDomainFault,
    StateKeyDomainFault,
    TransformTargetDomainFault,
    ZeroFlaxDomainError,
    fold_zero_flax_error,
    format_zero_flax_error,
    raise_flax_boundary,
    raise_flax_domain_error,
    raise_flax_validation_boundary,
    to_flax_exception,
)

__all__ = [
    "ActivationResolutionDomainFault",
    "BatchExtractionDomainFault",
    "BatchZeroFlaxFault",
    "CompilerUpstreamDomainFault",
    "DTypeResolutionDomainFault",
    "EinsumEquationDomainFault",
    "FilterPartitionDomainFault",
    "HyperparameterDomainFault",
    "IrUpstreamDomainFault",
    "PaddingModeDomainFault",
    "RngStreamLookupDomainFault",
    "ShapeDimensionDomainFault",
    "StateKeyDomainFault",
    "TransformTargetDomainFault",
    "ZERO_FLAX_ERROR_EQ",
    "ZERO_FLAX_ERROR_PRETTY",
    "ZeroFlaxDomainError",
    "fold_zero_flax_error",
    "format_ir_domain_error",
    "format_zero_flax_error",
    "raise_flax_boundary",
    "raise_flax_domain_error",
    "raise_flax_validation_boundary",
    "to_flax_exception",
]
