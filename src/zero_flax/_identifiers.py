"""Validated NewType domain identifiers and total smart constructors for zero-flax.

This module defines strongly typed `NewType` wrappers (`PositiveFeatureDim`,
`PositiveGroupCount`, `PositiveStepCount`, `UnitDropoutRate`, `CanonicalAxisIndex`,
`ValidatedTensorShape`, `EinsumEquation`, `RngCollectionName`) constructed via
pure smart constructors returning `Result[ZeroFlaxDomainError, T]` or applicative
`Validation[NonEmpty[ZeroFlaxDomainError], T]`, explicitly rejecting `bool`
values masquerading as `int` or `float`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_ir import (
    Err,
    Invalid,
    MeshAxisName,
    NodeId,
    NonEmpty,
    Ok,
    OpName,
    Result,
    SsaValueName,
    Valid,
    Validation,
    is_non_bool_int,
    normalize_axis,
)

from zero_flax._errors import (
    EinsumEquationDomainFault,
    HyperparameterDomainFault,
    RngStreamLookupDomainFault,
    ShapeDimensionDomainFault,
    ZeroFlaxDomainError,
)

PositiveFeatureDim = NewType("PositiveFeatureDim", int)
PositiveGroupCount = NewType("PositiveGroupCount", int)
PositiveStepCount = NewType("PositiveStepCount", int)
UnitDropoutRate = NewType("UnitDropoutRate", float)
CanonicalAxisIndex = NewType("CanonicalAxisIndex", int)
ValidatedTensorShape = NewType("ValidatedTensorShape", tuple[int, ...])
EinsumEquation = NewType("EinsumEquation", str)
RngCollectionName = NewType("RngCollectionName", str)


def validate_positive_feature_dim(
    dim: int,
    layer_name: str,
    param_name: str = "features",
) -> Result[ZeroFlaxDomainError, PositiveFeatureDim]:
    """Validate that ``dim`` is a non-boolean positive integer feature count.

    Args:
        dim: Candidate integer feature dimension.
        layer_name: Name of the NNX layer requesting validation.
        param_name: Parameter name for diagnostic messages.

    Returns:
        ``Ok(PositiveFeatureDim)`` when ``dim >= 1``, or ``Err(HyperparameterDomainFault)``.
    """
    if not is_non_bool_int(dim) or dim <= 0:
        return Err(
            HyperparameterDomainFault(
                layer_name=layer_name,
                param_name=param_name,
                actual_repr=repr(dim),
                constraint=">= 1",
                detail=f"{param_name} must be a positive integer, got {dim!r}.",
            )
        )
    return Ok(PositiveFeatureDim(int(dim)))


def validate_group_divisibility(
    channels: int,
    groups: int,
    layer_name: str,
    group_label: str = "num_groups",
    custom_detail: str | None = None,
) -> Result[ZeroFlaxDomainError, PositiveGroupCount]:
    """Validate that ``groups`` is a positive integer dividing ``channels`` evenly.

    Args:
        channels: Total channel count (must be a positive non-bool integer).
        groups: Group count or group size (must be a positive divisor of ``channels``).
        layer_name: Name of the layer (e.g., ``"Conv"``, ``"GroupNorm"``).
        group_label: Parameter name (e.g., ``"feature_group_count"``, ``"num_groups"``).
        custom_detail: Optional exact upstream diagnostic message override.

    Returns:
        ``Ok(PositiveGroupCount)`` when valid, or ``Err(HyperparameterDomainFault)``.
    """
    if not is_non_bool_int(groups) or groups <= 0:
        msg = (
            custom_detail
            if custom_detail is not None
            else f"{group_label} must be a positive integer."
        )
        return Err(
            HyperparameterDomainFault(
                layer_name=layer_name,
                param_name=group_label,
                actual_repr=repr(groups),
                constraint=">= 1",
                detail=msg,
            )
        )
    if not is_non_bool_int(channels) or channels <= 0 or channels % groups != 0:
        msg = (
            custom_detail
            if custom_detail is not None
            else f"Number of channels ({channels}) must be divisible by {group_label} ({groups})."
        )
        return Err(
            HyperparameterDomainFault(
                layer_name=layer_name,
                param_name=group_label,
                actual_repr=repr(groups),
                constraint=f"divides {channels}",
                detail=msg,
            )
        )
    return Ok(PositiveGroupCount(int(groups)))


def validate_positive_steps(
    steps: int,
    layer_name: str = "SpectralNorm",
    param_name: str = "n_steps",
) -> Result[ZeroFlaxDomainError, PositiveStepCount]:
    """Validate that ``steps`` is a non-boolean positive iteration count ``>= 1``.

    Args:
        steps: Candidate step count.
        layer_name: Name of the layer or transformation.
        param_name: Parameter name in diagnostics.

    Returns:
        ``Ok(PositiveStepCount)`` when ``steps >= 1``, or ``Err(HyperparameterDomainFault)``.
    """
    if not is_non_bool_int(steps) or steps < 1:
        return Err(
            HyperparameterDomainFault(
                layer_name=layer_name,
                param_name=param_name,
                actual_repr=repr(steps),
                constraint=">= 1",
                detail=f"{param_name} must be >= 1, got {steps}.",
            )
        )
    return Ok(PositiveStepCount(int(steps)))


def validate_unit_dropout_rate(
    rate: int | float,
) -> Result[ZeroFlaxDomainError, UnitDropoutRate]:
    """Validate that a dropout probability ``rate`` is a finite number in ``[0.0, 1.0]``.

    Args:
        rate: Candidate dropout rate (rejects ``bool``).

    Returns:
        ``Ok(UnitDropoutRate)`` when ``0.0 <= rate <= 1.0``, or ``Err(HyperparameterDomainFault)``.
    """
    if isinstance(rate, bool):
        return Err(
            HyperparameterDomainFault(
                layer_name="Dropout",
                param_name="rate",
                actual_repr=repr(rate),
                constraint="0.0 <= rate <= 1.0 (non-bool)",
                detail=f"Dropout rate must be in [0.0, 1.0], got {rate}.",
            )
        )
    f_rate = float(rate)
    if not math.isfinite(f_rate) or f_rate < 0.0 or f_rate > 1.0:
        return Err(
            HyperparameterDomainFault(
                layer_name="Dropout",
                param_name="rate",
                actual_repr=repr(rate),
                constraint="0.0 <= rate <= 1.0",
                detail=f"Dropout rate must be in [0.0, 1.0], got {f_rate}.",
            )
        )
    return Ok(UnitDropoutRate(f_rate))


def validate_canonical_axis(
    axis: int,
    ndim: int,
    operation: str = "axis",
) -> Result[ZeroFlaxDomainError, CanonicalAxisIndex]:
    """Normalize a signed axis index against ``ndim`` into ``[0, ndim - 1]``.

    Args:
        axis: Signed integer axis index (rejects ``bool``).
        ndim: Non-negative tensor rank.
        operation: Operation name for diagnostics.

    Returns:
        ``Ok(CanonicalAxisIndex)`` when in bounds, or ``Err(ShapeDimensionDomainFault)``.
    """
    if not is_non_bool_int(axis) or not is_non_bool_int(ndim) or ndim <= 0:
        return Err(
            ShapeDimensionDomainFault(
                operation=operation,
                expected=f"axis in [-{ndim}, {ndim - 1}] with ndim >= 1",
                actual_shape=(),
                detail=f"Invalid axis {axis!r} for tensor of rank {ndim} in {operation}.",
            )
        )
    if axis < -ndim or axis >= ndim:
        return Err(
            ShapeDimensionDomainFault(
                operation=operation,
                expected=f"axis in [-{ndim}, {ndim - 1}]",
                actual_shape=(),
                detail=f"Axis {axis} out of bounds for rank {ndim} in {operation}.",
            )
        )
    normed = normalize_axis(int(axis), int(ndim))
    resolved = normed if isinstance(normed, int) else normed[0]
    return Ok(CanonicalAxisIndex(resolved))


def validate_tensor_shape(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroFlaxDomainError], ValidatedTensorShape]:
    """Validate every dimension in ``dims`` applicatively, accumulating all errors via ``NonEmpty``.

    Args:
        dims: Candidate sequence of integer dimension sizes.
        operation: Operation name for diagnostics.

    Returns:
        ``Valid(ValidatedTensorShape)`` when every dimension is a non-negative non-bool ``int``,
        or ``Invalid(NonEmpty[ZeroFlaxDomainError])`` collecting all offending dimensions.
    """
    faults: list[ZeroFlaxDomainError] = []
    clean_dims: list[int] = []
    raw_tuple = tuple(int(d) if isinstance(d, int) else -1 for d in dims)
    for idx, dim in enumerate(dims):
        if not is_non_bool_int(dim) or dim < 0:
            faults.append(
                ShapeDimensionDomainFault(
                    operation=operation,
                    expected="non-negative non-bool integer dimension",
                    actual_shape=raw_tuple,
                    detail=(
                        f"Invalid dimension {dim!r} at axis {idx} for {operation} "
                        f"(expected non-negative int)."
                    ),
                )
            )
        else:
            clean_dims.append(int(dim))
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(ValidatedTensorShape(tuple(clean_dims)))


def parse_einsum_equation(
    raw: str,
) -> Result[ZeroFlaxDomainError, tuple[EinsumEquation, list[str], str]]:
    """Parse and normalize a Flax ``nnx.Einsum`` equation string into ``(equation, lhs_parts, rhs)``.

    Supports implicit-kernel equations lacking ``","`` by normalizing ``"abc->abd"`` into
    ``"abc,cd->abd"`` just like ``flax.nnx.Einsum``.

    Args:
        raw: Raw Einstein summation equation string.

    Returns:
        ``Ok((EinsumEquation, lhs_parts, rhs))`` or ``Err(EinsumEquationDomainFault)``.
    """
    cleaned = raw.replace(" ", "")
    if not cleaned:
        return Err(
            EinsumEquationDomainFault(
                equation=raw,
                detail=f"Invalid empty einsum equation {raw!r}.",
            )
        )
    if "," not in cleaned and "->" in cleaned:
        in_sub, out_sub = cleaned.split("->", 1)
        in_alpha = [c for c in in_sub if c.isalpha()]
        out_alpha = [c for c in out_sub if c.isalpha()]
        contracted = [c for c in in_alpha if c not in out_alpha]
        produced = [c for c in out_alpha if c not in in_alpha]
        kernel_sub = "".join(contracted + produced)
        cleaned = f"{in_sub},{kernel_sub}->{out_sub}"

    if "->" in cleaned:
        lhs, rhs = cleaned.split("->", 1)
    else:
        lhs, rhs = cleaned, ""

    parts = [p for p in lhs.split(",") if p]
    if len(parts) < 2:
        return Err(
            EinsumEquationDomainFault(
                equation=raw,
                detail=f"Invalid einsum equation {raw!r}: missing ',' between operands.",
            )
        )
    normalized = f"{','.join(parts)}->{rhs}" if "->" in cleaned else ",".join(parts)
    return Ok((EinsumEquation(normalized), parts, rhs))


def parse_rng_collection_name(
    raw: str,
) -> Result[ZeroFlaxDomainError, RngCollectionName]:
    """Validate that an RNG stream collection tag is a non-empty identifier string.

    Args:
        raw: Candidate RNG stream collection name (e.g., ``"default"``, ``"params"``, ``"dropout"``).

    Returns:
        ``Ok(RngCollectionName)`` when non-empty after stripping whitespace, else ``Err``.
    """
    stripped = raw.strip()
    if not stripped:
        return Err(
            RngStreamLookupDomainFault(
                stream_name=raw,
                detail=f"RNG stream collection name must be non-empty, got {raw!r}.",
            )
        )
    return Ok(RngCollectionName(stripped))


__all__ = [
    "CanonicalAxisIndex",
    "EinsumEquation",
    "MeshAxisName",
    "NodeId",
    "OpName",
    "PositiveFeatureDim",
    "PositiveGroupCount",
    "PositiveStepCount",
    "RngCollectionName",
    "SsaValueName",
    "UnitDropoutRate",
    "ValidatedTensorShape",
    "parse_einsum_equation",
    "parse_rng_collection_name",
    "validate_canonical_axis",
    "validate_group_divisibility",
    "validate_positive_feature_dim",
    "validate_positive_steps",
    "validate_tensor_shape",
    "validate_unit_dropout_rate",
]
