"""Closed algebraic ZeroFlaxDomainError sum type, catamorphisms, and Flax boundary projection.

This module defines the 14-variant pure, immutable, non-Exception domain error ADT
(`ZeroFlaxDomainError`), its exhaustive fold catamorphism (`fold_zero_flax_error`),
explicit equality and pretty-printing typeclass witnesses (`ZERO_FLAX_ERROR_EQ`,
`ZERO_FLAX_ERROR_PRETTY`), and pure boundary exception projectors (`to_flax_exception`,
`raise_flax_domain_error`, `raise_flax_boundary`, `raise_flax_validation_boundary`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NoReturn, TypeAlias, TypeVar

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_types import (
    Eq,
    Err,
    Invalid,
    IrDomainError,
    NonEmpty,
    Pretty,
    Result,
    Validation,
    format_ir_domain_error,
)

_R = TypeVar("_R")
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class IrUpstreamDomainFault:
    """Upstream ``ml-switcheroo-ir`` domain failure embedded into ``ZeroFlaxDomainError``.

    Attributes:
        error: Closed ``IrDomainError`` variant from ``ml-switcheroo-ir``.
    """

    error: IrDomainError


@dataclass(frozen=True, slots=True)
class CompilerUpstreamDomainFault:
    """Upstream ``ml-switcheroo-compiler`` domain failure embedded into ``ZeroFlaxDomainError``.

    Attributes:
        error: Closed ``CompilerDomainError`` variant from ``ml-switcheroo-compiler``.
    """

    error: CompilerDomainError


@dataclass(frozen=True, slots=True)
class DTypeResolutionDomainFault:
    """Unrecognized or unsupported data type specification failure variant.

    Attributes:
        raw_dtype: String representation of the offending dtype input.
        detail: Canonical human-readable diagnostic message.
    """

    raw_dtype: str
    detail: str


@dataclass(frozen=True, slots=True)
class ActivationResolutionDomainFault:
    """Unrecognized canonical activation function name failure variant.

    Attributes:
        activation_name: Offending activation identifier string.
    """

    activation_name: str


@dataclass(frozen=True, slots=True)
class ShapeDimensionDomainFault:
    """Tensor shape, rank, channel divisibility, or axis bounds failure variant.

    Attributes:
        operation: Layer or operation name where the shape invariant failed.
        expected: Human-readable description of the expected shape or dimension constraint.
        actual_shape: Observed tensor shape tuple.
        detail: Canonical human-readable diagnostic message.
    """

    operation: str
    expected: str
    actual_shape: tuple[int, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class HyperparameterDomainFault:
    """Layer or transformation hyperparameter domain violation variant.

    Attributes:
        layer_name: Name of the NNX layer or transformation class.
        param_name: Name of the offending hyperparameter.
        actual_repr: String representation of the offending argument value.
        constraint: Mathematical or structural invariant description.
        detail: Canonical human-readable diagnostic message.
    """

    layer_name: str
    param_name: str
    actual_repr: str
    constraint: str
    detail: str


@dataclass(frozen=True, slots=True)
class PaddingModeDomainFault:
    """Unsupported spatial convolution or transposed convolution padding mode variant.

    Attributes:
        operation: Convolution operation name (e.g., ``"Conv"``, ``"ConvTranspose"``).
        padding_repr: String representation of the unsupported padding mode.
        detail: Canonical human-readable diagnostic message.
    """

    operation: str
    padding_repr: str
    detail: str


@dataclass(frozen=True, slots=True)
class EinsumEquationDomainFault:
    """Malformed Einstein summation equation failure variant.

    Attributes:
        equation: Raw einsum equation string.
        detail: Canonical human-readable diagnostic message.
    """

    equation: str
    detail: str


@dataclass(frozen=True, slots=True)
class StateKeyDomainFault:
    """Unknown or invalid key during ``Module.update`` or container state mutation variant.

    Attributes:
        key: Offending state or container key string.
        container_name: Target module or container type label.
        reason: Structural reason for rejection.
        detail: Canonical human-readable diagnostic message (projected to ``KeyError``).
    """

    key: str
    container_name: str
    reason: str
    detail: str


@dataclass(frozen=True, slots=True)
class FilterPartitionDomainFault:
    """Empty or invalid filter partition specification failure variant.

    Attributes:
        detail: Canonical human-readable diagnostic message.
    """

    detail: str


@dataclass(frozen=True, slots=True)
class RngStreamLookupDomainFault:
    """Missing named PRNG stream without a ``"default"`` fallback in ``nnx.Rngs`` variant.

    Attributes:
        stream_name: Requested RNG stream collection name.
        detail: Canonical human-readable diagnostic message (projected to ``KeyError``).
    """

    stream_name: str
    detail: str


@dataclass(frozen=True, slots=True)
class TransformTargetDomainFault:
    """Uncallable target or mismatched axis length in an NNX transformation or container variant.

    Attributes:
        transform_name: Name of the transformation or container (e.g., ``"Jit"``, ``"Vmap"``, ``"Sequential"``).
        target_repr: String representation of the offending target or axis argument.
        detail: Canonical human-readable diagnostic message.
        is_type_error: If ``True``, projects to ``TypeError``; otherwise projects to ``ValueError``.
    """

    transform_name: str
    target_repr: str
    detail: str
    is_type_error: bool = True


@dataclass(frozen=True, slots=True)
class BatchExtractionDomainFault:
    """Missing feature/target mapping keys during ``zero_grain`` batch extraction variant.

    Attributes:
        expected_keys: Tuple of required mapping keys (e.g., ``("x", "y")``).
        detail: Canonical human-readable diagnostic message (projected to ``KeyError``).
    """

    expected_keys: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class BatchZeroFlaxFault:
    """Non-empty applicative batch of ``ZeroFlaxDomainError`` faults lifted into ``Result``.

    Attributes:
        errors: Non-empty collection of constituent ``ZeroFlaxDomainError`` values.
    """

    errors: NonEmpty[ZeroFlaxDomainError]


ZeroFlaxDomainError: TypeAlias = (
    IrUpstreamDomainFault
    | CompilerUpstreamDomainFault
    | DTypeResolutionDomainFault
    | ActivationResolutionDomainFault
    | ShapeDimensionDomainFault
    | HyperparameterDomainFault
    | PaddingModeDomainFault
    | EinsumEquationDomainFault
    | StateKeyDomainFault
    | FilterPartitionDomainFault
    | RngStreamLookupDomainFault
    | TransformTargetDomainFault
    | BatchExtractionDomainFault
    | BatchZeroFlaxFault
)


def fold_zero_flax_error(
    err: ZeroFlaxDomainError,
    *,
    on_ir: Callable[[IrUpstreamDomainFault], _R],
    on_compiler: Callable[[CompilerUpstreamDomainFault], _R],
    on_dtype: Callable[[DTypeResolutionDomainFault], _R],
    on_activation: Callable[[ActivationResolutionDomainFault], _R],
    on_shape: Callable[[ShapeDimensionDomainFault], _R],
    on_hyperparam: Callable[[HyperparameterDomainFault], _R],
    on_padding: Callable[[PaddingModeDomainFault], _R],
    on_einsum: Callable[[EinsumEquationDomainFault], _R],
    on_state_key: Callable[[StateKeyDomainFault], _R],
    on_filter: Callable[[FilterPartitionDomainFault], _R],
    on_rng_lookup: Callable[[RngStreamLookupDomainFault], _R],
    on_transform_target: Callable[[TransformTargetDomainFault], _R],
    on_batch_extract: Callable[[BatchExtractionDomainFault], _R],
    on_batch: Callable[[BatchZeroFlaxFault], _R],
) -> _R:
    """Exhaustively fold a closed ``ZeroFlaxDomainError`` value into ``_R``.

    Static union exhaustiveness is checked by narrowing the first thirteen variants and
    passing the remaining statically narrowed ``BatchZeroFlaxFault`` directly to ``on_batch``.

    Args:
        err: Closed ``ZeroFlaxDomainError`` value to fold.
        on_ir: Eliminator for ``IrUpstreamDomainFault``.
        on_compiler: Eliminator for ``CompilerUpstreamDomainFault``.
        on_dtype: Eliminator for ``DTypeResolutionDomainFault``.
        on_activation: Eliminator for ``ActivationResolutionDomainFault``.
        on_shape: Eliminator for ``ShapeDimensionDomainFault``.
        on_hyperparam: Eliminator for ``HyperparameterDomainFault``.
        on_padding: Eliminator for ``PaddingModeDomainFault``.
        on_einsum: Eliminator for ``EinsumEquationDomainFault``.
        on_state_key: Eliminator for ``StateKeyDomainFault``.
        on_filter: Eliminator for ``FilterPartitionDomainFault``.
        on_rng_lookup: Eliminator for ``RngStreamLookupDomainFault``.
        on_transform_target: Eliminator for ``TransformTargetDomainFault``.
        on_batch_extract: Eliminator for ``BatchExtractionDomainFault``.
        on_batch: Eliminator for ``BatchZeroFlaxFault``.

    Returns:
        Value of type ``_R`` produced by the matching variant eliminator.
    """
    if isinstance(err, IrUpstreamDomainFault):
        return on_ir(err)
    if isinstance(err, CompilerUpstreamDomainFault):
        return on_compiler(err)
    if isinstance(err, DTypeResolutionDomainFault):
        return on_dtype(err)
    if isinstance(err, ActivationResolutionDomainFault):
        return on_activation(err)
    if isinstance(err, ShapeDimensionDomainFault):
        return on_shape(err)
    if isinstance(err, HyperparameterDomainFault):
        return on_hyperparam(err)
    if isinstance(err, PaddingModeDomainFault):
        return on_padding(err)
    if isinstance(err, EinsumEquationDomainFault):
        return on_einsum(err)
    if isinstance(err, StateKeyDomainFault):
        return on_state_key(err)
    if isinstance(err, FilterPartitionDomainFault):
        return on_filter(err)
    if isinstance(err, RngStreamLookupDomainFault):
        return on_rng_lookup(err)
    if isinstance(err, TransformTargetDomainFault):
        return on_transform_target(err)
    if isinstance(err, BatchExtractionDomainFault):
        return on_batch_extract(err)
    return on_batch(err)


def format_zero_flax_error(err: ZeroFlaxDomainError) -> str:
    """Render any ``ZeroFlaxDomainError`` variant into a deterministic diagnostic string.

    Args:
        err: Closed algebraic domain error value.

    Returns:
        Formatted diagnostic message string.
    """
    return fold_zero_flax_error(
        err,
        on_ir=lambda f: f"IrUpstreamDomainFault({format_ir_domain_error(f.error)})",
        on_compiler=lambda f: (
            f"CompilerUpstreamDomainFault({format_compiler_domain_error(f.error)})"
        ),
        on_dtype=lambda f: f.detail,
        on_activation=lambda f: f"Unsupported activation function name: {f.activation_name!r}",
        on_shape=lambda f: f.detail,
        on_hyperparam=lambda f: f.detail,
        on_padding=lambda f: f.detail,
        on_einsum=lambda f: f.detail,
        on_state_key=lambda f: f.detail,
        on_filter=lambda f: f.detail,
        on_rng_lookup=lambda f: f.detail,
        on_transform_target=lambda f: f.detail,
        on_batch_extract=lambda f: f.detail,
        on_batch=lambda f: " | ".join(format_zero_flax_error(sub) for sub in f.errors.to_tuple()),
    )


def to_flax_exception(err: ZeroFlaxDomainError) -> Exception:
    """Project a pure ``ZeroFlaxDomainError`` onto an upstream-compatible Python exception.

    Args:
        err: Closed algebraic domain error value.

    Returns:
        Instantiated Python exception (``ValueError``, ``TypeError``, or ``KeyError``).
    """
    return fold_zero_flax_error(
        err,
        on_ir=lambda f: ValueError(format_zero_flax_error(f)),
        on_compiler=lambda f: ValueError(format_zero_flax_error(f)),
        on_dtype=lambda f: ValueError(f.detail),
        on_activation=lambda f: ValueError(format_zero_flax_error(f)),
        on_shape=lambda f: ValueError(f.detail),
        on_hyperparam=lambda f: ValueError(f.detail),
        on_padding=lambda f: ValueError(f.detail),
        on_einsum=lambda f: ValueError(f.detail),
        on_state_key=lambda f: KeyError(f.detail),
        on_filter=lambda f: ValueError(f.detail),
        on_rng_lookup=lambda f: KeyError(f.detail),
        on_transform_target=lambda f: (
            TypeError(f.detail) if f.is_type_error else ValueError(f.detail)
        ),
        on_batch_extract=lambda f: KeyError(f.detail),
        on_batch=lambda f: to_flax_exception(f.errors.head),
    )


def raise_flax_domain_error(err: ZeroFlaxDomainError) -> NoReturn:
    """Project ``err`` onto an upstream-compatible Python exception and raise it unconditionally.

    Args:
        err: Closed algebraic domain error value.

    Returns:
        Never returns because the projected exception is always raised.

    Raises:
        Exception: Upstream-compatible Python exception projected from ``err``.
    """
    raise to_flax_exception(err)


def raise_flax_boundary(res: Result[ZeroFlaxDomainError, _T]) -> _T:
    """Extract an ``Ok`` payload or raise the projected Flax boundary exception on ``Err``.

    Args:
        res: Pure ``Result[ZeroFlaxDomainError, _T]`` computation outcome.

    Returns:
        Extracted ``Ok`` value of type ``_T``.

    Raises:
        Exception: Upstream-compatible Python exception projected from ``res.error``.
    """
    if isinstance(res, Err):
        raise_flax_domain_error(res.error)
    return res.value


def raise_compiler_boundary(res: Result[CompilerDomainError, _T]) -> _T:
    """Extract an ``Ok`` payload or project an upstream ``CompilerDomainError`` onto a Flax exception.

    Args:
        res: ``Result[CompilerDomainError, _T]`` returned by ``ml-switcheroo-compiler``.

    Returns:
        Extracted ``Ok`` value of type ``_T``.

    Raises:
        Exception: Upstream-compatible Python exception projected from ``CompilerUpstreamDomainFault``.
    """
    if isinstance(res, Err):
        raise_flax_domain_error(CompilerUpstreamDomainFault(res.error))
    return res.value


def raise_ir_boundary(res: Result[IrDomainError, _T]) -> _T:
    """Extract an ``Ok`` payload or project an upstream ``IrDomainError`` onto a Flax exception.

    Args:
        res: ``Result[IrDomainError, _T]`` returned by ``ml-switcheroo-ir``.

    Returns:
        Extracted ``Ok`` value of type ``_T``.

    Raises:
        Exception: Upstream-compatible Python exception projected from ``IrUpstreamDomainFault``.
    """
    if isinstance(res, Err):
        raise_flax_domain_error(IrUpstreamDomainFault(res.error))
    return res.value


def raise_flax_validation_boundary(
    val: Validation[NonEmpty[ZeroFlaxDomainError], _T],
) -> _T:
    """Extract a ``Valid`` payload or raise the projected Flax boundary exception on ``Invalid``.

    Args:
        val: Pure ``Validation[NonEmpty[ZeroFlaxDomainError], _T]`` computation outcome.

    Returns:
        Extracted ``Valid`` value of type ``_T``.

    Raises:
        Exception: Upstream-compatible Python exception projected from ``val.errors``.
    """
    if isinstance(val, Invalid):
        raise_flax_domain_error(BatchZeroFlaxFault(errors=val.errors))
    return val.value


ZERO_FLAX_ERROR_EQ: Eq[ZeroFlaxDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_FLAX_ERROR_PRETTY: Pretty[ZeroFlaxDomainError] = Pretty(render=format_zero_flax_error)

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
    "format_zero_flax_error",
    "raise_compiler_boundary",
    "raise_flax_boundary",
    "raise_flax_domain_error",
    "raise_flax_validation_boundary",
    "raise_ir_boundary",
    "to_flax_exception",
]
