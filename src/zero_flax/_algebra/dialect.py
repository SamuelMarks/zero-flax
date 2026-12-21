"""ml-switcheroo-compiler v0.0.7 FrontendDialectContract, CheckedIso, and Codec witnesses for zero-flax.

This module witnesses `zero-flax` as a `SpatialLayout.NHWC` + `ConvKernelLayout.HWIO` +
`StateParadigm.TREE_MODULE` frontend dialect over `ml-switcheroo-compiler` v0.0.7,
`ml-switcheroo-ir` v0.0.12, and Tier-0 `ml-switcheroo-types` v0.0.2, bridging:
- Zero-copy `JaxArray <-> CompilerTensor` (`ZERO_FLAX_TENSOR_ISO` delegating to `ZERO_JAX_TENSOR_ISO`)
- `Dtype <-> CompilerDType` (`ZERO_FLAX_DTYPE_CODEC`)
- `FlaxDevice <-> CompilerDevice` (`ZERO_FLAX_DEVICE_CODEC`)
- `RngKey` deterministic splitting and canonical seed round-trips (`ZERO_FLAX_RNG_WITNESS`)
- Module-polymorphic zero-copy functionalization across arbitrary `nnx.Module` hierarchies,
  `LinenBoundModule` instances, and `(linen.Module, variables)` pairs (`functionalize_nnx_module`)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, Tuple, TypeAlias, TypeGuard, Union

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    TensorTree,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.dtype import parse_dtype_result
from ml_switcheroo_compiler.core.errors import CompilerDomainError, InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_compiler.ops.random_stateless import stateless_split as _stateless_split
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_types import (
    Codec,
    CodecError,
    ConvKernelLayout,
    DeviceType,
    Eq,
    Err,
    NonEmpty,
    Ok,
    Result,
    SpatialLayout,
    StateParadigm,
    Validation,
    dialect_default_conv_kernel_layout,
    dialect_default_spatial_layout,
)
from ml_switcheroo_types import Device as Tier0Device
from ml_switcheroo_types import DType as Tier0DType
from zero_jax import numpy as jnp
from zero_jax._algebra.dialect import ZERO_JAX_TENSOR_ISO

from zero_flax.core import FrozenDict, FrozenEntry, freeze
from zero_flax.linen.module import LinenBoundModule
from zero_flax.linen.module import Module as LinenModule
from zero_flax.nnx.linear import Linear
from zero_flax.nnx.module import Module
from zero_flax.nnx.module import merge as nnx_merge
from zero_flax.nnx.module import split as nnx_split
from zero_flax.nnx.rnglib import Rngs
from zero_flax.nnx.state import State
from zero_flax.nnx.variables import Param, RngKey, Variable, VariableBase
from zero_flax.types import ArrayLike, Dtype, JaxArray, ensure_array

LinenModuleVariablesPair: TypeAlias = Tuple[
    LinenModule,
    Union[FrozenDict, Mapping[str, FrozenEntry]],
]
FlaxDialectModule: TypeAlias = Union[Module, LinenBoundModule, LinenModuleVariablesPair]
ForwardRawOutput: TypeAlias = Union[
    ArrayLike,
    Tuple[Union[ArrayLike, Tuple[ArrayLike, ...]], ...],
    Mapping[str, ArrayLike],
]


class _CallableNnxModuleProtocol(Protocol):
    """Protocol narrowing an ``nnx.Module`` that defines a callable ``__call__`` forward pass."""

    def __call__(self, *args: JaxArray) -> ForwardRawOutput:
        """Invoke the NNX module forward pass on variadic ``JaxArray`` operands.

        Args:
            *args: Positional input ``JaxArray`` operands.

        Returns:
            Output array, tuple of arrays, or mapping of arrays.
        """


def _is_callable_nnx_module(mod: Module) -> TypeGuard[_CallableNnxModuleProtocol]:
    """Check whether ``mod`` is callable at runtime.

    Args:
        mod: Candidate ``nnx.Module`` instance.

    Returns:
        ``True`` when ``mod`` is callable, otherwise ``False``.
    """
    return callable(mod)


CANONICAL_FLAX_DTYPE_MAP: dict[str, CompilerDType] = {
    "float64": CompilerDType.float64,
    "float32": CompilerDType.float32,
    "float16": CompilerDType.float16,
    "bfloat16": CompilerDType.bfloat16,
    "complex64": CompilerDType.complex64,
    "complex128": CompilerDType.complex128,
    "int64": CompilerDType.int64,
    "int32": CompilerDType.int32,
    "int16": CompilerDType.int16,
    "int8": CompilerDType.int8,
    "uint64": CompilerDType.uint64,
    "uint32": CompilerDType.uint32,
    "uint16": CompilerDType.uint16,
    "uint8": CompilerDType.uint8,
    "bool": CompilerDType.bool,
}

SUPPORTED_FLAX_PLATFORMS: frozenset[str] = frozenset({"cpu", "gpu", "tpu"})


@dataclass(frozen=True, slots=True)
class FlaxDevice:
    """Immutable logical device descriptor for `zero-flax` dialect contracts.

    Attributes:
        platform: Lowercase hardware platform identifier (``"cpu"``, ``"gpu"``, or ``"tpu"``).
        id: Non-negative device ordinal index.
    """

    platform: str = "cpu"
    id: int = 0


def resolve_flax_compiler_dtype_result(
    dtype_str: str,
) -> Result[CompilerDomainError, CompilerDType]:
    """Parse a string dtype name into a supported ``CompilerDType`` over ``Result``.

    Args:
        dtype_str: Raw dtype string (e.g., ``"float32"`` or ``"DType.int32"``).

    Returns:
        ``Ok(CompilerDType)`` when supported, or ``Err(InvariantViolationFault)``.
    """
    parsed = parse_dtype_result(dtype_str)
    if isinstance(parsed, Err) or parsed.value.value not in CANONICAL_FLAX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_flax.dtype",
                invariant="supported_flax_dtype",
                context=f"Unsupported Flax tensor dtype: {dtype_str!r}",
            )
        )
    return Ok(CANONICAL_FLAX_DTYPE_MAP[parsed.value.value])


def _jax_array_to_compiler_tensor(
    arr: JaxArray,
) -> Result[CompilerDomainError, CompilerTensor]:
    """Lift a ``zero_jax.numpy.ndarray`` zero-copy into ``ml_switcheroo_compiler.Tensor``.

    Delegates directly to ``ZERO_JAX_TENSOR_ISO.to_target(arr)`` without host ``.tolist()``
    materialization, preserving symbolic AoT ``ProxyTensor`` handles intact.

    Args:
        arr: ``JaxArray`` instance from ``zero-jax``.

    Returns:
        ``Ok(CompilerTensor)`` or ``Err(CompilerDomainError)``.
    """
    _ = ZERO_JAX_TENSOR_ISO.to_target(arr)
    return Ok(ensure_tensor(arr._tensor))


def _compiler_tensor_to_jax_array(
    tensor: CompilerTensor,
) -> Result[CompilerDomainError, JaxArray]:
    """Project a canonical ``ml_switcheroo_compiler.Tensor`` zero-copy into a ``JaxArray``.

    Args:
        tensor: Compiler ``Tensor`` instance.

    Returns:
        ``Ok(JaxArray)`` or ``Err(CompilerDomainError)``.
    """
    dt_val = tensor.dtype.value
    if dt_val not in CANONICAL_FLAX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_flax.tensor_iso",
                invariant="supported_compiler_tensor_dtype",
                context=f"Unsupported compiler Tensor dtype {dt_val!r} for JaxArray",
            )
        )
    _ = ZERO_JAX_TENSOR_ISO.from_target(tensor)
    jax_arr: JaxArray = jnp.ndarray(ensure_tensor(tensor))
    return Ok(jax_arr)


ZERO_FLAX_TENSOR_ISO: CheckedIso[JaxArray, CompilerTensor] = CheckedIso(
    to_target=_jax_array_to_compiler_tensor,
    from_target=_compiler_tensor_to_jax_array,
)


def _encode_flax_dtype(dtype_obj: Dtype) -> CompilerDType:
    """Encode a ``zero_flax.types.Dtype`` descriptor into ``CompilerDType``.

    Args:
        dtype_obj: Frontend ``Dtype`` descriptor.

    Returns:
        Corresponding ``CompilerDType`` enum member.
    """
    normalized = dtype_obj.name.strip().lower().removeprefix("dtype.")
    return CANONICAL_FLAX_DTYPE_MAP.get(normalized, CompilerDType.float32)


def _decode_flax_dtype(wire_dtype: CompilerDType) -> Result[CodecError, Dtype]:
    """Decode a ``CompilerDType`` enum into a canonical ``zero_flax.types.Dtype``.

    Args:
        wire_dtype: Compiler ``DType`` enum value.

    Returns:
        ``Ok(Dtype)`` or ``Err(CodecError)``.
    """
    if wire_dtype.value not in CANONICAL_FLAX_DTYPE_MAP:
        return Err(
            CodecError(
                path=("dtype",),
                expected="supported Flax numeric DType",
                actual_description=str(wire_dtype.value),
                message=f"Unsupported Flax dtype {wire_dtype.value!r}",
            )
        )
    return Ok(Dtype(str(wire_dtype.value)))


ZERO_FLAX_DTYPE_CODEC: Codec[CompilerDType, Dtype] = Codec(
    encode=_encode_flax_dtype,
    decode=_decode_flax_dtype,
)


def _encode_flax_device(dev: FlaxDevice) -> CompilerDevice:
    """Encode a ``FlaxDevice`` into ``ml_switcheroo_compiler.core.device.Device``.

    Args:
        dev: Frontend ``FlaxDevice`` instance.

    Returns:
        Canonical compiler ``Device``.
    """
    return CompilerDevice(dev.platform, dev.id)


def _decode_flax_device(wire_dev: CompilerDevice) -> Result[CodecError, FlaxDevice]:
    """Decode ``ml_switcheroo_compiler.core.device.Device`` into a ``FlaxDevice``.

    Args:
        wire_dev: Compiler ``Device`` instance.

    Returns:
        ``Ok(FlaxDevice)`` or ``Err(CodecError)``.
    """
    if wire_dev.index < 0:
        return Err(
            CodecError(
                path=("device", "index"),
                expected="non-negative device ordinal",
                actual_description=str(wire_dev.index),
                message=f"Negative device ordinal {wire_dev.index}",
            )
        )
    plat = wire_dev.type.strip().lower()
    if plat not in SUPPORTED_FLAX_PLATFORMS:
        return Err(
            CodecError(
                path=("device", "platform"),
                expected="one of ('cpu', 'gpu', 'tpu')",
                actual_description=plat,
                message=f"Unsupported Flax device platform {plat!r}",
            )
        )
    return Ok(FlaxDevice(platform=plat, id=wire_dev.index))


ZERO_FLAX_DEVICE_CODEC: Codec[CompilerDevice, FlaxDevice] = Codec(
    encode=_encode_flax_device,
    decode=_decode_flax_device,
)


def _split_rng_key_variable(
    rng_key: RngKey,
    num: int,
) -> Result[CompilerDomainError, tuple[RngKey, ...]]:
    """Deterministically split an ``nnx.RngKey`` variable of shape ``(2,)`` into ``num`` subkeys.

    Args:
        rng_key: ``nnx.RngKey`` variable holding a 2-element PRNG key ``JaxArray``.
        num: Positive number of subkeys to derive.

    Returns:
        ``Ok(tuple[RngKey, ...])`` or ``Err(CompilerDomainError)``.
    """
    key_arr = ensure_array(rng_key.value, dtype="int32")
    if num <= 0 or key_arr.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_flax.rng_discipline",
                invariant="valid_rng_split_request",
                context=f"Expected RngKey shape (2,) and num >= 1, got shape={key_arr.shape}, num={num}",
            )
        )
    split_ct = ensure_tensor(_stateless_split(ensure_tensor(key_arr._tensor), num))
    subkeys_list: list[RngKey] = []
    for idx in range(num):
        subkeys_list.append(
            RngKey(ensure_array(jnp.ndarray(split_ct[idx]), dtype="int32"), **rng_key.metadata)
        )
    return Ok(tuple(subkeys_list))


def _rng_key_to_canonical_seed(
    rng_key: RngKey,
) -> Result[CompilerDomainError, CompilerTensor]:
    """Convert an ``nnx.RngKey`` variable into a canonical 2-element seed ``CompilerTensor``.

    Args:
        rng_key: ``nnx.RngKey`` variable holding a 2-element PRNG key ``JaxArray``.

    Returns:
        ``Ok(CompilerTensor)`` of shape ``(2,)`` or ``Err(CompilerDomainError)``.
    """
    key_arr = ensure_array(rng_key.value, dtype="int32")
    if key_arr.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_flax.rng_discipline",
                invariant="rng_key_shape_2",
                context=f"Expected RngKey shape (2,), got {key_arr.shape}",
            )
        )
    return _jax_array_to_compiler_tensor(key_arr)


def _rng_key_from_canonical_seed(
    seed_tensor: CompilerTensor,
) -> Result[CompilerDomainError, RngKey]:
    """Reconstruct an ``nnx.RngKey`` variable from a canonical 2-element seed ``CompilerTensor``.

    Args:
        seed_tensor: Canonical 2-element seed ``CompilerTensor``.

    Returns:
        ``Ok(RngKey)`` or ``Err(CompilerDomainError)``.
    """
    if seed_tensor.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_flax.rng_discipline",
                invariant="canonical_seed_shape_2",
                context=f"Expected canonical seed shape (2,), got {seed_tensor.shape}",
            )
        )
    arr_res = _compiler_tensor_to_jax_array(seed_tensor)
    if isinstance(arr_res, Err):
        return arr_res
    return Ok(RngKey(ensure_array(arr_res.value, dtype="int32")))


ZERO_FLAX_RNG_WITNESS: RNGDisciplineWitness[RngKey] = RNGDisciplineWitness(
    split_key=_split_rng_key_variable,
    to_canonical_seed=_rng_key_to_canonical_seed,
    from_canonical_seed=_rng_key_from_canonical_seed,
)


def _state_to_tensor_tree(state: State) -> dict[str, TensorTree]:
    """Convert a hierarchical ``nnx.State`` zero-copy into ``dict[str, TensorTree]`` of ``CompilerTensor``s.

    Args:
        state: ``nnx.State`` extracted via ``nnx.split``.

    Returns:
        Nested dictionary mapping state keys to zero-copy ``CompilerTensor`` leaves.
    """
    out: dict[str, TensorTree] = {}
    for key, entry in state.items():
        if isinstance(entry, State):
            out[key] = _state_to_tensor_tree(entry)
        else:
            raw_val = entry.value if isinstance(entry, Variable) else entry
            if raw_val is None or isinstance(raw_val, (str, VariableBase)):
                continue
            arr = ensure_array(raw_val)
            out[key] = ensure_tensor(arr._tensor)
    return out


def _tensor_tree_to_state(
    tree: TensorTree,
    template: State,
    subsystem: str,
) -> Result[CompilerDomainError, State]:
    """Reconstruct an ``nnx.State`` matching ``template`` from a ``TensorTree`` mapping.

    Args:
        tree: Candidate ``TensorTree`` mapping produced by ``FunctionalizedModule``.
        template: Template ``nnx.State`` preserving ``Variable`` subclasses and metadata.
        subsystem: Diagnostic subsystem name.

    Returns:
        ``Ok(State)`` or ``Err(CompilerDomainError)``.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem=subsystem,
                invariant="expected_mapping_tensor_tree",
                context=f"Expected Mapping TensorTree, got {type(tree)!r}",
            )
        )
    rebuilt = State()
    for key, val in tree.items():
        str_key = str(key)
        if str_key not in template:
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="known_template_state_key",
                    context=f"Unknown state key {str_key!r} not present in Module template",
                )
            )
        tmpl_entry = template[str_key]
        if isinstance(tmpl_entry, State):
            sub_res = _tensor_tree_to_state(val, tmpl_entry, subsystem)
            if isinstance(sub_res, Err):
                return sub_res
            rebuilt[str_key] = sub_res.value
        elif isinstance(val, CompilerTensor) and isinstance(tmpl_entry, Variable):
            jax_res = _compiler_tensor_to_jax_array(val)
            if isinstance(jax_res, Err):
                return jax_res
            rebuilt[str_key] = tmpl_entry.replace(value=jax_res.value)
        else:
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_compiler_tensor_leaf",
                    context=f"Key {str_key!r} did not contain a CompilerTensor leaf",
                )
            )
    for tmpl_key, tmpl_val in template.items():
        if tmpl_key not in rebuilt:
            raw_v = tmpl_val.value if isinstance(tmpl_val, Variable) else tmpl_val
            if raw_v is None or isinstance(raw_v, (str, VariableBase)):
                rebuilt[tmpl_key] = tmpl_val
    return Ok(rebuilt)


def _frozen_mapping_to_tensor_tree(mapping: Mapping[str, FrozenEntry]) -> dict[str, TensorTree]:
    """Convert a ``FrozenDict`` or Linen variable mapping zero-copy into ``dict[str, TensorTree]``.

    Args:
        mapping: Hierarchical ``FrozenDict`` or mapping of array leaves.

    Returns:
        Nested ``dict[str, TensorTree]`` of zero-copy ``CompilerTensor`` leaves.
    """
    out: dict[str, TensorTree] = {}
    for key, entry in mapping.items():
        if isinstance(entry, (FrozenDict, Mapping)):
            out[str(key)] = _frozen_mapping_to_tensor_tree(entry)
        else:
            raw_val = entry.value if isinstance(entry, Variable) else entry
            if raw_val is None or isinstance(raw_val, (str, VariableBase)):
                continue
            arr = ensure_array(raw_val)
            out[str(key)] = ensure_tensor(arr._tensor)
    return out


def _tensor_tree_to_frozen_dict(
    tree: TensorTree,
    template: Mapping[str, FrozenEntry],
    subsystem: str,
) -> Result[CompilerDomainError, FrozenDict]:
    """Reconstruct a ``FrozenDict`` matching ``template`` from a ``TensorTree`` mapping.

    Args:
        tree: Candidate ``TensorTree`` mapping.
        template: Reference ``FrozenDict`` or mapping preserving structure.
        subsystem: Diagnostic subsystem name.

    Returns:
        ``Ok(FrozenDict)`` or ``Err(CompilerDomainError)``.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem=subsystem,
                invariant="expected_mapping_tensor_tree",
                context=f"Expected Mapping TensorTree, got {type(tree)!r}",
            )
        )
    rebuilt: dict[str, FrozenEntry] = {}
    for key, val in tree.items():
        str_key = str(key)
        if str_key not in template:
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="known_template_frozen_key",
                    context=f"Unknown Linen variable key {str_key!r} not present in template",
                )
            )
        tmpl_entry = template[str_key]
        if isinstance(tmpl_entry, (FrozenDict, Mapping)):
            sub_res = _tensor_tree_to_frozen_dict(val, tmpl_entry, subsystem)
            if isinstance(sub_res, Err):
                return sub_res
            rebuilt[str_key] = sub_res.value
        elif isinstance(val, CompilerTensor):
            jax_res = _compiler_tensor_to_jax_array(val)
            if isinstance(jax_res, Err):
                return jax_res
            rebuilt[str_key] = jax_res.value
        else:
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_compiler_tensor_leaf",
                    context=f"Linen key {str_key!r} did not contain a CompilerTensor leaf",
                )
            )
    return Ok(FrozenDict(rebuilt))


def _lift_output_to_tensor_tree(raw_out: ForwardRawOutput) -> TensorTree:
    """Lift a module forward output (single array, tuple, or mapping) zero-copy into ``TensorTree``.

    Args:
        raw_out: Output returned by an ``nnx.Module`` or ``linen.Module.apply``.

    Returns:
        ``TensorTree`` preserving ``ProxyTensor`` handles without ``.tolist()`` copies.
    """
    if isinstance(raw_out, Mapping):
        out_map: dict[str, TensorTree] = {}
        for k, v in raw_out.items():
            out_map[str(k)] = _lift_output_to_tensor_tree(v)
        return out_map
    if isinstance(raw_out, tuple):
        return tuple(_lift_output_to_tensor_tree(elem) for elem in raw_out)
    return ensure_tensor(ensure_array(raw_out)._tensor)


def _decode_variadic_inputs(
    inputs: tuple[CompilerTensor, ...],
) -> Result[CompilerDomainError, tuple[JaxArray, ...]]:
    """Convert variadic ``CompilerTensor`` inputs zero-copy into ``JaxArray`` operands.

    Args:
        inputs: Tuple of ``CompilerTensor`` operands.

    Returns:
        ``Ok(tuple[JaxArray, ...])`` or ``Err(CompilerDomainError)``.
    """
    if not inputs:
        return Err(
            InvariantViolationFault(
                subsystem="zero_flax.pure_forward",
                invariant="non_empty_inputs",
                context="Expected at least one input tensor for Flax module forward pass",
            )
        )
    jax_inputs: list[JaxArray] = []
    for ct in inputs:
        x_res = _compiler_tensor_to_jax_array(ct)
        if isinstance(x_res, Err):
            return x_res
        jax_inputs.append(x_res.value)
    return Ok(tuple(jax_inputs))


def _functionalize_linen_bound_module(
    bound: LinenBoundModule,
) -> Result[CompilerDomainError, FunctionalizedModule[FlaxDialectModule]]:
    """Decompose a ``LinenBoundModule`` into ``(trainable_params, non_trainable_buffers, pure_forward, reconstruct)``.

    Args:
        bound: Bound ``(linen.Module, FrozenDict)`` pair.

    Returns:
        ``Ok(FunctionalizedModule[FlaxDialectModule])``.
    """
    raw_params = bound.variables.get("params")
    params_template: Mapping[str, FrozenEntry] = (
        raw_params if isinstance(raw_params, (FrozenDict, Mapping)) else FrozenDict()
    )
    buffers_template_dict: dict[str, FrozenEntry] = {}
    buffer_col_names: list[str] = []
    for col_key, col_val in bound.variables.items():
        if col_key != "params" and isinstance(col_val, (FrozenDict, Mapping)):
            buffers_template_dict[col_key] = col_val
            buffer_col_names.append(col_key)
    buffers_template = FrozenDict(buffers_template_dict)

    params_tree = _frozen_mapping_to_tensor_tree(params_template)
    buffers_tree = _frozen_mapping_to_tensor_tree(buffers_template)

    def _reconstruct_linen_typed(
        p_tree: TensorTree,
        b_tree: TensorTree,
    ) -> Result[CompilerDomainError, LinenBoundModule]:
        """Reconstruct ``LinenBoundModule`` from ``p_tree`` and ``b_tree``.

        Args:
            p_tree: Trainable ``"params"`` ``TensorTree``.
            b_tree: Non-trainable state collections ``TensorTree``.

        Returns:
            ``Ok(LinenBoundModule)`` or ``Err(CompilerDomainError)``.
        """
        p_fd_res = _tensor_tree_to_frozen_dict(
            p_tree, params_template, "zero_flax.linen.reconstruct.params"
        )
        if isinstance(p_fd_res, Err):
            return p_fd_res
        b_fd_res = _tensor_tree_to_frozen_dict(
            b_tree, buffers_template, "zero_flax.linen.reconstruct.buffers"
        )
        if isinstance(b_fd_res, Err):
            return b_fd_res
        merged_cols: dict[str, FrozenEntry] = {}
        if len(params_template) > 0 or len(p_fd_res.value) > 0:
            merged_cols["params"] = p_fd_res.value
        for col_k, col_v in b_fd_res.value.items():
            merged_cols[col_k] = col_v
        return Ok(
            LinenBoundModule(
                module=bound.module,
                variables=FrozenDict(merged_cols),
                rngs=bound.rngs,
            )
        )

    def _reconstruct_linen(
        p_tree: TensorTree,
        b_tree: TensorTree,
    ) -> Result[CompilerDomainError, FlaxDialectModule]:
        """Project reconstructed ``LinenBoundModule`` into ``FlaxDialectModule``.

        Args:
            p_tree: Trainable ``"params"`` ``TensorTree``.
            b_tree: Non-trainable state collections ``TensorTree``.

        Returns:
            ``Ok(FlaxDialectModule)`` or ``Err(CompilerDomainError)``.
        """
        return _reconstruct_linen_typed(p_tree, b_tree)

    def _pure_forward_linen(
        p_tree: TensorTree,
        b_tree: TensorTree,
        inputs: tuple[CompilerTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute a pure Linen forward pass over variadic ``inputs`` and return updated buffers.

        Args:
            p_tree: Trainable ``"params"`` ``TensorTree``.
            b_tree: Non-trainable state collections ``TensorTree``.
            inputs: Variadic input ``CompilerTensor`` tuple.

        Returns:
            ``Ok((output_tree, updated_buffers_tree))`` or ``Err(CompilerDomainError)``.
        """
        in_res = _decode_variadic_inputs(inputs)
        if isinstance(in_res, Err):
            return in_res
        rebuilt_res = _reconstruct_linen_typed(p_tree, b_tree)
        if isinstance(rebuilt_res, Err):
            return rebuilt_res
        rebuilt_bound = rebuilt_res.value
        mutable_cols = [
            col_name
            for col_name in buffer_col_names
            if not (col_name == "batch_stats" and rebuilt_bound.module.use_running_average is True)
        ]
        if mutable_cols:
            y_raw, updated_fd = rebuilt_bound.module._run_apply_mutable(
                rebuilt_bound.variables,
                in_res.value,
                {},
                rngs=rebuilt_bound.rngs,
                method=None,
                mutable=mutable_cols,
            )
            next_buf_cols: dict[str, FrozenEntry] = {
                col_name: rebuilt_bound.variables[col_name] for col_name in buffer_col_names
            }
            for mut_col, mut_val in updated_fd.items():
                next_buf_cols[mut_col] = mut_val
            next_buffers: TensorTree = _frozen_mapping_to_tensor_tree(FrozenDict(next_buf_cols))
        else:
            y_raw = rebuilt_bound.module._run_apply_immutable(
                rebuilt_bound.variables,
                in_res.value,
                {},
                rngs=rebuilt_bound.rngs,
                method=None,
            )
            unchanged_cols: dict[str, FrozenEntry] = {
                col_name: rebuilt_bound.variables[col_name] for col_name in buffer_col_names
            }
            next_buffers = _frozen_mapping_to_tensor_tree(FrozenDict(unchanged_cols))

        return Ok((_lift_output_to_tensor_tree(y_raw), next_buffers))

    return Ok(
        FunctionalizedModule(
            trainable_params=params_tree,
            non_trainable_buffers=buffers_tree,
            pure_forward=_pure_forward_linen,
            reconstruct=_reconstruct_linen,
        )
    )


def functionalize_nnx_module(
    module: FlaxDialectModule,
) -> Result[CompilerDomainError, FunctionalizedModule[FlaxDialectModule]]:
    """Decompose an ``nnx.Module``, ``LinenBoundModule``, or ``(linen.Module, variables)`` pair into a ``FunctionalizedModule``.

    Witnesses ``StateParadigm.TREE_MODULE`` across deep ``MLP``, ``CNN``, ``NanoGPT``, ``Gemma 4``,
    and ``Qwen 3`` hierarchies by partitioning ``Param`` leaves into ``trainable_params`` and
    ``BatchStat`` / ``Cache`` / ``Variable`` leaves into ``non_trainable_buffers`` via ``nnx.split``
    (or ``FrozenDict`` collections for Linen modules, auto-binding ``(linen.Module, variables)`` pairs
    via ``linen_module.bind(freeze(variables))``) with zero-copy ``ZERO_FLAX_TENSOR_ISO`` conversions
    that preserve ``ProxyTensor`` handles intact.

    Args:
        module: Live ``zero_flax.nnx.Module``, ``zero_flax.linen.LinenBoundModule``, or
            ``(linen.Module, variables)`` tuple.

    Returns:
        ``Ok(FunctionalizedModule[FlaxDialectModule])`` or ``Err(CompilerDomainError)``.
    """
    if isinstance(module, tuple):
        linen_mod, raw_vars = module
        return _functionalize_linen_bound_module(linen_mod.bind(freeze(raw_vars)))
    if isinstance(module, LinenBoundModule):
        return _functionalize_linen_bound_module(module)

    graphdef, param_state, buffer_state = nnx_split(module, Param)
    params_tree = _state_to_tensor_tree(param_state)
    buffers_tree = _state_to_tensor_tree(buffer_state)

    def _reconstruct_nnx_typed(
        p_tree: TensorTree,
        b_tree: TensorTree,
    ) -> Result[CompilerDomainError, Module]:
        """Reconstruct ``nnx.Module`` from ``p_tree`` and ``b_tree`` via ``nnx.merge``.

        Args:
            p_tree: Trainable parameter ``TensorTree``.
            b_tree: Non-trainable buffer ``TensorTree``.

        Returns:
            ``Ok(Module)`` reconstructed module or ``Err(CompilerDomainError)``.
        """
        p_state_res = _tensor_tree_to_state(p_tree, param_state, "zero_flax.reconstruct.params")
        if isinstance(p_state_res, Err):
            return p_state_res
        b_state_res = _tensor_tree_to_state(b_tree, buffer_state, "zero_flax.reconstruct.buffers")
        if isinstance(b_state_res, Err):
            return b_state_res
        return Ok(nnx_merge(graphdef, p_state_res.value, b_state_res.value))

    def _reconstruct(
        p_tree: TensorTree,
        b_tree: TensorTree,
    ) -> Result[CompilerDomainError, FlaxDialectModule]:
        """Project reconstructed ``nnx.Module`` into ``FlaxDialectModule``.

        Args:
            p_tree: Trainable parameter ``TensorTree``.
            b_tree: Non-trainable buffer ``TensorTree``.

        Returns:
            ``Ok(FlaxDialectModule)`` or ``Err(CompilerDomainError)``.
        """
        return _reconstruct_nnx_typed(p_tree, b_tree)

    def _pure_forward(
        p_tree: TensorTree,
        b_tree: TensorTree,
        inputs: tuple[CompilerTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute a pure forward pass of an ``nnx.Module`` on variadic ``inputs`` without mutating ``module``.

        Args:
            p_tree: Trainable parameter ``TensorTree``.
            b_tree: Non-trainable buffer ``TensorTree``.
            inputs: Variadic tuple of input ``CompilerTensor`` operands.

        Returns:
            ``Ok((output_tree, updated_buffers_tree))`` or ``Err(CompilerDomainError)``.
        """
        in_res = _decode_variadic_inputs(inputs)
        if isinstance(in_res, Err):
            return in_res
        mod_res = _reconstruct_nnx_typed(p_tree, b_tree)
        if isinstance(mod_res, Err):
            return mod_res
        rebuilt_mod = mod_res.value
        orig_nnx_mod: Module = rebuilt_mod
        if not _is_callable_nnx_module(rebuilt_mod):
            return Err(
                InvariantViolationFault(
                    subsystem="zero_flax.pure_forward",
                    invariant="callable_nnx_module",
                    context=f"Module {rebuilt_mod!r} does not define a callable __call__ forward pass",
                )
            )
        y_raw = rebuilt_mod(*in_res.value)
        _, _, new_buffer_state = nnx_split(orig_nnx_mod, Param)
        return Ok((_lift_output_to_tensor_tree(y_raw), _state_to_tensor_tree(new_buffer_state)))

    return Ok(
        FunctionalizedModule(
            trainable_params=params_tree,
            non_trainable_buffers=buffers_tree,
            pure_forward=_pure_forward,
            reconstruct=_reconstruct,
        )
    )


def _compiler_tensors_equal(lhs: CompilerTensor, rhs: CompilerTensor) -> bool:
    """Compare two ``CompilerTensor`` instances by shape, dtype, and eager or symbolic identity.

    Args:
        lhs: First compiler tensor.
        rhs: Second compiler tensor.

    Returns:
        ``True`` when shape, dtype, and underlying values match.
    """
    if lhs.shape != rhs.shape or lhs.dtype != rhs.dtype:
        return False
    if isinstance(lhs.data, ProxyTensor) or isinstance(rhs.data, ProxyTensor):
        return lhs.data is rhs.data
    return bool(jnp.ndarray(lhs).tolist() == jnp.ndarray(rhs).tolist())


def _jax_arrays_equal(lhs: JaxArray, rhs: JaxArray) -> bool:
    """Compare two ``JaxArray`` instances by shape, canonical dtype, and eager or symbolic values.

    Args:
        lhs: First ``JaxArray``.
        rhs: Second ``JaxArray``.

    Returns:
        ``True`` when shape, dtype string, and values match.
    """
    if lhs.shape != rhs.shape or str(lhs.dtype) != str(rhs.dtype):
        return False
    if isinstance(lhs._tensor.data, ProxyTensor) or isinstance(rhs._tensor.data, ProxyTensor):
        return lhs._tensor.data is rhs._tensor.data
    return bool(lhs.tolist() == rhs.tolist())


def _rng_keys_equal(lhs: RngKey, rhs: RngKey) -> bool:
    """Compare two ``nnx.RngKey`` variables by underlying ``JaxArray`` equality.

    Args:
        lhs: First ``RngKey``.
        rhs: Second ``RngKey``.

    Returns:
        ``True`` when both ``RngKey`` variables hold equal 2-element key arrays.
    """
    return _jax_arrays_equal(
        ensure_array(lhs.value, dtype="int32"),
        ensure_array(rhs.value, dtype="int32"),
    )


ZERO_FLAX_JAX_ARRAY_EQ: Eq[JaxArray] = Eq(eq=_jax_arrays_equal)
COMPILER_TENSOR_VALUE_EQ: Eq[CompilerTensor] = Eq(eq=_compiler_tensors_equal)
ZERO_FLAX_DTYPE_EQ: Eq[Dtype] = Eq(eq=lambda a, b: a.name == b.name)
ZERO_FLAX_DEVICE_EQ: Eq[FlaxDevice] = Eq(eq=lambda a, b: a == b)
ZERO_FLAX_RNG_KEY_EQ: Eq[RngKey] = Eq(eq=_rng_keys_equal)

ZERO_FLAX_EQUALITY_WITNESSES: DialectEqualityWitnesses[
    JaxArray,
    Dtype,
    FlaxDevice,
    RngKey,
] = DialectEqualityWitnesses(
    frontend_tensor_eq=ZERO_FLAX_JAX_ARRAY_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_VALUE_EQ,
    dtype_eq=ZERO_FLAX_DTYPE_EQ,
    device_eq=ZERO_FLAX_DEVICE_EQ,
    rng_eq=ZERO_FLAX_RNG_KEY_EQ,
)

ZERO_FLAX_SPATIAL_LAYOUT: SpatialLayout = dialect_default_spatial_layout("flax_nnx")
ZERO_FLAX_CONV_KERNEL_LAYOUT: ConvKernelLayout = dialect_default_conv_kernel_layout("flax_nnx")
ZERO_FLAX_STATE_PARADIGM: StateParadigm = StateParadigm.TREE_MODULE

ZERO_FLAX_DIALECT_CONTRACT: FrontendDialectContract[
    JaxArray,
    Dtype,
    FlaxDevice,
    FlaxDialectModule,
    RngKey,
] = FrontendDialectContract(
    dialect_name="zero_flax",
    spatial_layout=ZERO_FLAX_SPATIAL_LAYOUT,
    state_paradigm=ZERO_FLAX_STATE_PARADIGM,
    tensor_iso=ZERO_FLAX_TENSOR_ISO,
    dtype_codec=ZERO_FLAX_DTYPE_CODEC,
    device_codec=ZERO_FLAX_DEVICE_CODEC,
    functionalize_module=functionalize_nnx_module,
    rng_discipline=ZERO_FLAX_RNG_WITNESS,
)


def build_default_flax_dialect_samples() -> DialectLawSamples[
    JaxArray,
    Dtype,
    FlaxDevice,
    FlaxDialectModule,
    RngKey,
]:
    """Construct canonical sample values covering all five ``FrontendDialectContract`` law axes.

    Returns:
        ``DialectLawSamples`` suite for ``ZERO_FLAX_DIALECT_CONTRACT`` law verification.
    """
    ct_a = ensure_tensor(_compiler_array([[1.0, 2.0], [3.0, 4.0]], dtype=CompilerDType.float32))
    ct_b = ensure_tensor(_compiler_array([10, 20, 30], dtype=CompilerDType.int32))
    jax_a = ensure_array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    jax_b = ensure_array([10, 20, 30], dtype="int32")
    sample_linear: FlaxDialectModule = Linear(2, 2, rngs=Rngs(0))
    rng_0 = RngKey(ensure_array([0, 0], dtype="int32"))
    rng_7 = RngKey(ensure_array([0, 7], dtype="int32"))
    return DialectLawSamples(
        frontend_tensors=(jax_a, jax_b),
        compiler_tensors=(ct_a, ct_b),
        frontend_dtypes=(Dtype("float32"), Dtype("float64"), Dtype("int32"), Dtype("bool")),
        compiler_dtypes=(
            CompilerDType.float32,
            CompilerDType.float64,
            CompilerDType.int32,
            CompilerDType.bool,
        ),
        frontend_devices=(FlaxDevice("cpu", 0), FlaxDevice("cpu", 1)),
        compiler_devices=(CompilerDevice("cpu", 0), CompilerDevice("cpu", 1)),
        sample_modules=(sample_linear,),
        sample_inputs=(ct_a,),
        sample_rngs=(rng_0, rng_7),
    )


def verify_zero_flax_dialect_contract() -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify that ``ZERO_FLAX_DIALECT_CONTRACT`` satisfies all ``FrontendDialectContract`` laws.

    Returns:
        ``Valid(None)`` when all tensor, dtype, device, RNG, and TREE_MODULE laws hold.
    """
    return verify_frontend_dialect_laws(
        ZERO_FLAX_DIALECT_CONTRACT,
        ZERO_FLAX_EQUALITY_WITNESSES,
        build_default_flax_dialect_samples(),
    )


__all__ = [
    "CANONICAL_FLAX_DTYPE_MAP",
    "COMPILER_TENSOR_VALUE_EQ",
    "ConvKernelLayout",
    "DeviceType",
    "FlaxDevice",
    "FlaxDialectModule",
    "ForwardRawOutput",
    "LinenModuleVariablesPair",
    "SUPPORTED_FLAX_PLATFORMS",
    "SpatialLayout",
    "StateParadigm",
    "Tier0DType",
    "Tier0Device",
    "ZERO_FLAX_CONV_KERNEL_LAYOUT",
    "ZERO_FLAX_DEVICE_CODEC",
    "ZERO_FLAX_DEVICE_EQ",
    "ZERO_FLAX_DIALECT_CONTRACT",
    "ZERO_FLAX_DTYPE_CODEC",
    "ZERO_FLAX_DTYPE_EQ",
    "ZERO_FLAX_EQUALITY_WITNESSES",
    "ZERO_FLAX_JAX_ARRAY_EQ",
    "ZERO_FLAX_RNG_KEY_EQ",
    "ZERO_FLAX_RNG_WITNESS",
    "ZERO_FLAX_SPATIAL_LAYOUT",
    "ZERO_FLAX_STATE_PARADIGM",
    "ZERO_FLAX_TENSOR_ISO",
    "build_default_flax_dialect_samples",
    "functionalize_nnx_module",
    "resolve_flax_compiler_dtype_result",
    "verify_zero_flax_dialect_contract",
]
