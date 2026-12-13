"""ml-switcheroo-compiler v0.0.4 FrontendDialectContract, CheckedIso, and Codec witnesses for zero-flax.

This module witnesses `zero-flax` as an `NHWC` + `StateParadigm.TREE_MODULE` frontend
dialect over `ml-switcheroo-compiler` v0.0.4 and `ml-switcheroo-ir` v0.0.9, bridging:
- `JaxArray <-> CompilerTensor` (`ZERO_FLAX_TENSOR_ISO`)
- `Dtype <-> CompilerDType` (`ZERO_FLAX_DTYPE_CODEC`)
- `FlaxDevice <-> CompilerDevice` (`ZERO_FLAX_DEVICE_CODEC`)
- `RngKey` deterministic splitting and canonical seed round-trips (`ZERO_FLAX_RNG_WITNESS`)
- Real `nnx.split` / `nnx.merge` functionalization of `nnx.Linear` (`functionalize_nnx_module`)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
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
from ml_switcheroo_ir import (
    Codec,
    CodecError,
    Eq,
    Err,
    NonEmpty,
    Ok,
    Result,
    Validation,
)
from zero_jax import numpy as jnp

from zero_flax.nnx.linear import Linear
from zero_flax.nnx.module import merge as nnx_merge
from zero_flax.nnx.module import split as nnx_split
from zero_flax.nnx.rnglib import Rngs
from zero_flax.nnx.state import State
from zero_flax.nnx.variables import Param, RngKey, Variable, VariableBase
from zero_flax.types import Dtype, JaxArray, ensure_array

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
    """Lift a ``zero_jax.numpy.ndarray`` into a canonical ``ml_switcheroo_compiler.Tensor``.

    Args:
        arr: ``JaxArray`` instance from ``zero-jax``.

    Returns:
        ``Ok(CompilerTensor)`` or ``Err(CompilerDomainError)``.
    """
    dt_val = CANONICAL_FLAX_DTYPE_MAP.get(
        str(arr.dtype).strip().lower().removeprefix("dtype."),
        CompilerDType.float32,
    )
    return Ok(ensure_tensor(_compiler_array(arr.tolist(), dtype=dt_val)))


def _compiler_tensor_to_jax_array(
    tensor: CompilerTensor,
) -> Result[CompilerDomainError, JaxArray]:
    """Project a canonical ``ml_switcheroo_compiler.Tensor`` into a ``JaxArray``.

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
    return Ok(jnp.ndarray(tensor))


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
    plat = wire_dev.type.strip().lower()
    if wire_dev.index < 0:
        return Err(
            CodecError(
                path=("device", "index"),
                expected="non-negative device ordinal",
                actual_description=str(wire_dev.index),
                message=f"Negative device ordinal {wire_dev.index}",
            )
        )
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
    seed_ct = ensure_tensor(_compiler_array(key_arr.tolist(), dtype=CompilerDType.int32))
    split_ct = ensure_tensor(_stateless_split(seed_ct, num))
    subkeys = tuple(
        RngKey(ensure_array(jnp.ndarray(split_ct[idx]), dtype="int32"), **rng_key.metadata)
        for idx in range(num)
    )
    return Ok(subkeys)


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
    """Convert a hierarchical ``nnx.State`` into a ``dict[str, TensorTree]`` of ``CompilerTensor``s.

    Args:
        state: ``nnx.State`` extracted via ``nnx.split``.

    Returns:
        Nested dictionary mapping state keys to ``CompilerTensor`` leaves.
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
            dt_val = CANONICAL_FLAX_DTYPE_MAP.get(
                str(arr.dtype).strip().lower().removeprefix("dtype."),
                CompilerDType.float32,
            )
            out[key] = ensure_tensor(_compiler_array(arr.tolist(), dtype=dt_val))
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
    return Ok(rebuilt)


def functionalize_nnx_module(
    module: Linear,
) -> Result[CompilerDomainError, FunctionalizedModule[Linear]]:
    """Decompose an ``nnx.Linear`` module via ``nnx.split`` / ``nnx.merge`` into a ``FunctionalizedModule``.

    Witnesses ``StateParadigm.TREE_MODULE`` by splitting ``module`` into ``(GraphDef, ParamState, BufferState)``,
    converting all stateful leaves through ``ZERO_FLAX_TENSOR_ISO``, and providing pure functional
    execution and lossless reconstruction via ``nnx.merge``.

    Args:
        module: Live ``zero_flax.nnx.Linear`` module instance.

    Returns:
        ``Ok(FunctionalizedModule[Linear])`` or ``Err(CompilerDomainError)``.
    """
    graphdef, param_state, buffer_state = nnx_split(module, Param)
    params_tree = _state_to_tensor_tree(param_state)
    buffers_tree = _state_to_tensor_tree(buffer_state)

    def _reconstruct(
        p_tree: TensorTree,
        b_tree: TensorTree,
    ) -> Result[CompilerDomainError, Linear]:
        """Reconstruct ``nnx.Linear`` from ``p_tree`` and ``b_tree`` via ``nnx.merge``.

        Args:
            p_tree: Trainable parameter ``TensorTree``.
            b_tree: Non-trainable buffer ``TensorTree``.

        Returns:
            ``Ok(Linear)`` reconstructed module or ``Err(CompilerDomainError)``.
        """
        p_state_res = _tensor_tree_to_state(p_tree, param_state, "zero_flax.reconstruct.params")
        if isinstance(p_state_res, Err):
            return p_state_res
        b_state_res = _tensor_tree_to_state(b_tree, buffer_state, "zero_flax.reconstruct.buffers")
        if isinstance(b_state_res, Err):
            return b_state_res
        return Ok(nnx_merge(graphdef, p_state_res.value, b_state_res.value))

    def _pure_forward(
        p_tree: TensorTree,
        b_tree: TensorTree,
        inputs: tuple[CompilerTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute a pure forward pass of ``nnx.Linear`` on ``inputs`` without mutating ``module``.

        Args:
            p_tree: Trainable parameter ``TensorTree``.
            b_tree: Non-trainable buffer ``TensorTree``.
            inputs: Tuple of input ``CompilerTensor`` operands.

        Returns:
            ``Ok((output_tensor, updated_buffers_tree))`` or ``Err(CompilerDomainError)``.
        """
        if not inputs:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_flax.pure_forward",
                    invariant="non_empty_inputs",
                    context="Expected at least one input tensor for Linear forward pass",
                )
            )
        mod_res = _reconstruct(p_tree, b_tree)
        if isinstance(mod_res, Err):
            return mod_res
        x_res = _compiler_tensor_to_jax_array(inputs[0])
        if isinstance(x_res, Err):
            return x_res
        y_jax = mod_res.value(x_res.value)
        y_dt = CANONICAL_FLAX_DTYPE_MAP.get(
            str(y_jax.dtype).strip().lower().removeprefix("dtype."),
            CompilerDType.float32,
        )
        y_ct = ensure_tensor(_compiler_array(y_jax.tolist(), dtype=y_dt))
        _, _, new_buffer_state = nnx_split(mod_res.value, Param)
        return Ok((y_ct, _state_to_tensor_tree(new_buffer_state)))

    return Ok(
        FunctionalizedModule(
            trainable_params=params_tree,
            non_trainable_buffers=buffers_tree,
            pure_forward=_pure_forward,
            reconstruct=_reconstruct,
        )
    )


def _compiler_tensors_equal(lhs: CompilerTensor, rhs: CompilerTensor) -> bool:
    """Compare two ``CompilerTensor`` instances by shape, dtype, and eager values.

    Args:
        lhs: First compiler tensor.
        rhs: Second compiler tensor.

    Returns:
        ``True`` when shape, dtype, and nested list values match.
    """
    return bool(
        lhs.shape == rhs.shape
        and lhs.dtype == rhs.dtype
        and jnp.ndarray(lhs).tolist() == jnp.ndarray(rhs).tolist()
    )


def _jax_arrays_equal(lhs: JaxArray, rhs: JaxArray) -> bool:
    """Compare two ``JaxArray`` instances by shape, canonical dtype, and nested list values.

    Args:
        lhs: First ``JaxArray``.
        rhs: Second ``JaxArray``.

    Returns:
        ``True`` when shape, dtype string, and values match.
    """
    return bool(
        lhs.shape == rhs.shape and str(lhs.dtype) == str(rhs.dtype) and lhs.tolist() == rhs.tolist()
    )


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

ZERO_FLAX_DIALECT_CONTRACT: FrontendDialectContract[
    JaxArray,
    Dtype,
    FlaxDevice,
    Linear,
    RngKey,
] = FrontendDialectContract(
    dialect_name="zero_flax",
    spatial_layout=SpatialLayout.NHWC,
    state_paradigm=StateParadigm.TREE_MODULE,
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
    Linear,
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
    sample_linear = Linear(2, 2, rngs=Rngs(0))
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
    "FlaxDevice",
    "SUPPORTED_FLAX_PLATFORMS",
    "ZERO_FLAX_DEVICE_CODEC",
    "ZERO_FLAX_DEVICE_EQ",
    "ZERO_FLAX_DIALECT_CONTRACT",
    "ZERO_FLAX_DTYPE_CODEC",
    "ZERO_FLAX_DTYPE_EQ",
    "ZERO_FLAX_EQUALITY_WITNESSES",
    "ZERO_FLAX_JAX_ARRAY_EQ",
    "ZERO_FLAX_RNG_KEY_EQ",
    "ZERO_FLAX_RNG_WITNESS",
    "ZERO_FLAX_TENSOR_ISO",
    "build_default_flax_dialect_samples",
    "functionalize_nnx_module",
    "resolve_flax_compiler_dtype_result",
    "verify_zero_flax_dialect_contract",
]
