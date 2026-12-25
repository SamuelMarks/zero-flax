"""Comprehensive tests for the Haskell-inspired algebraic spine (`zero_flax._algebra`).

Covers all 14 `ZeroFlaxDomainError` variants, exhaustive `fold_zero_flax_error`
catamorphisms, `Eq` / `Pretty` / `HashableWitness` / `Monoid` witnesses, validated
`NewType` smart constructors, `ZERO_FLAX_DIALECT_CONTRACT` law verification,
`FrozenTensorArchive` binary state codecs, cumulative `ProvenGraph` pipelines,
and end-to-end multi-`zero-*` (`zero-jax`, `zero-chex`, `zero-optax`, `zero-orbax`)
training and checkpoint verification.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import ml_switcheroo_types
import pytest
import zero_chex
import zero_jax
import zero_optax
import zero_orbax.checkpoint as ocp
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.ops import array as compiler_array
from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_types import (
    ConvKernelLayout,
    DeviceType,
    Err,
    GraphCycleDiagnosticError,
    Invalid,
    LogicalMesh,
    NodeId,
    NonEmpty,
    Ok,
    Ordering,
    PartitionSpec,
    SpatialLayout,
    StateParadigm,
    Valid,
)
from zero_jax import numpy as jnp

import zero_flax
from zero_flax import nnx
from zero_flax._algebra import (
    FILTER_ALL_MONOID,
    FILTER_ANY_MONOID,
    FLOAT_EQ,
    FLOAT_HASH,
    FLOAT_ORD,
    FROZEN_DICT_EQ,
    FROZEN_DICT_HASH,
    FROZEN_DICT_MONOID,
    FROZEN_DICT_PRETTY,
    FROZEN_DICT_PYTREE_TYPECLASS,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    SHAPE_TUPLE_EQ,
    SHAPE_TUPLE_ORD,
    SHARDING_LATTICE,
    STATE_EQ,
    STATE_MERGE_MONOID,
    STATE_PRETTY,
    STATE_PYTREE_TYPECLASS,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    VARIABLE_EQ,
    VARIABLE_PRETTY,
    ZERO_FLAX_CONV_KERNEL_LAYOUT,
    ZERO_FLAX_DEVICE_CODEC,
    ZERO_FLAX_DIALECT_CONTRACT,
    ZERO_FLAX_DTYPE_CODEC,
    ZERO_FLAX_ERROR_EQ,
    ZERO_FLAX_ERROR_PRETTY,
    ZERO_FLAX_RNG_WITNESS,
    ZERO_FLAX_SPATIAL_LAYOUT,
    ZERO_FLAX_STATE_PARADIGM,
    ZERO_FLAX_TENSOR_ISO,
    ActivationResolutionDomainFault,
    BatchExtractionDomainFault,
    BatchZeroFlaxFault,
    CanonicalAxisIndex,
    CompilerUpstreamDomainFault,
    DTypeResolutionDomainFault,
    EinsumEquationDomainFault,
    FilterPartitionDomainFault,
    FlaxDevice,
    HyperparameterDomainFault,
    IrUpstreamDomainFault,
    MeshAxisName,
    PaddingModeDomainFault,
    RngStreamLookupDomainFault,
    ShapeDimensionDomainFault,
    ShardingLatticeElem,
    StateKeyDomainFault,
    Tier0Device,
    Tier0DType,
    TransformTargetDomainFault,
    ZeroFlaxDomainError,
    compile_verified_flax_graph,
    decode_state_archive_bytes,
    encode_state_archive_bytes,
    execute_checked_grain_train_step,
    fold_zero_flax_error,
    format_zero_flax_error,
    freeze_flax_graph,
    functionalize_nnx_module,
    join_partition_specs_on_lattice,
    parse_canonical_axis,
    parse_einsum_equation,
    parse_non_negative_float,
    parse_non_negative_int,
    parse_positive_int,
    parse_rng_collection_name,
    parse_seed_u32,
    parse_unit_interval_float,
    partition_spec_to_lattice_elem,
    prove_flax_graph_acyclic,
    raise_flax_boundary,
    raise_flax_domain_error,
    raise_flax_validation_boundary,
    resolve_flax_compiler_dtype_result,
    state_leaves_all,
    state_leaves_any,
    state_to_frozen_tensor_archive,
    state_to_tree_def,
    thaw_flax_graph,
    to_flax_exception,
    upgrade_flax_graph_schema,
    upgrade_flax_graph_sharding,
    validate_canonical_axis,
    validate_concrete_shape,
    validate_group_divisibility,
    validate_positive_feature_dim,
    validate_positive_steps,
    validate_tensor_shape,
    validate_unit_dropout_rate,
    verify_zero_flax_dialect_contract,
)
from zero_flax.core import FrozenDict
from zero_flax.nnx.state import CheckpointStateDict, GrainIteratorProtocol
from zero_flax.nnx.variables import BatchStat, Param, RngKey, VariableBase
from zero_flax.types import (
    ArrayLike,
    AxisName,
    GrainBatchAdapter,
    GrainRecordProtocol,
    ensure_array,
    sanitize_dtype_str,
)


class _AlgebraRecord:
    """Structural record helper implementing ``GrainRecordProtocol`` for algebraic bridge tests.

    Attributes:
        _metadata: Dictionary storing record index metadata.
        _data: Feature-target payload mapping.
    """

    _metadata: dict[str, int]
    _data: Mapping[str, ArrayLike]

    def __init__(self, index: int, data: Mapping[str, ArrayLike]) -> None:
        """Initialize an ``_AlgebraRecord`` helper.

        Args:
            index: Zero-based record index.
            data: Record payload mapping.
        """
        self._metadata = {"index": index}
        self._data = data

    @property
    def metadata(self) -> dict[str, int]:
        """Return record metadata dictionary.

        Returns:
            Dictionary containing ``"index"``.
        """
        return self._metadata

    @property
    def data(self) -> Mapping[str, ArrayLike]:
        """Return record payload mapping.

        Returns:
            Record ``data`` mapping.
        """
        return self._data


class _AlgebraCheckpointIterator:
    """Structural iterator helper implementing ``GrainIteratorType`` for checkpoint tests.

    Attributes:
        _items: Sequence of mapping records.
        _cursor: Current zero-based cursor offset.
    """

    _items: list[Mapping[str, ArrayLike]]
    _cursor: int

    def __init__(self, items: list[Mapping[str, ArrayLike]]) -> None:
        """Initialize the structural checkpointable iterator.

        Args:
            items: List of mapping records to yield.
        """
        self._items = items
        self._cursor = 0

    def __iter__(self) -> _AlgebraCheckpointIterator:
        """Return ``self`` as an iterator.

        Returns:
            This ``_AlgebraCheckpointIterator`` instance.
        """
        return self

    def __next__(self) -> Mapping[str, ArrayLike]:
        """Yield the next record mapping and advance ``_cursor``.

        Returns:
            Next record mapping.

        Raises:
            StopIteration: When all items have been consumed.
        """
        if self._cursor >= len(self._items):
            raise StopIteration
        item = self._items[self._cursor]
        self._cursor += 1
        return item

    def get_state(self) -> CheckpointStateDict:
        """Serialize the iterator cursor into a ``CheckpointStateDict``.

        Returns:
            Iterator checkpoint state dictionary.
        """
        return {
            "version": 1,
            "last_seen_indices": {"0": self._cursor - 1},
            "last_worker_index": 0,
            "worker_count": 0,
        }

    def set_state(self, state: CheckpointStateDict) -> None:
        """Restore the iterator cursor from ``state``.

        Args:
            state: Checkpoint state dictionary produced by ``get_state()``.
        """
        indices = state.get("last_seen_indices", {})
        self._cursor = int(indices.get("0", -1)) + 1


def test_public_api_does_not_leak_internal_algebra() -> None:
    """Ensure internal `_algebra` symbols do not leak into public `__all__` namespaces."""
    for mod_all in (zero_flax.__all__, zero_flax.nnx.__all__, zero_flax.core.__all__):
        assert "_algebra" not in mod_all
        assert "ZeroFlaxDomainError" not in mod_all
        assert "FlaxDevice" not in mod_all


def test_zero_flax_domain_error_adt_and_boundary_projection() -> None:
    """Verify all 14 ZeroFlaxDomainError variants, catamorphism, Eq/Pretty, and exception projection."""
    ir_err = IrUpstreamDomainFault(
        GraphCycleDiagnosticError(cycle_nodes=(NodeId("n0"),), message="cycle")
    )
    comp_err = CompilerUpstreamDomainFault(
        InvariantViolationFault(subsystem="zf", invariant="inv", context="ctx")
    )
    dt_err = DTypeResolutionDomainFault(raw_dtype="bad_dt", detail="Unsupported dtype: 'bad_dt'")
    act_err = ActivationResolutionDomainFault(activation_name="unknown_act")
    shp_err = ShapeDimensionDomainFault(
        operation="Linear",
        expected="(..., 4)",
        actual_shape=(2, 3),
        detail="Shape mismatch",
    )
    hp_err = HyperparameterDomainFault(
        layer_name="Dropout",
        param_name="rate",
        actual_repr="1.5",
        constraint="[0, 1]",
        detail="Invalid rate",
    )
    pad_err = PaddingModeDomainFault(
        operation="Conv",
        padding_repr="'WEIRD'",
        detail="Unsupported padding",
    )
    ein_err = EinsumEquationDomainFault(equation="abc", detail="Missing comma")
    sk_err = StateKeyDomainFault(
        key="bad_k",
        container_name="Linear",
        reason="unknown",
        detail="Unknown key",
    )
    flt_err = FilterPartitionDomainFault(detail="Empty filter list")
    rng_err = RngStreamLookupDomainFault(stream_name="missing", detail="Missing stream")
    tt_type_err = TransformTargetDomainFault(
        transform_name="Jit",
        target_repr="123",
        detail="Not callable",
        is_type_error=True,
    )
    tt_val_err = TransformTargetDomainFault(
        transform_name="Vmap",
        target_repr="3",
        detail="Axis mismatch",
        is_type_error=False,
    )
    be_err = BatchExtractionDomainFault(expected_keys=("x", "y"), detail="Missing x/y")
    batch_err = BatchZeroFlaxFault(errors=NonEmpty(head=dt_err, tail=(shp_err,)))

    all_variants: tuple[ZeroFlaxDomainError, ...] = (
        ir_err,
        comp_err,
        dt_err,
        act_err,
        shp_err,
        hp_err,
        pad_err,
        ein_err,
        sk_err,
        flt_err,
        rng_err,
        tt_type_err,
        tt_val_err,
        be_err,
        batch_err,
    )
    for variant in all_variants:
        assert ZERO_FLAX_ERROR_EQ.eq(variant, variant)
        rendered = ZERO_FLAX_ERROR_PRETTY.render(variant)
        assert rendered == format_zero_flax_error(variant)
        assert len(rendered) > 0
        exc = to_flax_exception(variant)
        assert isinstance(exc, (ValueError, TypeError, KeyError))

    assert not ZERO_FLAX_ERROR_EQ.eq(dt_err, act_err)
    assert isinstance(to_flax_exception(sk_err), KeyError)
    assert isinstance(to_flax_exception(rng_err), KeyError)
    assert isinstance(to_flax_exception(be_err), KeyError)
    assert isinstance(to_flax_exception(tt_type_err), TypeError)
    assert isinstance(to_flax_exception(tt_val_err), ValueError)

    tag = fold_zero_flax_error(
        batch_err,
        on_ir=lambda _: "ir",
        on_compiler=lambda _: "comp",
        on_dtype=lambda _: "dt",
        on_activation=lambda _: "act",
        on_shape=lambda _: "shp",
        on_hyperparam=lambda _: "hp",
        on_padding=lambda _: "pad",
        on_einsum=lambda _: "ein",
        on_state_key=lambda _: "sk",
        on_filter=lambda _: "flt",
        on_rng_lookup=lambda _: "rng",
        on_transform_target=lambda _: "tt",
        on_batch_extract=lambda _: "be",
        on_batch=lambda _: "batch",
    )
    assert tag == "batch"

    assert raise_flax_boundary(Ok(42)) == 42
    with pytest.raises(ValueError, match="Unsupported dtype"):
        raise_flax_boundary(Err(dt_err))
    with pytest.raises(KeyError):
        raise_flax_domain_error(sk_err)

    assert raise_flax_validation_boundary(Valid("ok")) == "ok"
    with pytest.raises(ValueError, match="Unsupported dtype"):
        raise_flax_validation_boundary(Invalid(NonEmpty(head=dt_err)))


def test_validated_newtype_identifiers_and_smart_constructors() -> None:
    """Verify all validated NewType smart constructors, bool rejection, and NonEmpty accumulation."""
    pos_ok = validate_positive_feature_dim(8, "Linear")
    assert isinstance(pos_ok, Ok) and int(pos_ok.value) == 8
    assert isinstance(validate_positive_feature_dim(0, "Linear"), Err)
    assert isinstance(validate_positive_feature_dim(True, "Linear"), Err)

    grp_ok = validate_group_divisibility(12, 4, "GroupNorm")
    assert isinstance(grp_ok, Ok) and int(grp_ok.value) == 4
    assert isinstance(validate_group_divisibility(12, 0, "GroupNorm"), Err)
    assert isinstance(validate_group_divisibility(12, 0, "GroupNorm", custom_detail="bad gs"), Err)
    assert isinstance(validate_group_divisibility(12, 5, "GroupNorm"), Err)
    assert isinstance(validate_group_divisibility(12, 5, "GroupNorm", custom_detail="not div"), Err)
    assert isinstance(validate_group_divisibility(True, 1, "GroupNorm"), Err)

    step_ok = validate_positive_steps(3)
    assert isinstance(step_ok, Ok) and int(step_ok.value) == 3
    assert isinstance(validate_positive_steps(0), Err)
    assert isinstance(validate_positive_steps(True), Err)

    rate_ok = validate_unit_dropout_rate(0.25)
    assert isinstance(rate_ok, Ok) and float(rate_ok.value) == 0.25
    assert isinstance(validate_unit_dropout_rate(True), Err)
    assert isinstance(validate_unit_dropout_rate(-0.1), Err)
    assert isinstance(validate_unit_dropout_rate(1.5), Err)
    assert isinstance(validate_unit_dropout_rate(float("nan")), Err)

    ax_ok = validate_canonical_axis(-1, 3)
    assert isinstance(ax_ok, Ok) and int(ax_ok.value) == 2
    assert isinstance(validate_canonical_axis(True, 3), Err)
    assert isinstance(validate_canonical_axis(0, 0), Err)
    assert isinstance(validate_canonical_axis(5, 3), Err)
    assert isinstance(validate_canonical_axis(-4, 3), Err)

    shp_ok = validate_tensor_shape((2, 0, 4))
    assert isinstance(shp_ok, Valid) and tuple(shp_ok.value) == (2, 0, 4)
    shp_bad = validate_tensor_shape((-1, True, 3))
    assert isinstance(shp_bad, Invalid)
    assert len(shp_bad.errors.to_tuple()) == 2

    ein_ok = parse_einsum_equation("ab,bc->ac")
    assert isinstance(ein_ok, Ok) and ein_ok.value[0] == "ab,bc->ac"
    ein_implicit = parse_einsum_equation("abc->abd")
    assert isinstance(ein_implicit, Ok) and ein_implicit.value[0] == "abc,cd->abd"
    ein_no_arrow = parse_einsum_equation("ab,bc")
    assert isinstance(ein_no_arrow, Ok) and ein_no_arrow.value[0] == "ab,bc"
    assert isinstance(parse_einsum_equation("   "), Err)
    assert isinstance(parse_einsum_equation("abc"), Err)

    rng_name_ok = parse_rng_collection_name(" dropout ")
    assert isinstance(rng_name_ok, Ok) and str(rng_name_ok.value) == "dropout"
    assert isinstance(parse_rng_collection_name("   "), Err)

    assert CanonicalAxisIndex is ml_switcheroo_types.CanonicalAxisIndex
    assert MeshAxisName is ml_switcheroo_types.MeshAxisName
    assert str(AxisName("batch")) == "batch"
    assert str(MeshAxisName("data")) == "data"

    p_pos = parse_positive_int(4)
    assert isinstance(p_pos, Ok) and int(p_pos.value) == 4
    assert isinstance(parse_positive_int(0), Err)
    p_nonneg = parse_non_negative_int(0)
    assert isinstance(p_nonneg, Ok) and int(p_nonneg.value) == 0
    p_nnf = parse_non_negative_float(1.5)
    assert isinstance(p_nnf, Ok) and float(p_nnf.value) == 1.5
    p_unit = parse_unit_interval_float(0.5)
    assert isinstance(p_unit, Ok) and float(p_unit.value) == 0.5
    p_axis = parse_canonical_axis(-1, 4)
    assert isinstance(p_axis, Ok) and int(p_axis.value) == 3
    p_seed = parse_seed_u32(42)
    assert isinstance(p_seed, Ok) and int(p_seed.value) == 42
    assert isinstance(parse_seed_u32(-1), Err)
    v_shape = validate_concrete_shape((2, 3, 4))
    assert isinstance(v_shape, Valid) and tuple(int(d) for d in v_shape.value) == (2, 3, 4)

    nan_val = float("nan")
    assert FLOAT_EQ.eq(nan_val, nan_val)
    assert FLOAT_ORD.compare(-0.0, 0.0) == Ordering.EQ
    assert FLOAT_ORD.compare(1.0, nan_val) == Ordering.LT
    assert isinstance(FLOAT_HASH.hash_value(nan_val), int)
    assert SHAPE_TUPLE_EQ.eq((2, 4), (2, 4))
    assert SHAPE_TUPLE_ORD.compare((2, 3), (2, 4)) == Ordering.LT


def test_frontend_dialect_contract_laws_and_error_branches() -> None:
    """Verify ZERO_FLAX_DIALECT_CONTRACT passes all 5 law axes and handles invalid inputs."""
    law_val = verify_zero_flax_dialect_contract()
    assert isinstance(law_val, Valid)
    assert ZERO_FLAX_DIALECT_CONTRACT.dialect_name == "zero_flax"
    assert ZERO_FLAX_SPATIAL_LAYOUT == SpatialLayout.NHWC
    assert ZERO_FLAX_CONV_KERNEL_LAYOUT == ConvKernelLayout.HWIO
    assert ZERO_FLAX_STATE_PARADIGM == StateParadigm.TREE_MODULE
    assert sanitize_dtype_str(Tier0DType.float32) == "float32"

    assert isinstance(resolve_flax_compiler_dtype_result("float32"), Ok)
    assert isinstance(resolve_flax_compiler_dtype_result("not_a_dtype"), Err)

    str_ct = ensure_tensor(compiler_array(["a", "b"], dtype=CompilerDType.string))
    assert isinstance(ZERO_FLAX_TENSOR_ISO.from_target(str_ct), Err)
    assert isinstance(ZERO_FLAX_DTYPE_CODEC.decode(CompilerDType.string), Err)

    encoded_gpu_dev = ZERO_FLAX_DEVICE_CODEC.encode(FlaxDevice("gpu", 1))
    assert encoded_gpu_dev == CompilerDevice("gpu", 1)
    assert isinstance(encoded_gpu_dev, Tier0Device)
    neg_dev = CompilerDevice.model_construct(device_type=DeviceType.CPU, index=-1)
    assert isinstance(ZERO_FLAX_DEVICE_CODEC.decode(neg_dev), Err)
    assert isinstance(ZERO_FLAX_DEVICE_CODEC.decode(CompilerDevice("quantum", 0)), Err)

    bad_rng = RngKey(ensure_array([1, 2, 3], dtype="int32"))
    assert isinstance(ZERO_FLAX_RNG_WITNESS.split_key(bad_rng, 2), Err)
    assert isinstance(
        ZERO_FLAX_RNG_WITNESS.split_key(RngKey(ensure_array([0, 1], dtype="int32")), 0), Err
    )
    assert isinstance(ZERO_FLAX_RNG_WITNESS.to_canonical_seed(bad_rng), Err)
    bad_seed_ct = ensure_tensor(compiler_array([1, 2, 3], dtype=CompilerDType.int32))
    assert isinstance(ZERO_FLAX_RNG_WITNESS.from_canonical_seed(bad_seed_ct), Err)
    str_seed_ct = ensure_tensor(compiler_array(["x", "y"], dtype=CompilerDType.string))
    assert isinstance(ZERO_FLAX_RNG_WITNESS.from_canonical_seed(str_seed_ct), Err)

    lin = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
    lin.register_child("sub", nnx.Linear(3, 2, use_bias=False, rngs=nnx.Rngs(1)))
    lin.register_variable("running_count", BatchStat(ensure_array([1.0, 2.0])))
    lin.register_variable("empty_var", BatchStat(None))
    lin.register_variable("label_var", BatchStat("tag"))

    func_res = functionalize_nnx_module(lin)
    assert isinstance(func_res, Ok)
    fm = func_res.value
    rebuilt_res = fm.reconstruct(fm.trainable_params, fm.non_trainable_buffers)
    assert isinstance(rebuilt_res, Ok)
    assert isinstance(fm.pure_forward(fm.trainable_params, fm.non_trainable_buffers, ()), Err)
    assert isinstance(fm.pure_forward(str_ct, fm.non_trainable_buffers, (str_ct,)), Err)
    assert isinstance(
        fm.pure_forward(fm.trainable_params, fm.non_trainable_buffers, (str_ct,)), Err
    )
    assert isinstance(fm.reconstruct(str_ct, fm.non_trainable_buffers), Err)
    assert isinstance(fm.reconstruct(fm.trainable_params, str_ct), Err)
    assert isinstance(
        fm.reconstruct({"kernel": {"bad_leaf": str_ct}}, fm.non_trainable_buffers),
        Err,
    )
    assert isinstance(fm.trainable_params, Mapping)
    assert isinstance(
        fm.reconstruct(
            {**dict(fm.trainable_params), "sub": {"kernel": str_ct}},
            fm.non_trainable_buffers,
        ),
        Err,
    )
    assert isinstance(
        fm.reconstruct(
            {"extra_param": ensure_tensor(compiler_array([1.0], dtype=CompilerDType.float32))},
            fm.non_trainable_buffers,
        ),
        Err,
    )
    assert isinstance(
        fm.reconstruct({"kernel": str_ct}, fm.non_trainable_buffers),
        Err,
    )


def test_monoids_equality_witnesses_and_archive_codecs() -> None:
    """Verify Monoid laws, Eq/Hash/Pretty witnesses, leaf folds, and FrozenTensorArchive codecs."""
    s_empty = STATE_MERGE_MONOID.empty()
    s1 = nnx.State({"a": Param(ensure_array([1.0, 2.0])), "sub": nnx.State({"k": BatchStat(3)})})
    s2 = nnx.State({"b": Param(ensure_array([4.0])), "sub": nnx.State({"m": BatchStat(5)})})
    s12 = STATE_MERGE_MONOID.semigroup.combine(s1, s2)
    assert STATE_EQ.eq(STATE_MERGE_MONOID.semigroup.combine(s_empty, s1), s1)
    assert STATE_EQ.eq(STATE_MERGE_MONOID.semigroup.combine(s1, s_empty), s1)
    assert not STATE_EQ.eq(s1, s2)
    assert not STATE_EQ.eq(
        s1, nnx.State({"a": Param(ensure_array([9.0, 2.0])), "sub": nnx.State({"k": BatchStat(3)})})
    )
    assert not STATE_EQ.eq(
        nnx.State({"raw": ensure_array([1.0])}),
        nnx.State({"raw": ensure_array([2.0])}),
    )
    assert STATE_EQ.eq(
        nnx.State({"raw": ensure_array([1.0]), "n": 7}),
        nnx.State({"raw": ensure_array([1.0]), "n": 7}),
    )
    assert not STATE_EQ.eq(nnx.State({"n": 7}), nnx.State({"n": 8}))
    assert not STATE_EQ.eq(
        nnx.State({"sub": nnx.State({"k": BatchStat(3)})}),
        nnx.State({"sub": nnx.State({"k": BatchStat(9)})}),
    )
    assert "State" in STATE_PRETTY.render(s12) or "Param" in STATE_PRETTY.render(s12)

    fd_empty = FROZEN_DICT_MONOID.empty()
    fd1 = FrozenDict(
        {"w": Param(ensure_array([1.0])), "nested": {"x": ensure_array([2.0]), "s": 1}}
    )
    fd2 = FrozenDict({"b": 3})
    fd12 = FROZEN_DICT_MONOID.semigroup.combine(fd1, fd2)
    assert FROZEN_DICT_EQ.eq(FROZEN_DICT_MONOID.semigroup.combine(fd_empty, fd1), fd1)
    assert FROZEN_DICT_HASH.hash_value(fd1) == hash(fd1)
    assert "nested" in FROZEN_DICT_PRETTY.render(fd12)
    assert not FROZEN_DICT_EQ.eq(fd1, fd2)
    assert not FROZEN_DICT_EQ.eq(
        FrozenDict({"w": Param(ensure_array([1.0]))}),
        FrozenDict({"w": Param(ensure_array([5.0]))}),
    )
    assert not FROZEN_DICT_EQ.eq(
        FrozenDict({"nested": {"x": ensure_array([2.0])}}),
        FrozenDict({"nested": {"x": ensure_array([9.0])}}),
    )
    assert not FROZEN_DICT_EQ.eq(FrozenDict({"s": 1}), FrozenDict({"s": 2}))

    p1 = Param(ensure_array([1.0]))
    p2 = Param(ensure_array([1.0]))
    vb1 = VariableBase(tag="a")
    vb2 = VariableBase(tag="a")
    assert VARIABLE_EQ.eq(p1, p2)
    assert VARIABLE_EQ.eq(vb1, vb2)
    assert "Param" in VARIABLE_PRETTY.render(p1)

    f_all = FILTER_ALL_MONOID.mconcat([nnx.OfType(Param), nnx.PathContains("a")])
    f_any = FILTER_ANY_MONOID.mconcat([nnx.OfType(BatchStat), nnx.PathContains("b")])
    assert f_all(("a",), p1)
    assert not f_all(("b",), p1)
    assert f_any(("b",), p1)

    rich_state = nnx.State(
        {
            "w": Param(ensure_array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")),
            "scalar": Param(5.0),
            "raw_arr": ensure_array([7.0, 8.0], dtype="float32"),
            "label": BatchStat("meta_str"),
            "base_only": VariableBase(info="x"),
        }
    )
    assert not state_leaves_all(rich_state, lambda v: v is not None)
    assert state_leaves_any(rich_state, lambda v: isinstance(v, str))

    archive = state_to_frozen_tensor_archive(rich_state)
    assert len(archive.entries) == 3
    wire_bytes = encode_state_archive_bytes(rich_state)
    decoded_res = decode_state_archive_bytes(wire_bytes, rich_state)
    assert isinstance(decoded_res, Ok)
    assert STATE_EQ.eq(decoded_res.value, rich_state)

    assert isinstance(decode_state_archive_bytes(b"corrupt_archive_bytes", rich_state), Err)
    mismatched_tmpl = nnx.State({"w": Param(ensure_array([1.0, 2.0, 3.0], dtype="float32"))})
    assert isinstance(decode_state_archive_bytes(wire_bytes, mismatched_tmpl), Err)

    state_children, state_aux = STATE_PYTREE_TYPECLASS.flatten_fn(s12)
    rebuilt_s12 = STATE_PYTREE_TYPECLASS.unflatten_fn(state_aux, state_children)
    assert STATE_EQ.eq(rebuilt_s12, s12)
    empty_children, empty_aux = STATE_PYTREE_TYPECLASS.flatten_fn(s_empty)
    assert STATE_EQ.eq(STATE_PYTREE_TYPECLASS.unflatten_fn(empty_aux, empty_children), s_empty)
    assert STATE_EQ.eq(STATE_PYTREE_TYPECLASS.unflatten_fn(None, ()), s_empty)

    fd_children, fd_aux = FROZEN_DICT_PYTREE_TYPECLASS.flatten_fn(fd12)
    rebuilt_fd12 = FROZEN_DICT_PYTREE_TYPECLASS.unflatten_fn(fd_aux, fd_children)
    assert FROZEN_DICT_EQ.eq(rebuilt_fd12, fd12)
    empty_fd_children, empty_fd_aux = FROZEN_DICT_PYTREE_TYPECLASS.flatten_fn(fd_empty)
    assert FROZEN_DICT_EQ.eq(
        FROZEN_DICT_PYTREE_TYPECLASS.unflatten_fn(empty_fd_aux, empty_fd_children),
        fd_empty,
    )
    assert FROZEN_DICT_EQ.eq(FROZEN_DICT_PYTREE_TYPECLASS.unflatten_fn(None, ()), fd_empty)

    tdef_1 = state_to_tree_def(s12)
    tdef_2 = state_to_tree_def(rebuilt_s12)
    tdef_empty = state_to_tree_def(s_empty)
    assert TREE_DEF_EQ.eq(tdef_1, tdef_2)
    assert not TREE_DEF_EQ.eq(tdef_1, tdef_empty)
    assert TREE_DEF_HASH.hash_value(tdef_1) == TREE_DEF_HASH.hash_value(tdef_2)
    assert "TreeDef(State" in TREE_DEF_PRETTY.render(tdef_1)

    assert partition_spec_to_lattice_elem(None) == ShardingLatticeElem.bottom()
    assert partition_spec_to_lattice_elem(PartitionSpec(())) == ShardingLatticeElem.bottom()
    assert partition_spec_to_lattice_elem(PartitionSpec((0,))) == ShardingLatticeElem.from_axes(
        ("0",)
    )
    assert partition_spec_to_lattice_elem(PartitionSpec((("x", "y"),))) == ShardingLatticeElem.top()
    joined_same = join_partition_specs_on_lattice(
        PartitionSpec(("data", None)),
        PartitionSpec((None, "model")),
    )
    assert joined_same == ShardingLatticeElem.from_axes(("data", "model"))
    joined_conflict = join_partition_specs_on_lattice(
        PartitionSpec(("data",)),
        PartitionSpec(("model",)),
    )
    assert joined_conflict == SHARDING_LATTICE.top()


def test_proven_graph_pipeline_and_frozen_graph() -> None:
    """Verify acyclic, canonical optimize, schema, sharding, and FrozenLogicalGraph pipelines."""
    mesh = LogicalMesh(shape={"data": 1})
    valid_graph = LogicalGraph(name="flax_mlp", mesh=mesh)
    valid_graph.nodes["x"] = LogicalNode(
        id="x",
        op_type="Input",
        inputs=[],
        shape_metadata=(2, 2),
        sharding=PartitionSpec(("data", None)),
    )
    valid_graph.nodes["out"] = LogicalNode(
        id="out",
        op_type="Relu",
        inputs=["x"],
        shape_metadata=(2, 2),
        sharding=PartitionSpec(("data", None)),
    )
    valid_graph.outputs.append("out")

    compiled = compile_verified_flax_graph(valid_graph)
    assert isinstance(compiled, Ok)

    frozen = freeze_flax_graph(compiled.value.thaw())
    assert FROZEN_LOGICAL_GRAPH_EQ.eq(frozen, frozen)
    assert isinstance(FROZEN_LOGICAL_GRAPH_HASH.hash_value(frozen), int)
    thawed = thaw_flax_graph(frozen)
    assert thawed.name == "flax_mlp"

    cyclic_graph = LogicalGraph(name="cyclic")
    cyclic_graph.nodes["a"] = LogicalNode(id="a", op_type="Relu", inputs=["b"], shape_metadata=(2,))
    cyclic_graph.nodes["b"] = LogicalNode(id="b", op_type="Relu", inputs=["a"], shape_metadata=(2,))
    assert isinstance(prove_flax_graph_acyclic(cyclic_graph), Err)
    assert isinstance(compile_verified_flax_graph(cyclic_graph), Err)

    bad_schema_graph = LogicalGraph(name="bad_schema")
    bad_schema_graph.nodes["n0"] = LogicalNode(
        id="n0",
        op_type="CompletelyNonExistentOpKindXYZ",
        inputs=[],
    )
    bad_schema_graph.outputs.append("n0")
    acyc_bad_schema = prove_flax_graph_acyclic(bad_schema_graph)
    assert isinstance(acyc_bad_schema, Ok)
    assert isinstance(upgrade_flax_graph_schema(acyc_bad_schema.value), Err)
    assert isinstance(compile_verified_flax_graph(bad_schema_graph), Err)

    bad_sharding_graph = LogicalGraph(
        name="bad_sharding",
        mesh=LogicalMesh(shape={"x": 2, "y": 2}),
    )
    bad_sharding_graph.nodes["in0"] = LogicalNode(
        id="in0",
        op_type="Input",
        inputs=[],
        shape_metadata=(2,),
        sharding=PartitionSpec(("x",)),
    )
    bad_sharding_graph.nodes["out"] = LogicalNode(
        id="out",
        op_type="Relu",
        inputs=["in0"],
        shape_metadata=(2,),
        sharding=PartitionSpec(("y",)),
    )
    bad_sharding_graph.outputs.append("out")
    acyc_bad_sh = prove_flax_graph_acyclic(bad_sharding_graph)
    assert isinstance(acyc_bad_sh, Ok)
    schema_ok = upgrade_flax_graph_schema(acyc_bad_sh.value)
    assert isinstance(schema_ok, Ok)
    assert isinstance(upgrade_flax_graph_sharding(schema_ok.value), Err)
    assert isinstance(compile_verified_flax_graph(bad_sharding_graph), Err)


def test_multi_zero_grain_chex_jax_optax_orbax_bridge(tmp_path: Path) -> None:
    """Verify execute_checked_grain_train_step and GrainBatchAdapter across sibling zero-* libs.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    assert ensure_array(None).shape == ()
    adapter = GrainBatchAdapter(feature_key="x", target_key="y", dtype="float32")
    assert adapter.iter_feature_target_batches([]) == []
    batches = adapter.iter_feature_target_batches(
        [{"x": [1.0, 2.0], "y": [3.0]}, {"x": [4.0, 5.0], "y": [6.0]}],
        batch_size=2,
    )
    assert len(batches) == 1
    assert batches[0][0].shape == (2, 2)
    assert batches[0][1].shape == (2, 1)

    single_batches = adapter.iter_feature_target_batches(
        [{"x": [1.0, 2.0], "y": [3.0]}, {"x": [4.0, 5.0], "y": [6.0]}],
        batch_size=1,
    )
    assert len(single_batches) == 2

    rec = _AlgebraRecord(index=0, data={"x": [1.0, 2.0], "y": [3.0]})
    assert isinstance(rec, GrainRecordProtocol)
    assert rec.metadata["index"] == 0
    rx, ry = adapter.to_feature_target_pair(rec)
    assert rx.shape == (2,) and ry.shape == (1,)

    it = _AlgebraCheckpointIterator([{"x": [1.0, 2.0], "y": [3.0]}])
    assert isinstance(it, GrainIteratorProtocol)
    assert iter(it) is it
    first_item = next(it)
    assert "x" in first_item
    saved_it_state = it.get_state()
    with pytest.raises(StopIteration):
        _ = next(it)
    it.set_state(saved_it_state)
    assert it.get_state() == saved_it_state

    with pytest.raises(KeyError):
        adapter.to_feature_target_pair({"x": [1.0, 2.0]})

    model = nnx.Linear(2, 1, rngs=nnx.Rngs(0))
    assert model.kernel.value.dtype == CompilerDType.float32
    assert ensure_array([1.0, 2.0], dtype="float64").dtype == CompilerDType.float64
    opt = nnx.Optimizer(model, zero_optax.adam(1e-2))

    assert isinstance(execute_checked_grain_train_step(model, opt, []), Err)
    assert isinstance(execute_checked_grain_train_step(model, opt, [{"x": [1.0, 2.0]}]), Err)
    assert isinstance(
        execute_checked_grain_train_step(model, opt, [{"x": [1.0, 2.0, 3.0], "y": [1.0]}]),
        Err,
    )

    ckpt_dir = tmp_path / "checked_step_ckpt"
    records = [
        {"x": [1.0, 0.5], "y": [2.0]},
        {"x": [0.5, 1.5], "y": [3.0]},
    ]
    step_no_ckpt = execute_checked_grain_train_step(model, opt, records, checkpoint_dir=None)
    assert isinstance(step_no_ckpt, Ok)
    step_res = execute_checked_grain_train_step(model, opt, records, checkpoint_dir=ckpt_dir)
    assert isinstance(step_res, Ok)
    zero_chex.assert_trees_all_finite(step_res.value)
    assert int(jnp.asarray(opt.step.value).item()) == 2
    assert zero_jax is not None and ocp is not None
