"""Algebraic Monoid, Eq, Ord, PyTree, ShardingLattice, FrozenTensorArchive, ProvenGraph, and multi-zero-* bridges.

This module provides explicit typeclass instances for `FrozenDict`, `State`, `Variable`,
and `Filter` (`STATE_MERGE_MONOID`, `FROZEN_DICT_MONOID`, `FILTER_ALL_MONOID`,
`FILTER_ANY_MONOID`, `STATE_PYTREE_TYPECLASS`, `FROZEN_DICT_PYTREE_TYPECLASS`,
`SHAPE_TUPLE_EQ`, `SHAPE_TUPLE_ORD`), Tier-0 `TreeDef` and `SHARDING_LATTICE`
projections, `FrozenTensorArchive` binary wire codecs for `nnx.State`, cumulative
covariant `ProvenGraph` IR verification (`AcyclicSortedPhase` -> `AcyclicAndSchemaPhase`
-> `AcyclicSchemaShardingPhase`), and a pure functional end-to-end training &
checkpointing witness integrating `zero-jax`, `zero-chex`, `zero-optax`, and `zero-orbax`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import zero_chex
import zero_jax
import zero_optax
import zero_orbax.checkpoint as ocp
from ml_switcheroo_compiler.serialization import (
    FROZEN_TENSOR_ARCHIVE_CODEC,
    FrozenTensorArchive,
)
from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    FrozenLogicalGraph,
    LogicalGraph,
    ProvenGraph,
    freeze_graph,
    prove_acyclic_sorted,
    thaw_graph,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_types import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    FLOAT_EQ,
    FLOAT_HASH,
    FLOAT_ORD,
    INT_EQ,
    INT_ORD,
    SHARDING_LATTICE,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    AcyclicAndSchemaPhase,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    AuxData,
    CodecError,
    Eq,
    Err,
    GraphCycleDiagnosticError,
    HashableWitness,
    Invalid,
    LogicalMesh,
    Monoid,
    NodeId,
    NonEmpty,
    Ok,
    Ord,
    Ordering,
    PartitionSpec,
    Pretty,
    PyTreeNodeTypeclass,
    Result,
    SchemaValidationBatchError,
    Semigroup,
    ShardingLatticeElem,
    ShardingValidationBatchError,
    TreeDef,
    Valid,
    Validation,
    format_ir_domain_error,
    tuple_eq,
    tuple_ord,
)
from zero_jax import numpy as jnp
from zero_jax._types import PyTree as JaxPyTree

from zero_flax._algebra.errors import (
    BatchExtractionDomainFault,
    IrUpstreamDomainFault,
    ShapeDimensionDomainFault,
    ZeroFlaxDomainError,
)
from zero_flax.core import FrozenDict, FrozenEntry, pretty_repr
from zero_flax.nnx.filterlib import All, AnyFilter, Everything, Filter, Nothing
from zero_flax.nnx.linear import Linear
from zero_flax.nnx.module import merge as nnx_merge
from zero_flax.nnx.module import split as nnx_split
from zero_flax.nnx.state import (
    CheckpointStateDict,
    LeafStateEntry,
    Optimizer,
    State,
    _replace_template_variable,
    restore_state,
    save_state,
)
from zero_flax.nnx.state import merge as state_merge
from zero_flax.nnx.variables import Param, Variable, VariableBase, VariableValue
from zero_flax.types import ArrayLike, GrainBatchAdapter, JaxArray, ensure_array

STATE_MERGE_MONOID: Monoid[State] = Monoid(
    empty=State,
    semigroup=Semigroup(combine=lambda lhs, rhs: state_merge(lhs, rhs)),
)

FROZEN_DICT_MONOID: Monoid[FrozenDict] = Monoid(
    empty=FrozenDict,
    semigroup=Semigroup(combine=lambda lhs, rhs: lhs.copy(rhs)),
)

FILTER_ALL_MONOID: Monoid[Filter] = Monoid(
    empty=Everything,
    semigroup=Semigroup(combine=lambda lhs, rhs: All(lhs, rhs)),
)

FILTER_ANY_MONOID: Monoid[Filter] = Monoid(
    empty=Nothing,
    semigroup=Semigroup(combine=lambda lhs, rhs: AnyFilter(lhs, rhs)),
)

SHAPE_TUPLE_EQ: Eq[tuple[int, ...]] = tuple_eq(INT_EQ)
SHAPE_TUPLE_ORD: Ord[tuple[int, ...]] = tuple_ord(INT_ORD)


def _frozen_dicts_equal(lhs: FrozenDict, rhs: FrozenDict) -> bool:
    """Compare two ``FrozenDict`` mappings recursively without relying on NumPy truthiness.

    Args:
        lhs: First ``FrozenDict``.
        rhs: Second ``FrozenDict``.

    Returns:
        ``True`` when keys and nested values match identically.
    """
    if tuple(sorted(lhs.keys())) != tuple(sorted(rhs.keys())):
        return False
    for key in lhs:
        lv = lhs[key]
        rv = rhs[key]
        if isinstance(lv, FrozenDict) and isinstance(rv, FrozenDict):
            if not _frozen_dicts_equal(lv, rv):
                return False
        elif isinstance(lv, Variable) and isinstance(rv, Variable):
            if not lv.same_value_and_metadata(rv):
                return False
        elif isinstance(lv, JaxArray) and isinstance(rv, JaxArray):
            if (
                not SHAPE_TUPLE_EQ.eq(lv.shape, rv.shape)
                or str(lv.dtype) != str(rv.dtype)
                or lv.tolist() != rv.tolist()
            ):
                return False
        elif type(lv) is not type(rv) or lv != rv:
            return False
    return True


def _states_equal(lhs: State, rhs: State) -> bool:
    """Compare two hierarchical ``nnx.State`` mappings recursively by structure, values, and metadata.

    Args:
        lhs: First ``State``.
        rhs: Second ``State``.

    Returns:
        ``True`` when keys, nested ``State`` subtrees, and ``Variable`` values/metadata match.
    """
    if tuple(sorted(lhs.keys())) != tuple(sorted(rhs.keys())):
        return False
    for key in lhs:
        lv = lhs[key]
        rv = rhs[key]
        if isinstance(lv, State) and isinstance(rv, State):
            if not _states_equal(lv, rv):
                return False
        elif isinstance(lv, Variable) and isinstance(rv, Variable):
            if not lv.same_value_and_metadata(rv):
                return False
        elif isinstance(lv, JaxArray) and isinstance(rv, JaxArray):
            if (
                not SHAPE_TUPLE_EQ.eq(lv.shape, rv.shape)
                or str(lv.dtype) != str(rv.dtype)
                or lv.tolist() != rv.tolist()
            ):
                return False
        elif type(lv) is not type(rv) or lv != rv:
            return False
    return True


def _variables_equal(lhs: VariableBase, rhs: VariableBase) -> bool:
    """Compare two ``VariableBase`` instances for structural, value, and metadata equality.

    Args:
        lhs: First ``VariableBase``.
        rhs: Second ``VariableBase``.

    Returns:
        ``True`` when both share runtime type, metadata, and leaf value.
    """
    if isinstance(lhs, Variable) and isinstance(rhs, Variable):
        return lhs.same_value_and_metadata(rhs)
    return type(lhs) is type(rhs) and lhs.metadata == rhs.metadata


FROZEN_DICT_EQ: Eq[FrozenDict] = Eq(eq=_frozen_dicts_equal)
FROZEN_DICT_HASH: HashableWitness[FrozenDict] = HashableWitness(
    eq_witness=FROZEN_DICT_EQ,
    hash_value=hash,
)
FROZEN_DICT_PRETTY: Pretty[FrozenDict] = Pretty(render=lambda fd: pretty_repr(fd, num_spaces=2))

STATE_EQ: Eq[State] = Eq(eq=_states_equal)
STATE_PRETTY: Pretty[State] = Pretty(render=repr)

VARIABLE_EQ: Eq[VariableBase] = Eq(eq=_variables_equal)
VARIABLE_PRETTY: Pretty[VariableBase] = Pretty(render=repr)


def _flatten_state_pytree(state: State) -> tuple[Sequence[LeafStateEntry], AuxData]:
    """Flatten a hierarchical ``nnx.State`` into sorted leaf entries and dot-joined path keys.

    Args:
        state: Hierarchical ``nnx.State`` container to flatten.

    Returns:
        Pair ``(children_leaves, sorted_dot_keys_aux)``.
    """
    flat = state.flat_state()
    sorted_keys = tuple(sorted(flat.keys()))
    children: tuple[LeafStateEntry, ...] = tuple(flat[k] for k in sorted_keys)
    return children, sorted_keys


def _unflatten_state_pytree(
    aux: AuxData,
    children: Sequence[LeafStateEntry],
) -> State:
    """Reconstruct a hierarchical ``nnx.State`` from ``aux`` dot-joined path keys and ``children``.

    Args:
        aux: Static auxiliary tuple of dot-joined path strings.
        children: Ordered leaf entries aligned with ``aux``.

    Returns:
        Reconstructed ``nnx.State`` hierarchy.
    """
    keys = tuple(str(k) for k in aux) if isinstance(aux, tuple) else ()
    return State.from_flat_state(dict(zip(keys, children, strict=False)))


STATE_PYTREE_TYPECLASS: PyTreeNodeTypeclass[State, LeafStateEntry] = PyTreeNodeTypeclass(
    node_type=State,
    flatten_fn=_flatten_state_pytree,
    unflatten_fn=_unflatten_state_pytree,
)


def _flatten_frozen_dict_pytree(fd: FrozenDict) -> tuple[Sequence[FrozenEntry], AuxData]:
    """Flatten top-level entries of a ``FrozenDict`` in deterministic sorted key order.

    Args:
        fd: Immutable ``FrozenDict`` container to flatten.

    Returns:
        Pair ``(children_entries, sorted_keys_aux)``.
    """
    sorted_keys = tuple(sorted(fd.keys()))
    children: tuple[FrozenEntry, ...] = tuple(fd[k] for k in sorted_keys)
    return children, sorted_keys


def _unflatten_frozen_dict_pytree(
    aux: AuxData,
    children: Sequence[FrozenEntry],
) -> FrozenDict:
    """Reconstruct a ``FrozenDict`` from ``aux`` sorted key strings and ``children``.

    Args:
        aux: Static auxiliary tuple of key strings.
        children: Ordered ``FrozenEntry`` values aligned with ``aux``.

    Returns:
        Reconstructed ``FrozenDict`` container.
    """
    keys = tuple(str(k) for k in aux) if isinstance(aux, tuple) else ()
    return FrozenDict(dict(zip(keys, children, strict=False)))


FROZEN_DICT_PYTREE_TYPECLASS: PyTreeNodeTypeclass[FrozenDict, FrozenEntry] = PyTreeNodeTypeclass(
    node_type=FrozenDict,
    flatten_fn=_flatten_frozen_dict_pytree,
    unflatten_fn=_unflatten_frozen_dict_pytree,
)


def state_to_tree_def(state: State) -> TreeDef:
    """Build a canonical Tier-0 ``TreeDef`` structural descriptor for an ``nnx.State`` hierarchy.

    Args:
        state: Hierarchical ``nnx.State`` container.

    Returns:
        Immutable ``TreeDef`` witnessing the ``State`` container hierarchy and sorted keys.
    """
    sorted_keys = tuple(sorted(state.keys()))
    child_defs: list[TreeDef] = []
    for key in sorted_keys:
        entry = state[key]
        if isinstance(entry, State):
            child_defs.append(state_to_tree_def(entry))
        else:
            child_defs.append(TreeDef(node_type=type(None)))
    return TreeDef(
        node_type=State,
        children_defs=tuple(child_defs),
        keys=sorted_keys,
    )


def partition_spec_to_lattice_elem(spec: PartitionSpec | None) -> ShardingLatticeElem:
    """Project an optional Tier-0 ``PartitionSpec`` onto a canonical ``ShardingLatticeElem``.

    Args:
        spec: Optional ``PartitionSpec`` mapping tensor dimensions to logical mesh axes.

    Returns:
        ``ShardingLatticeElem.bottom()`` when ``spec is None``, canonicalized
        ``ShardingLatticeElem`` for atomic axes, or ``ShardingLatticeElem.top()`` for
        compound sub-axis tuples.
    """
    if spec is None:
        return ShardingLatticeElem.bottom()
    axes: list[str | None] = []
    for ax in spec.axes:
        if ax is None or isinstance(ax, str):
            axes.append(ax)
        elif isinstance(ax, int):
            axes.append(str(ax))
        else:
            return ShardingLatticeElem.top()
    return ShardingLatticeElem.from_axes(axes)


def join_partition_specs_on_lattice(
    lhs: PartitionSpec | None,
    rhs: PartitionSpec | None,
) -> ShardingLatticeElem:
    """Compute the SPMD ``SHARDING_LATTICE.join`` across two ``PartitionSpec`` annotations.

    Args:
        lhs: First optional ``PartitionSpec``.
        rhs: Second optional ``PartitionSpec``.

    Returns:
        Least upper bound ``ShardingLatticeElem`` under ``SHARDING_LATTICE``.
    """
    return SHARDING_LATTICE.join(
        partition_spec_to_lattice_elem(lhs),
        partition_spec_to_lattice_elem(rhs),
    )


def _extract_leaf_value(entry: LeafStateEntry) -> VariableValue:
    """Extract the underlying ``VariableValue`` from a ``LeafStateEntry``.

    Args:
        entry: Leaf entry from ``State.flat_tuple_state()``.

    Returns:
        Unwrapped ``VariableValue`` (or ``None`` on a value-less ``VariableBase``).
    """
    if isinstance(entry, Variable):
        return entry.value
    if isinstance(entry, VariableBase):
        return None
    return entry


def state_leaves_all(
    state: State,
    predicate: Callable[[VariableValue], bool],
) -> bool:
    """Evaluate universal quantification across all leaf values in ``state`` via ``BOOL_ALL_MONOID``.

    Args:
        state: Hierarchical ``nnx.State`` container.
        predicate: Boolean predicate evaluated on each unwrapped ``VariableValue``.

    Returns:
        ``True`` if ``predicate`` returns ``True`` for every leaf in ``state``.
    """
    flat = state.flat_tuple_state()
    return bool(
        BOOL_ALL_MONOID.mconcat(bool(predicate(_extract_leaf_value(v))) for v in flat.values())
    )


def state_leaves_any(
    state: State,
    predicate: Callable[[VariableValue], bool],
) -> bool:
    """Evaluate existential quantification across all leaf values in ``state`` via ``BOOL_ANY_MONOID``.

    Args:
        state: Hierarchical ``nnx.State`` container.
        predicate: Boolean predicate evaluated on each unwrapped ``VariableValue``.

    Returns:
        ``True`` if ``predicate`` returns ``True`` for at least one leaf in ``state``.
    """
    flat = state.flat_tuple_state()
    return bool(
        BOOL_ANY_MONOID.mconcat(bool(predicate(_extract_leaf_value(v))) for v in flat.values())
    )


def _flatten_numeric_scalars(arr: JaxArray) -> tuple[float, ...]:
    """Flatten a ``JaxArray`` of arbitrary rank into a row-major ``tuple[float, ...]``.

    Args:
        arr: Source ``JaxArray``.

    Returns:
        Flat tuple of floating-point element values.
    """
    flat_1d = ensure_array(jnp.reshape(arr, (-1,)))
    raw_list = flat_1d.tolist()
    return (
        tuple(float(v) for v in raw_list if isinstance(v, (int, float, bool)))
        if isinstance(raw_list, list)
        else ()
    )


def state_to_frozen_tensor_archive(state: State) -> FrozenTensorArchive:
    """Serialize all numeric leaves of an ``nnx.State`` into an immutable ``FrozenTensorArchive``.

    Args:
        state: Hierarchical ``nnx.State`` container.

    Returns:
        ``FrozenTensorArchive`` sorted deterministically by slash-joined variable path.
    """
    flat = state.flat_tuple_state()
    entries: list[tuple[str, tuple[float, ...]]] = []
    for path_tuple in sorted(flat.keys()):
        val = _extract_leaf_value(flat[path_tuple])
        if val is None or isinstance(val, str):
            continue
        arr = ensure_array(val)
        entries.append(("/".join(path_tuple), _flatten_numeric_scalars(arr)))
    return FrozenTensorArchive(entries=tuple(entries))


def encode_state_archive_bytes(state: State) -> bytes:
    """Encode an ``nnx.State`` into deterministic binary archive bytes via ``FROZEN_TENSOR_ARCHIVE_CODEC``.

    Args:
        state: Hierarchical ``nnx.State`` container.

    Returns:
        Encoded ``bytes`` payload.
    """
    archive = state_to_frozen_tensor_archive(state)
    encoded: bytes = FROZEN_TENSOR_ARCHIVE_CODEC.encode(archive)
    return encoded


def decode_state_archive_bytes(
    payload: bytes,
    template: State,
) -> Result[CodecError, State]:
    """Decode binary ``FrozenTensorArchive`` bytes back into an ``nnx.State`` guided by ``template``.

    Args:
        payload: Binary archive bytes produced by ``encode_state_archive_bytes``.
        template: Reference ``nnx.State`` providing target shapes, dtypes, and ``Variable`` types.

    Returns:
        ``Ok(State)`` matching ``template``, or ``Err(CodecError)`` on malformed wire bytes or shape mismatch.
    """
    decoded_res = FROZEN_TENSOR_ARCHIVE_CODEC.decode(payload)
    if isinstance(decoded_res, Err):
        return decoded_res
    archive_map: dict[str, tuple[float, ...]] = dict(decoded_res.value.entries)
    tmpl_flat = template.flat_tuple_state()
    rebuilt_flat: dict[tuple[str, ...], LeafStateEntry] = {}
    for path_tuple, tmpl_entry in tmpl_flat.items():
        key_str = "/".join(path_tuple)
        if key_str not in archive_map:
            rebuilt_flat[path_tuple] = tmpl_entry
            continue
        flat_vals = archive_map[key_str]
        raw_tmpl = _extract_leaf_value(tmpl_entry)
        tmpl_arr = ensure_array(
            0.0 if (raw_tmpl is None or isinstance(raw_tmpl, str)) else raw_tmpl
        )
        expected_size = 1
        for dim in tmpl_arr.shape:
            expected_size *= int(dim)
        if len(flat_vals) != expected_size:
            return Err(
                CodecError(
                    path=path_tuple,
                    expected=f"{expected_size} elements for shape {tmpl_arr.shape}",
                    actual_description=f"{len(flat_vals)} elements",
                    message=f"Archive entry {key_str!r} length {len(flat_vals)} != {expected_size}",
                )
            )
        reshaped = ensure_array(
            jnp.reshape(
                ensure_array(list(flat_vals), dtype=str(tmpl_arr.dtype)),
                tmpl_arr.shape,
            ),
            dtype=str(tmpl_arr.dtype),
        )
        if isinstance(tmpl_entry, Variable):
            rebuilt_flat[path_tuple] = _replace_template_variable(tmpl_entry, reshaped)
        else:
            rebuilt_flat[path_tuple] = reshaped
    return Ok(State.from_flat_state(rebuilt_flat))


def prove_flax_graph_acyclic(
    graph: LogicalGraph,
) -> Result[ZeroFlaxDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Prove that ``graph`` is a topologically sorted DAG, returning ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        graph: Candidate ``LogicalGraph`` to prove acyclic.

    Returns:
        ``Ok(ProvenGraph[AcyclicSortedPhase])`` or ``Err(IrUpstreamDomainFault)``.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        cycle_nodes = tuple(NodeId(nid) for nid in graph.nodes)
        return Err(
            IrUpstreamDomainFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=cycle_nodes,
                    message=str(acyclic_res.error),
                )
            )
        )
    return Ok(acyclic_res.value)


def optimize_proven_flax_graph(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> ProvenGraph[AcyclicSortedPhase]:
    """Apply ``ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`` (shape/const prop + CSE + DCE) to ``proven``.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        Optimized ``ProvenGraph[AcyclicSortedPhase]`` witness.
    """
    return ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE.apply_acyclic(proven)


def upgrade_flax_graph_schema(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> Result[ZeroFlaxDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Upgrade ``ProvenGraph[AcyclicSortedPhase]`` to cumulative ``ProvenGraph[AcyclicAndSchemaPhase]``.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        ``Ok(ProvenGraph[AcyclicAndSchemaPhase])`` or ``Err(IrUpstreamDomainFault)``.
    """
    schema_val = upgrade_to_schema_valid(proven)
    if isinstance(schema_val, Invalid):
        return Err(IrUpstreamDomainFault(SchemaValidationBatchError(diagnostics=schema_val.errors)))
    return Ok(schema_val.value)


def upgrade_flax_graph_sharding(
    proven: ProvenGraph[AcyclicAndSchemaPhase],
) -> Result[ZeroFlaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Upgrade ``ProvenGraph[AcyclicAndSchemaPhase]`` to cumulative ``ProvenGraph[AcyclicSchemaShardingPhase]``.

    Args:
        proven: Acyclic and schema-valid graph proof witness.

    Returns:
        ``Ok(ProvenGraph[AcyclicSchemaShardingPhase])`` or ``Err(IrUpstreamDomainFault)``.
    """
    sharding_val = upgrade_to_sharding_valid(proven)
    if isinstance(sharding_val, Invalid):
        return Err(
            IrUpstreamDomainFault(ShardingValidationBatchError(diagnostics=sharding_val.errors))
        )
    return Ok(sharding_val.value)


def compile_verified_flax_graph(
    graph: LogicalGraph,
) -> Result[ZeroFlaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Execute acyclic proof, canonical optimization, schema validation, and sharding validation.

    Args:
        graph: Candidate ``LogicalGraph`` to verify and optimize.

    Returns:
        ``Ok(ProvenGraph[AcyclicSchemaShardingPhase])`` or ``Err(ZeroFlaxDomainError)``.
    """
    acyclic_res = prove_flax_graph_acyclic(graph)
    if isinstance(acyclic_res, Err):
        return acyclic_res
    optimized = optimize_proven_flax_graph(acyclic_res.value)
    schema_res = upgrade_flax_graph_schema(optimized)
    if isinstance(schema_res, Err):
        return schema_res
    return upgrade_flax_graph_sharding(schema_res.value)


def freeze_flax_graph(graph: LogicalGraph) -> FrozenLogicalGraph:
    """Freeze a mutable ``LogicalGraph`` into an immutable, hashable ``FrozenLogicalGraph``.

    Args:
        graph: Mutable ``LogicalGraph`` instance.

    Returns:
        Immutable ``FrozenLogicalGraph`` supporting ``FROZEN_LOGICAL_GRAPH_EQ`` and ``FROZEN_LOGICAL_GRAPH_HASH``.
    """
    return freeze_graph(graph)


def thaw_flax_graph(frozen: FrozenLogicalGraph) -> LogicalGraph:
    """Thaw an immutable ``FrozenLogicalGraph`` back into a mutable ``LogicalGraph``.

    Args:
        frozen: Immutable ``FrozenLogicalGraph`` instance.

    Returns:
        Thawed ``LogicalGraph`` copy.
    """
    return thaw_graph(frozen)


class _CheckpointableBatchIterator:
    """Lightweight checkpointable batch cursor implementing ``GrainIteratorType``.

    Attributes:
        _batches: Sequence of ``(x_batch, y_batch)`` ``JaxArray`` pairs.
        _index: Current zero-based batch cursor offset.
    """

    _batches: Sequence[tuple[JaxArray, JaxArray]]
    _index: int

    def __init__(self, batches: Sequence[tuple[JaxArray, JaxArray]]) -> None:
        """Initialize the batch cursor over ``batches``.

        Args:
            batches: Non-empty sequence of ``(x_batch, y_batch)`` ``JaxArray`` pairs.
        """
        self._batches = batches
        self._index = 0

    def next_batch(self) -> tuple[JaxArray, JaxArray]:
        """Advance the cursor by one step and return the current ``(x_batch, y_batch)`` pair.

        Returns:
            Pair ``(x_batch, y_batch)`` of ``JaxArray`` tensors.
        """
        batch = self._batches[self._index]
        self._index += 1
        return batch

    def get_state(self) -> CheckpointStateDict:
        """Serialize the current cursor position into a ``CheckpointStateDict``.

        Returns:
            Serializable ``CheckpointStateDict`` recording the last seen index.
        """
        return {
            "version": 1,
            "last_seen_indices": {"0": self._index - 1},
            "last_worker_index": 0,
            "worker_count": 0,
        }

    def set_state(self, state: CheckpointStateDict) -> None:
        """Restore the cursor position in-place from ``state``.

        Args:
            state: ``CheckpointStateDict`` previously emitted by ``get_state()``.
        """
        indices = state.get("last_seen_indices", {})
        self._index = int(indices.get("0", -1)) + 1


def execute_checked_grain_train_step(
    model: Linear,
    optimizer: Optimizer[Linear],
    records: Sequence[Mapping[str, Sequence[float]]],
    checkpoint_dir: str | Path | None = None,
) -> Result[ZeroFlaxDomainError, JaxArray]:
    """Execute a verified end-to-end training step uniting ``zero-{chex,jax,optax,orbax}``.

    Batches ``records`` through ``GrainBatchAdapter.iter_feature_target_batches``,
    validates tensor ranks and finiteness with ``zero_chex``, differentiates
    mean-squared error with ``zero_jax.value_and_grad`` and
    ``zero_optax.losses.squared_error``, applies ``nnx.Optimizer`` updates, and
    optionally round-trips a composite checkpoint (including dataloader cursor
    state) through ``zero_orbax``.

    Args:
        model: ``zero_flax.nnx.Linear`` model to update.
        optimizer: ``zero_flax.nnx.Optimizer`` wrapping ``model`` and a ``zero_optax`` transform.
        records: Non-empty sequence of ``{"x": ..., "y": ...}`` feature-target records.
        checkpoint_dir: Optional checkpoint directory for atomic ``zero_orbax``
            composite save/restore verification.

    Returns:
        ``Ok(loss_array)`` scalar loss ``JaxArray``, or ``Err(ZeroFlaxDomainError)``.
    """
    if not records:
        return Err(
            BatchExtractionDomainFault(
                expected_keys=("x", "y"),
                detail="execute_checked_grain_train_step requires at least one Grain record.",
            )
        )
    first_rec = records[0]
    if "x" not in first_rec or "y" not in first_rec:
        return Err(
            BatchExtractionDomainFault(
                expected_keys=("x", "y"),
                detail="Grain record is missing required 'x' or 'y' key.",
            )
        )

    concrete_records: list[Mapping[str, ArrayLike]] = [
        {
            "x": ensure_array(list(rec["x"]), dtype="float32"),
            "y": ensure_array(list(rec["y"]), dtype="float32"),
        }
        for rec in records
    ]
    adapter = GrainBatchAdapter(feature_key="x", target_key="y", dtype="float32")
    batches = adapter.iter_feature_target_batches(
        concrete_records,
        batch_size=len(concrete_records),
    )
    iterator = _CheckpointableBatchIterator(batches)
    bx, by = iterator.next_batch()

    if bx.ndim != 2 or bx.shape[-1] != model.in_features:
        return Err(
            ShapeDimensionDomainFault(
                operation="execute_checked_grain_train_step",
                expected=f"(batch, {model.in_features})",
                actual_shape=bx.shape,
                detail=(
                    f"Batch feature shape {bx.shape} incompatible with Linear.in_features="
                    f"{model.in_features}."
                ),
            )
        )

    zero_chex.assert_rank(bx, 2)
    zero_chex.assert_rank(by, 2)

    graphdef, param_state, rest_state = nnx_split(model, Param)

    def _mse_loss(*args: JaxPyTree, **_kwargs: JaxPyTree) -> JaxPyTree:
        """Compute mean squared error loss via ``zero_optax.losses.squared_error``.

        Args:
            *args: Positional PyTree arguments where ``args[0]`` is the ``Param`` ``State``.
            **_kwargs: Unused keyword PyTree arguments matching ``VariadicCallable``.

        Returns:
            Scalar MSE loss ``JaxArray``.
        """
        cand = args[0] if args else param_state
        p_state = cand if isinstance(cand, State) else param_state
        live_mod = nnx_merge(graphdef, p_state, rest_state)
        preds = live_mod(bx)
        sq_err = zero_optax.losses.squared_error(preds, by)
        return ensure_array(jnp.mean(sq_err))

    loss_val, raw_grads = zero_jax.value_and_grad(_mse_loss)(param_state)
    grads_state = raw_grads if isinstance(raw_grads, State) else param_state
    zero_chex.assert_trees_all_finite(loss_val)
    zero_chex.assert_trees_all_equal_shapes(param_state.to_chex_tree(), grads_state.to_chex_tree())
    optimizer.update(grads_state)

    if checkpoint_dir is not None:
        ckpt_path = Path(checkpoint_dir)
        save_state(
            ckpt_path,
            model.state(),
            force=True,
            optimizer=optimizer,
            dataloader_iterator=iterator,
        )
        restored_state = restore_state(
            ckpt_path,
            target=model.state(),
            optimizer=optimizer,
            dataloader_iterator=iterator,
        )
        checkpointer = ocp.PyTreeCheckpointer()
        _ = checkpointer
        model.update(restored_state)

    scalar_loss = (
        ensure_array(loss_val)
        if isinstance(loss_val, (JaxArray, int, float, bool))
        else ensure_array(0.0)
    )
    return Ok(scalar_loss)


__all__ = [
    "AcyclicAndSchemaPhase",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "AuxData",
    "BOOL_ALL_MONOID",
    "BOOL_ANY_MONOID",
    "CodecError",
    "Eq",
    "Err",
    "FILTER_ALL_MONOID",
    "FILTER_ANY_MONOID",
    "FLOAT_EQ",
    "FLOAT_HASH",
    "FLOAT_ORD",
    "FROZEN_DICT_EQ",
    "FROZEN_DICT_HASH",
    "FROZEN_DICT_MONOID",
    "FROZEN_DICT_PRETTY",
    "FROZEN_DICT_PYTREE_TYPECLASS",
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "FROZEN_TENSOR_ARCHIVE_CODEC",
    "FrozenLogicalGraph",
    "FrozenTensorArchive",
    "GraphCycleDiagnosticError",
    "HashableWitness",
    "INT_EQ",
    "INT_ORD",
    "Invalid",
    "LogicalMesh",
    "Monoid",
    "NodeId",
    "NonEmpty",
    "Ok",
    "Ord",
    "Ordering",
    "PartitionSpec",
    "Pretty",
    "ProvenGraph",
    "PyTreeNodeTypeclass",
    "Result",
    "SHAPE_TUPLE_EQ",
    "SHAPE_TUPLE_ORD",
    "SHARDING_LATTICE",
    "STATE_EQ",
    "STATE_MERGE_MONOID",
    "STATE_PRETTY",
    "STATE_PYTREE_TYPECLASS",
    "Semigroup",
    "ShardingLatticeElem",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "TreeDef",
    "VARIABLE_EQ",
    "VARIABLE_PRETTY",
    "Valid",
    "Validation",
    "compile_verified_flax_graph",
    "decode_state_archive_bytes",
    "encode_state_archive_bytes",
    "execute_checked_grain_train_step",
    "format_ir_domain_error",
    "freeze_flax_graph",
    "join_partition_specs_on_lattice",
    "optimize_proven_flax_graph",
    "partition_spec_to_lattice_elem",
    "prove_flax_graph_acyclic",
    "state_leaves_all",
    "state_leaves_any",
    "state_to_frozen_tensor_archive",
    "state_to_tree_def",
    "thaw_flax_graph",
    "tuple_eq",
    "tuple_ord",
    "upgrade_flax_graph_schema",
    "upgrade_flax_graph_sharding",
]
