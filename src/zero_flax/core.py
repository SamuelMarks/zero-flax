"""Core Flax NNX and `flax.core` compatibility exports for `zero_flax.core`.

This module provides `FrozenDict`, `freeze`, `unfreeze`, `copy`, `pop`, and
`pretty_repr` alongside the strongly-typed `Module`, `GraphDef`, `State`,
`Variable` subclasses, layers, containers, and transformations from `zero_flax.nnx`
without duplicate stub classes or `object` annotations.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Optional, Tuple, TypeAlias, TypeVar, Union

from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.serialization import FrozenTensorArchive
from zero_chex.types import PyTree as ChexPyTree
from zero_jax import numpy as jnp
from zero_jax import tree_util as jax_tree_util
from zero_jax._types import ArrayLikeSpec as JaxArrayLikeSpec

from zero_flax._errors import (
    ShapeDimensionDomainFault,
    StateKeyDomainFault,
    raise_flax_domain_error,
)
from zero_flax.nnx import (
    RNN,
    BatchNorm,
    BatchStat,
    Bidirectional,
    Cache,
    Conv,
    ConvTranspose,
    Dense,
    Dict,
    Dropout,
    Einsum,
    Embed,
    GraphDef,
    GroupNorm,
    GRUCell,
    InstanceNorm,
    Intermediate,
    Jit,
    LayerNorm,
    Linear,
    LinearGeneral,
    List,
    LoRA,
    LoRALinear,
    LoRAParam,
    LSTMCell,
    Module,
    MultiHeadAttention,
    MultiHeadDotProductAttention,
    OptimizedLSTMCell,
    Optimizer,
    OptState,
    OptVariable,
    Param,
    Pmap,
    PReLU,
    Remat,
    RMSNorm,
    Rng,
    RngCount,
    RngKey,
    Rngs,
    RngState,
    RngStream,
    RNNCellBase,
    RoPE,
    RotaryEmbedding,
    Scan,
    Sequential,
    SimpleCell,
    SpectralNorm,
    State,
    Variable,
    Vmap,
    WeightNorm,
    clone,
    hydrate_nnx_module_from_archive,
    iter_graph,
    merge,
    restore_state,
    save_state,
    split,
    update,
)
from zero_flax.nnx.module import state as state
from zero_flax.nnx.variables import AnyVariable, VariableBase, VariableValue
from zero_flax.types import JaxArray, ensure_array, sanitize_dtype_str

K = TypeVar("K", bound=str)
V = TypeVar("V")
FrozenEntry: TypeAlias = Union[
    VariableValue,
    VariableBase,
    AnyVariable,
    "FrozenDict",
    Mapping[str, "FrozenEntry"],
]


def _freeze_entry(val: FrozenEntry) -> FrozenEntry:
    """Recursively convert any mapping ``val`` into a ``FrozenDict``.

    Args:
        val: Candidate entry value.

    Returns:
        Frozen ``FrozenDict`` if ``val`` is a mapping, otherwise ``val`` unchanged.
    """
    if isinstance(val, FrozenDict):
        return val
    if isinstance(val, Mapping):
        return FrozenDict(val)
    return val


class FrozenDict(Mapping[str, FrozenEntry]):
    """Immutable hierarchical dictionary compatible with ``flax.core.FrozenDict``.

    Attributes:
        _data: Internal read-only dictionary mapping string keys to entries.
    """

    _data: dict[str, FrozenEntry]

    def __init__(
        self,
        mapping_or_iterable: Union[
            Mapping[str, FrozenEntry],
            Iterable[Tuple[str, FrozenEntry]],
            None,
        ] = None,
        **kwargs: FrozenEntry,
    ) -> None:
        """Initialize a FrozenDict from an optional mapping/iterable and keyword entries.

        Args:
            mapping_or_iterable: Optional source mapping or key-value iterable.
            **kwargs: Additional key-value entries.
        """
        raw: dict[str, FrozenEntry] = {}
        if mapping_or_iterable is not None:
            if isinstance(mapping_or_iterable, Mapping):
                for k, v in mapping_or_iterable.items():
                    raw[k] = _freeze_entry(v)
            else:
                for k, v in mapping_or_iterable:
                    raw[k] = _freeze_entry(v)
        for k, v in kwargs.items():
            raw[k] = _freeze_entry(v)
        self._data = raw

    def __getitem__(self, key: str) -> FrozenEntry:
        """Retrieve the entry associated with ``key``.

        Args:
            key: Dictionary key.

        Returns:
            Associated ``FrozenEntry``.
        """
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the keys of the FrozenDict.

        Returns:
            Key iterator.
        """
        return iter(self._data)

    def __len__(self) -> int:
        """Return the number of top-level entries in the FrozenDict.

        Returns:
            Number of entries.
        """
        return len(self._data)

    def __hash__(self) -> int:
        """Compute a deterministic hash of the FrozenDict contents.

        Returns:
            Integer hash value.
        """
        items_hash: list[Tuple[str, int]] = []
        for k in sorted(self._data.keys()):
            v = self._data[k]
            v_hash = (
                hash(v) if isinstance(v, (int, float, str, bool, FrozenDict)) else hash(repr(v))
            )
            items_hash.append((k, v_hash))
        return hash(tuple(items_hash))

    def copy(
        self,
        add_or_replace: Union[Mapping[str, FrozenEntry], None] = None,
    ) -> FrozenDict:
        """Return a new FrozenDict with optional updated or added entries.

        Args:
            add_or_replace: Optional mapping of keys to add or replace.

        Returns:
            New ``FrozenDict`` instance.
        """
        merged = dict(self._data)
        if add_or_replace is not None:
            for k, v in add_or_replace.items():
                merged[k] = _freeze_entry(v)
        return FrozenDict(merged)

    def pop(self, key: str) -> Tuple[FrozenDict, FrozenEntry]:
        """Return a new FrozenDict without ``key`` and the removed value.

        Args:
            key: Key to remove.

        Returns:
            Pair ``(new_frozen_dict, popped_value)``.
        """
        new_data = dict(self._data)
        val = new_data.pop(key)
        return FrozenDict(new_data), val

    def unfreeze(self) -> dict[str, FrozenEntry]:
        """Recursively convert this FrozenDict into a mutable Python ``dict``.

        Returns:
            Mutable nested ``dict``.
        """
        out: dict[str, FrozenEntry] = {}
        for k, v in self._data.items():
            out[k] = v.unfreeze() if isinstance(v, FrozenDict) else v
        return out

    def get_array(self, path: Sequence[str]) -> JaxArray:
        """Retrieve the ``JaxArray`` leaf at ``path`` inside this ``FrozenDict``.

        Args:
            path: Non-empty sequence of nested collection/submodule/variable keys
                (e.g., ``("params", "fc1", "kernel")``).

        Returns:
            Extracted ``JaxArray`` leaf.

        Raises:
            KeyError: If ``path`` is empty, any intermediate key is missing, or the
                resolved entry is a mapping/non-array sentinel rather than a tensor leaf.
        """
        if len(path) == 0:
            raise_flax_domain_error(
                StateKeyDomainFault(
                    key="",
                    container_name="FrozenDict",
                    reason="empty_path",
                    detail="FrozenDict.get_array requires a non-empty key path.",
                )
            )
        cur: FrozenEntry = self
        for key in path:
            if not isinstance(cur, (FrozenDict, Mapping)) or key not in cur:
                raise_flax_domain_error(
                    StateKeyDomainFault(
                        key="/".join(path),
                        container_name="FrozenDict",
                        reason="missing_key",
                        detail=(
                            f"Key {key!r} not found while resolving FrozenDict path {tuple(path)!r}."
                        ),
                    )
                )
            cur = cur[key]
        raw_leaf = cur.value if isinstance(cur, Variable) else cur
        if raw_leaf is None or isinstance(raw_leaf, (FrozenDict, Mapping, VariableBase, str)):
            raise_flax_domain_error(
                StateKeyDomainFault(
                    key="/".join(path),
                    container_name="FrozenDict",
                    reason="non_array_leaf",
                    detail=f"FrozenDict entry at {tuple(path)!r} is not an array leaf.",
                )
            )
        return raw_leaf if isinstance(raw_leaf, JaxArray) else ensure_array(raw_leaf)

    def __repr__(self) -> str:
        """Return a formatted string representation of the FrozenDict.

        Returns:
            Formatted ``"FrozenDict(...)"`` string.
        """
        return f"FrozenDict({self._data!r})"

    def tree_flatten_with_keys(
        self,
    ) -> tuple[list[tuple[jax_tree_util.DictKey, FrozenEntry]], tuple[str, ...]]:
        """Flatten this ``FrozenDict`` with ``DictKey`` entries for ``zero_jax.tree_util``.

        Returns:
            Pair ``(key_value_pairs, sorted_keys_tuple)``.
        """
        keys = tuple(sorted(self._data.keys()))
        return ([(jax_tree_util.DictKey(k), self._data[k]) for k in keys], keys)

    def tree_flatten(self) -> tuple[list[FrozenEntry], tuple[str, ...]]:
        """Flatten this ``FrozenDict`` into a list of values and sorted key tuple for ``zero_jax.tree_util``.

        Returns:
            Pair ``(children_values, sorted_keys_tuple)``.
        """
        keys = tuple(sorted(self._data.keys()))
        return ([self._data[k] for k in keys], keys)

    @classmethod
    def tree_unflatten(
        cls,
        aux: JaxArrayLikeSpec,
        children: Sequence[JaxArrayLikeSpec],
    ) -> FrozenDict:
        """Reconstruct a ``FrozenDict`` from ``aux`` sorted keys and ``children`` values.

        Args:
            aux: Tuple of sorted string keys.
            children: Sequence of child values.

        Returns:
            Reconstructed ``FrozenDict`` instance.
        """
        keys = tuple(str(k) for k in aux) if isinstance(aux, (tuple, list)) else ()
        return cls({k: _coerce_frozendict_child(v) for k, v in zip(keys, children, strict=False)})


def _coerce_frozendict_child(val: Union[JaxArrayLikeSpec, ChexPyTree, FrozenEntry]) -> FrozenEntry:
    """Coerce a flattened PyTree child back into a valid ``FrozenEntry``.

    Args:
        val: Candidate child value from ``zero_jax.tree_util`` or ``zero_chex``.

    Returns:
        Coerced ``FrozenEntry``.
    """
    if (
        isinstance(val, (FrozenDict, VariableBase))
        or val is None
        or isinstance(val, (int, float, bool, str))
    ):
        return val
    if isinstance(val, Mapping):
        return FrozenDict({str(k): _coerce_frozendict_child(v) for k, v in val.items()})
    if isinstance(val, JaxArray):
        return val
    return ensure_array(val) if isinstance(val, (list, tuple)) else None


def register_frozendict_pytree() -> type[FrozenDict]:
    """Return ``FrozenDict``, which implements ``_TreeFlattenWithKeysProtocol`` for ``zero_jax.tree_util``.

    Returns:
        The ``FrozenDict`` class.
    """
    return FrozenDict


def freeze(xs: Mapping[str, FrozenEntry]) -> FrozenDict:
    """Freeze a mutable mapping into an immutable ``FrozenDict``.

    Args:
        xs: Mapping to freeze.

    Returns:
        Immutable ``FrozenDict`` instance.
    """
    if isinstance(xs, FrozenDict):
        return xs
    return FrozenDict(xs)


def unfreeze(xs: Union[FrozenDict, Mapping[str, FrozenEntry]]) -> dict[str, FrozenEntry]:
    """Unfreeze a ``FrozenDict`` or mapping into a mutable Python ``dict``.

    Args:
        xs: ``FrozenDict`` or mapping to unfreeze.

    Returns:
        Mutable ``dict`` copy.
    """
    if isinstance(xs, FrozenDict):
        return xs.unfreeze()
    return {k: unfreeze(v) if isinstance(v, Mapping) else v for k, v in xs.items()}


def copy(
    xs: Union[FrozenDict, Mapping[str, FrozenEntry]],
    add_or_replace: Union[Mapping[str, FrozenEntry], None] = None,
) -> FrozenDict:
    """Copy a ``FrozenDict`` or mapping, applying optional ``add_or_replace`` updates.

    Args:
        xs: Source ``FrozenDict`` or mapping.
        add_or_replace: Optional key-value updates.

    Returns:
        Updated ``FrozenDict``.
    """
    return freeze(xs).copy(add_or_replace)


def pop(
    xs: Union[FrozenDict, Mapping[str, FrozenEntry]],
    key: str,
) -> Tuple[FrozenDict, FrozenEntry]:
    """Remove ``key`` from ``xs`` and return ``(remaining_frozen_dict, value)``.

    Args:
        xs: Source ``FrozenDict`` or mapping.
        key: Key to pop.

    Returns:
        Pair ``(remaining_frozen_dict, popped_value)``.
    """
    return freeze(xs).pop(key)


def pretty_repr(xs: Union[FrozenDict, Mapping[str, FrozenEntry]], num_spaces: int = 4) -> str:
    """Return an indented human-readable string representation of ``xs``.

    Args:
        xs: Mapping or ``FrozenDict`` to format.
        num_spaces: Indentation width in spaces. Defaults to ``4``.

    Returns:
        Indented string representation.
    """
    nl = chr(10)
    indent = " " * max(0, int(num_spaces))
    lines: list[str] = ["{"]
    for k, v in xs.items():
        if isinstance(v, Mapping):
            sub = pretty_repr(v, num_spaces=num_spaces).replace(nl, f"{nl}{indent}")
            lines.append(f"{indent}{k}: {sub},")
        else:
            lines.append(f"{indent}{k}: {v!r},")
    lines.append("}")
    return nl.join(lines)


def _try_lookup_frozen_array(
    source: FrozenDict,
    path: Sequence[str],
) -> Optional[JaxArray]:
    """Look up an array leaf at ``path`` in ``source`` if present, returning ``None`` otherwise.

    Args:
        source: Reference ``FrozenDict`` variable tree.
        path: Non-empty sequence of nested keys.

    Returns:
        Resolved ``JaxArray`` leaf if present and array-backed, else ``None``.
    """
    cur: FrozenEntry = source
    for key in path:
        if not isinstance(cur, (FrozenDict, Mapping)) or key not in cur:
            return None
        cur = cur[key]
    raw_leaf = cur.value if isinstance(cur, Variable) else cur
    if raw_leaf is None or isinstance(raw_leaf, (FrozenDict, Mapping, VariableBase, str)):
        return None
    return raw_leaf if isinstance(raw_leaf, JaxArray) else ensure_array(raw_leaf)


def _insert_nested_frozen_entry(
    target: Mapping[str, FrozenEntry],
    path: Sequence[str],
    value: JaxArray,
) -> dict[str, FrozenEntry]:
    """Return a copy of ``target`` with ``value`` inserted at non-empty ``path``.

    Args:
        target: Current mapping level.
        path: Non-empty sequence of nested string keys.
        value: ``JaxArray`` leaf to insert.

    Returns:
        Updated mutable ``dict[str, FrozenEntry]``.
    """
    out: dict[str, FrozenEntry] = dict(target)
    head = path[0]
    if len(path) == 1:
        out[head] = value
        return out
    existing = out.get(head)
    sub_map: Mapping[str, FrozenEntry] = existing if isinstance(existing, Mapping) else {}
    out[head] = _insert_nested_frozen_entry(sub_map, path[1:], value)
    return out


def hydrate_linen_variables_from_archive(
    archive: FrozenTensorArchive,
    mapping: Mapping[Tuple[str, ...], str],
    *,
    template: Optional[Union[FrozenDict, Mapping[str, FrozenEntry]]] = None,
    shapes: Optional[Mapping[Tuple[str, ...], Sequence[int]]] = None,
    dtype: str = "float32",
) -> FrozenDict:
    """Construct a Linen ``FrozenDict`` variable tree hydrated from ``archive``.

    Target leaf shapes are resolved from explicit ``shapes[path]`` when provided,
    otherwise from ``template`` when ``path`` exists in ``template``, and otherwise
    materialized as 1-D ``(len(flat_vals),)`` arrays.

    Args:
        archive: Immutable ``FrozenTensorArchive`` storing named flat float tuples.
        mapping: Mapping ``{linen_key_path_tuple: archive_key}`` (e.g.,
            ``{("params", "fc1", "kernel"): "w1"}``).
        template: Optional template ``FrozenDict`` (such as from ``linen_module.init(...)``)
            providing target shapes/dtypes and unmapped default entries.
        shapes: Optional explicit shape mapping ``{linen_key_path_tuple: shape}``.
        dtype: Default floating-point dtype string when ``template`` does not supply one.

    Returns:
        Immutable ``FrozenDict`` populated with hydrated ``JaxArray`` leaves.

    Raises:
        KeyError: If any key path is empty or any ``archive_key`` is absent from ``archive``.
        ValueError: If an archive entry's element count mismatches its resolved target shape.
    """
    raw_entries = archive.to_dict()
    template_fd: Optional[FrozenDict] = freeze(template) if template is not None else None
    root: dict[str, FrozenEntry] = unfreeze(template_fd) if template_fd is not None else {}
    default_dt = sanitize_dtype_str(dtype.lower())

    with EagerExecutionScope(True):
        for path_tuple, archive_key in mapping.items():
            if len(path_tuple) == 0:
                raise_flax_domain_error(
                    StateKeyDomainFault(
                        key="",
                        container_name="FrozenDict",
                        reason="empty_path",
                        detail="hydrate_linen_variables_from_archive requires non-empty key paths.",
                    )
                )
            if archive_key not in raw_entries:
                raise_flax_domain_error(
                    StateKeyDomainFault(
                        key=archive_key,
                        container_name="FrozenDict",
                        reason="missing_archive_key",
                        detail=(
                            f"Archive key {archive_key!r} (mapped to {path_tuple!r}) not found "
                            f"in FrozenTensorArchive."
                        ),
                    )
                )
            flat_vals = raw_entries[archive_key]
            target_shape: Optional[Tuple[int, ...]] = None
            eff_dt = default_dt
            if shapes is not None and path_tuple in shapes:
                target_shape = tuple(int(d) for d in shapes[path_tuple])
            elif template_fd is not None:
                tmpl_arr = _try_lookup_frozen_array(template_fd, path_tuple)
                if tmpl_arr is not None:
                    target_shape = tmpl_arr.shape
                    eff_dt = sanitize_dtype_str(str(tmpl_arr.dtype).lower())

            arr_1d = ensure_array(list(flat_vals), dtype=eff_dt)
            if target_shape is not None:
                expected_elems = int(math.prod(target_shape))
                if len(flat_vals) != expected_elems:
                    raise_flax_domain_error(
                        ShapeDimensionDomainFault(
                            operation="hydrate_linen_variables_from_archive",
                            expected=f"{expected_elems} elements for shape {target_shape}",
                            actual_shape=(len(flat_vals),),
                            detail=(
                                f"Archive entry {archive_key!r} has {len(flat_vals)} elements, "
                                f"expected {expected_elems} for {path_tuple!r} shape {target_shape}."
                            ),
                        )
                    )
                leaf_arr = ensure_array(jnp.reshape(arr_1d, target_shape), dtype=eff_dt)
            else:
                leaf_arr = arr_1d
            root = _insert_nested_frozen_entry(root, path_tuple, leaf_arr)

    return FrozenDict(root)


__all__ = [
    "BatchNorm",
    "BatchStat",
    "Bidirectional",
    "Cache",
    "Conv",
    "ConvTranspose",
    "Dense",
    "Dict",
    "Dropout",
    "Einsum",
    "Embed",
    "FrozenDict",
    "FrozenEntry",
    "GRUCell",
    "GraphDef",
    "GroupNorm",
    "InstanceNorm",
    "Intermediate",
    "Jit",
    "LSTMCell",
    "LayerNorm",
    "Linear",
    "LinearGeneral",
    "List",
    "LoRA",
    "LoRALinear",
    "LoRAParam",
    "Module",
    "MultiHeadAttention",
    "MultiHeadDotProductAttention",
    "OptState",
    "OptVariable",
    "OptimizedLSTMCell",
    "Optimizer",
    "PReLU",
    "Param",
    "Pmap",
    "RMSNorm",
    "RNN",
    "RNNCellBase",
    "Remat",
    "Rng",
    "RngCount",
    "RngKey",
    "RngState",
    "RngStream",
    "Rngs",
    "RoPE",
    "RotaryEmbedding",
    "Scan",
    "Sequential",
    "SimpleCell",
    "SpectralNorm",
    "State",
    "Variable",
    "Vmap",
    "WeightNorm",
    "clone",
    "copy",
    "freeze",
    "hydrate_linen_variables_from_archive",
    "hydrate_nnx_module_from_archive",
    "iter_graph",
    "merge",
    "pop",
    "pretty_repr",
    "restore_state",
    "save_state",
    "split",
    "state",
    "unfreeze",
    "update",
]
