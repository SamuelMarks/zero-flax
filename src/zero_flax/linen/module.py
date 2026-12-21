"""Stateless functional Linen `Module`, lexical scope management, and `@compact` for `zero_flax.linen`.

This module implements `flax.linen`-compatible functional neural network modules backed by
`zero_flax.core.FrozenDict` and `zero_jax` without using `Any`, `object`, `cast`, or dynamic
attribute reflection (`getattr`, `setattr`, `hasattr`, `delattr`, `__dict__`).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import (
    Concatenate,
    Literal,
    Optional,
    ParamSpec,
    Protocol,
    Tuple,
    TypeAlias,
    TypeVar,
    Union,
)

from zero_jax import random as jrandom

from zero_flax._errors import (
    RngStreamLookupDomainFault,
    StateKeyDomainFault,
    TransformTargetDomainFault,
    raise_flax_domain_error,
)
from zero_flax.core import FrozenDict, FrozenEntry
from zero_flax.types import ArrayLike, JaxArray, PRNGKeyLike, ensure_array

_M = TypeVar("_M", bound="Module")
_P = ParamSpec("_P")
_InitP = ParamSpec("_InitP")
_R = TypeVar("_R")

LinenOutput: TypeAlias = Union[JaxArray, Tuple[JaxArray, ...]]
LinenKwargVal: TypeAlias = Union[ArrayLike, bool, None]
MutableSpec: TypeAlias = Union[bool, str, Sequence[str]]
RngInputSpec: TypeAlias = Union[PRNGKeyLike, Mapping[str, PRNGKeyLike]]
_SCOPE_ID_COUNTER: list[int] = [0]
_ACTIVE_SCOPE_STACK: list[_LinenScope] = []


class LinenMethodProtocol(Protocol):
    """Protocol for bound forward methods executed by ``Module.init`` and ``Module.apply``."""

    def __call__(self, *args: ArrayLike, **kwargs: LinenKwargVal) -> LinenOutput:
        """Invoke the Linen module method.

        Args:
            *args: Positional input tensors.
            **kwargs: Keyword tensor or boolean flag arguments.

        Returns:
            Output ``JaxArray`` or tuple of ``JaxArray``s.
        """


LinenMethodArg: TypeAlias = Union[
    LinenMethodProtocol,
    Callable[[ArrayLike], LinenOutput],
    Callable[[ArrayLike, ArrayLike], LinenOutput],
]
NonFalseMutableSpec: TypeAlias = Union[Literal[True], str, Sequence[str]]


def _next_scope_id() -> int:
    """Allocate a monotonically increasing integer identifier for a ``_LinenScope`` session.

    Returns:
        Positive unique scope session identifier.
    """
    _SCOPE_ID_COUNTER[0] += 1
    return _SCOPE_ID_COUNTER[0]


def _module_class_label(instance: Module) -> str:
    """Derive the unqualified class name of ``instance`` without accessing ``.__name__``.

    Args:
        instance: ``linen.Module`` instance.

    Returns:
        Unqualified class name string (e.g., ``"Dense"``).
    """
    raw = str(type(instance))
    parts = raw.split("'")
    qualified = parts[1] if len(parts) >= 2 else raw
    return qualified.rsplit(".", maxsplit=1)[-1]


def _path_fold_tag(path: Tuple[str, ...], name: str) -> int:
    """Compute a deterministic 31-bit integer fold tag from ``(path, name)``.

    Args:
        path: Lexical module path tuple.
        name: Parameter or RNG stream name.

    Returns:
        Non-negative 31-bit integer hash.
    """
    joined = "/".join((*path, name))
    return int(zlib.adler32(joined.encode("utf-8")) & 0x7FFFFFFF)


def _normalize_rng_dict(rngs: Optional[RngInputSpec]) -> dict[str, JaxArray]:
    """Normalize an integer seed, PRNG key array, or named RNG mapping into ``dict[str, JaxArray]``.

    Args:
        rngs: Seed, PRNG key, mapping of named PRNG keys, or ``None``.

    Returns:
        Dictionary mapping stream names (defaulting to ``"params"``) to 2-element PRNG keys.
    """
    if rngs is None:
        return {}
    if isinstance(rngs, Mapping):
        out: dict[str, JaxArray] = {}
        for k, v in rngs.items():
            if v is None:
                out[str(k)] = jrandom.PRNGKey(0)
            elif isinstance(v, int):
                out[str(k)] = jrandom.PRNGKey(int(v))
            else:
                arr_v = ensure_array(v, dtype="uint32")
                out[str(k)] = jrandom.PRNGKey(0) if arr_v.ndim == 0 else arr_v
        return out
    if isinstance(rngs, int):
        return {"params": jrandom.PRNGKey(int(rngs))}
    arr = ensure_array(rngs, dtype="uint32")
    key_arr: JaxArray = jrandom.PRNGKey(0) if arr.ndim == 0 else arr
    return {"params": key_arr}


def _unfreeze_nested_collections(
    variables: Mapping[str, FrozenEntry],
) -> dict[str, dict[str, FrozenEntry]]:
    """Copy top-level variable collections into mutable nested dictionaries for scope execution.

    Args:
        variables: Input ``FrozenDict`` or mapping of collections (e.g., ``{"params": ...}``).

    Returns:
        Mutable dictionary mapping collection names to hierarchical variable dictionaries.
    """

    def _to_mut(entry: FrozenEntry) -> FrozenEntry:
        """Recursively convert ``FrozenDict`` or ``Mapping`` nodes into plain ``dict``s.

        Args:
            entry: Input ``FrozenEntry`` subtree or tensor leaf.

        Returns:
            Mutable ``dict`` copy for mappings, or the leaf value unchanged.
        """
        if isinstance(entry, FrozenDict):
            return entry.unfreeze()
        if isinstance(entry, Mapping):
            sub: dict[str, FrozenEntry] = {}
            for k_s, v_s in entry.items():
                sub[str(k_s)] = _to_mut(v_s)
            return sub
        return entry

    out: dict[str, dict[str, FrozenEntry]] = {}
    for col_name, col_tree in variables.items():
        mut_tree = _to_mut(col_tree)
        if isinstance(mut_tree, dict):
            out[str(col_name)] = mut_tree
    return out


class _RootScopeState:
    """Shared root state across a single ``Module.init`` or ``Module.apply`` invocation.

    Attributes:
        collections: Hierarchical ``collection -> module_path -> var_name -> JaxArray`` store.
        rng_streams: Base PRNG keys indexed by stream name.
        rng_counters: Monotonic per-stream fold counters.
        initializing: Whether this invocation is ``Module.init``.
        allow_all_mutable: Whether every collection is mutable.
        mutable_set: Explicit set of mutable collection names when ``not allow_all_mutable``.
    """

    collections: dict[str, dict[str, FrozenEntry]]
    rng_streams: dict[str, JaxArray]
    rng_counters: dict[str, int]
    initializing: bool
    allow_all_mutable: bool
    mutable_set: frozenset[str]

    def __init__(
        self,
        collections: dict[str, dict[str, FrozenEntry]],
        rng_streams: dict[str, JaxArray],
        *,
        initializing: bool,
        mutable: MutableSpec,
    ) -> None:
        """Initialize root scope execution state.

        Args:
            collections: Unfrozen collection mapping.
            rng_streams: Normalized named PRNG keys.
            initializing: Whether executing ``Module.init``.
            mutable: Mutability specification (``bool``, ``str``, or ``Sequence[str]``).
        """
        self.collections = collections
        self.rng_streams = rng_streams
        self.rng_counters = {}
        self.initializing = initializing
        if isinstance(mutable, bool):
            self.allow_all_mutable = mutable or initializing
            self.mutable_set = frozenset()
        elif isinstance(mutable, str):
            self.allow_all_mutable = initializing
            self.mutable_set = frozenset({mutable})
        else:
            self.allow_all_mutable = initializing
            self.mutable_set = frozenset(str(c) for c in mutable)

    def is_collection_mutable(self, col: str) -> bool:
        """Check whether collection ``col`` is permitted to be mutated.

        Args:
            col: Collection name (e.g., ``"params"``, ``"batch_stats"``, ``"cache"``).

        Returns:
            ``True`` if ``col`` is mutable in this session, else ``False``.
        """
        return self.allow_all_mutable or (col in self.mutable_set)

    def next_rng(self, stream_name: str, path: Tuple[str, ...], var_name: str) -> JaxArray:
        """Derive a deterministic PRNG subkey for ``stream_name`` at ``(path, var_name)``.

        Args:
            stream_name: Requested RNG stream name (e.g., ``"params"``, ``"dropout"``).
            path: Lexical module path tuple.
            var_name: Variable or call-site tag name.

        Returns:
            Derived 2-element PRNG key ``JaxArray``.

        Raises:
            KeyError: If ``stream_name`` is missing from ``self.rng_streams``.
        """
        if stream_name not in self.rng_streams:
            raise_flax_domain_error(
                RngStreamLookupDomainFault(
                    stream_name=stream_name,
                    detail=(
                        f"Linen Module requires RNG stream {stream_name!r}, "
                        f"available streams: {sorted(self.rng_streams.keys())}."
                    ),
                )
            )
        base_key = self.rng_streams[stream_name]
        step = self.rng_counters.get(stream_name, 0)
        self.rng_counters[stream_name] = step + 1
        folded = jrandom.fold_in(base_key, [_path_fold_tag(path, var_name)])
        res: JaxArray = jrandom.fold_in(folded, [step])
        return res


class _LinenScope:
    """Lexical scope node corresponding to a single ``linen.Module`` path during execution.

    Attributes:
        scope_id: Unique integer identifier for this scope node.
        root: Shared ``_RootScopeState`` for the active ``init`` or ``apply`` call.
        path: Tuple of ancestor and current module names from the root module.
        owner_module: ``Module`` instance currently executing in this scope.
        child_type_counts: Auto-naming counter per child module class label.
        children: Cached child ``_LinenScope`` instances keyed by child name.
    """

    scope_id: int
    root: _RootScopeState
    path: Tuple[str, ...]
    owner_module: Module
    child_type_counts: dict[str, int]
    children: dict[str, _LinenScope]

    def __init__(
        self,
        root: _RootScopeState,
        path: Tuple[str, ...],
        owner_module: Module,
    ) -> None:
        """Initialize a lexical ``_LinenScope``.

        Args:
            root: Shared root scope state.
            path: Lexical path from root module.
            owner_module: Module instance owning this scope.
        """
        self.scope_id = _next_scope_id()
        self.root = root
        self.path = path
        self.owner_module = owner_module
        self.child_type_counts = {}
        self.children = {}

    def claim_child_name(self, explicit_name: Optional[str], cls_label: str) -> str:
        """Allocate or return the deterministic child scope name under this scope.

        Args:
            explicit_name: Optional user-provided ``name=...`` string.
            cls_label: Unqualified class name used for ``"<Class>_<index>"`` auto-naming.

        Returns:
            Resolved child scope name.
        """
        if explicit_name is not None:
            return explicit_name
        idx = self.child_type_counts.get(cls_label, 0)
        self.child_type_counts[cls_label] = idx + 1
        return f"{cls_label}_{idx}"

    def child(self, name: str, owner_module: Module) -> _LinenScope:
        """Retrieve or create the child ``_LinenScope`` named ``name``.

        Args:
            name: Child module name within this scope.
            owner_module: Child ``Module`` instance.

        Returns:
            Child ``_LinenScope`` at ``(*self.path, name)``.
        """
        existing = self.children.get(name)
        if existing is not None:
            existing.owner_module = owner_module
            return existing
        created = _LinenScope(self.root, (*self.path, name), owner_module)
        self.children[name] = created
        return created

    def _resolve_collection_dict(
        self,
        col: str,
        *,
        create_missing: bool,
    ) -> Optional[dict[str, FrozenEntry]]:
        """Navigate ``self.root.collections[col]`` along ``self.path``.

        Args:
            col: Collection name.
            create_missing: Whether to create missing intermediate dictionaries.

        Returns:
            Leaf scope dictionary for ``(col, self.path)``, or ``None`` if absent.
        """
        col_root = self.root.collections.get(col)
        if col_root is None:
            if not create_missing:
                return None
            col_root = {}
            self.root.collections[col] = col_root
        cur: dict[str, FrozenEntry] = col_root
        for segment in self.path:
            nxt = cur.get(segment)
            if isinstance(nxt, dict):
                cur = nxt
            elif nxt is None and create_missing:
                sub: dict[str, FrozenEntry] = {}
                cur[segment] = sub
                cur = sub
            else:
                return None
        return cur

    def has_variable(self, col: str, name: str) -> bool:
        """Check whether variable ``name`` exists in collection ``col`` at this scope path.

        Args:
            col: Collection name.
            name: Variable name.

        Returns:
            ``True`` if present, otherwise ``False``.
        """
        leaf_dict = self._resolve_collection_dict(col, create_missing=False)
        return leaf_dict is not None and name in leaf_dict

    def get_variable_value(self, col: str, name: str) -> JaxArray:
        """Read variable ``name`` from collection ``col`` at this scope path.

        Args:
            col: Collection name.
            name: Variable name.

        Returns:
            Stored ``JaxArray`` value.

        Raises:
            KeyError: If ``(col, *self.path, name)`` is missing.
        """
        leaf_dict = self._resolve_collection_dict(col, create_missing=False)
        if leaf_dict is None or name not in leaf_dict:
            path_str = "/".join((*self.path, name))
            raise_flax_domain_error(
                StateKeyDomainFault(
                    key=path_str,
                    container_name=f"LinenScope[{col}]",
                    reason="missing_linen_variable",
                    detail=f"Variable {path_str!r} not found in Linen collection {col!r}.",
                )
            )
        raw = leaf_dict[name]
        if isinstance(raw, (FrozenDict, Mapping)):
            path_str = "/".join((*self.path, name))
            raise_flax_domain_error(
                StateKeyDomainFault(
                    key=path_str,
                    container_name=f"LinenScope[{col}]",
                    reason="expected_tensor_leaf",
                    detail=f"Entry {path_str!r} in collection {col!r} is a submodule mapping, not a tensor.",
                )
            )
        return ensure_array(raw)

    def set_variable_value(self, col: str, name: str, value: JaxArray) -> None:
        """Write ``value`` to variable ``name`` in collection ``col`` if ``col`` is mutable.

        Args:
            col: Collection name.
            name: Variable name.
            value: Updated ``JaxArray`` value.

        Raises:
            KeyError: If ``col`` is not mutable in the active ``apply`` session.
        """
        if not self.root.is_collection_mutable(col):
            path_str = "/".join((*self.path, name))
            raise_flax_domain_error(
                StateKeyDomainFault(
                    key=path_str,
                    container_name=f"LinenScope[{col}]",
                    reason="immutable_collection",
                    detail=(
                        f"Cannot mutate variable {path_str!r} in immutable Linen collection {col!r}; "
                        f"pass mutable={[col]!r} to Module.apply()."
                    ),
                )
            )
        leaf_dict = self._resolve_collection_dict(col, create_missing=True)
        if leaf_dict is not None:
            leaf_dict[name] = value


class LinenVariable:
    """Scoped variable handle returned by ``linen.Module.variable(...)``.

    Attributes:
        collection: Collection name (e.g., ``"batch_stats"``, ``"cache"``).
        name: Variable identifier within the owning module scope.
    """

    _scope: _LinenScope
    collection: str
    name: str

    def __init__(self, scope: _LinenScope, collection: str, name: str) -> None:
        """Initialize a ``LinenVariable`` bound to ``(scope, collection, name)``.

        Args:
            scope: Owning lexical ``_LinenScope``.
            collection: Collection identifier.
            name: Variable name.
        """
        self._scope = scope
        self.collection = collection
        self.name = name

    @property
    def value(self) -> JaxArray:
        """Read the current ``JaxArray`` value of this variable from its scope.

        Returns:
            Current ``JaxArray`` stored in ``(self.collection, self.name)``.
        """
        return self._scope.get_variable_value(self.collection, self.name)

    @value.setter
    def value(self, new_value: ArrayLike) -> None:
        """Update this variable's ``JaxArray`` value in its mutable scope collection.

        Args:
            new_value: New array-like value to store.
        """
        self._scope.set_variable_value(self.collection, self.name, ensure_array(new_value))


@dataclass(frozen=True, slots=True)
class LinenBoundModule:
    """Immutable pair binding a stateless ``linen.Module`` to a ``FrozenDict`` of variables.

    Used both for interactive ``module.bind(variables)(x)`` evaluation and as the Linen
    functionalization witness in ``ZERO_FLAX_DIALECT_CONTRACT``.

    Attributes:
        module: Stateless ``linen.Module`` definition.
        variables: ``FrozenDict`` containing ``"params"`` and optional state collections.
        rngs: Optional mapping of named PRNG keys forwarded during ``__call__``.
    """

    module: Module
    variables: FrozenDict
    rngs: Optional[Mapping[str, JaxArray]] = None

    def __call__(self, *args: ArrayLike, **kwargs: LinenKwargVal) -> LinenOutput:
        """Apply ``self.module`` to ``*args`` and ``**kwargs`` using ``self.variables``.

        Args:
            *args: Positional input tensors.
            **kwargs: Keyword arguments forwarded to ``self.module._run_apply``.

        Returns:
            Output ``JaxArray`` or tuple of ``JaxArray``s.
        """
        return self.module._run_apply_immutable(
            self.variables,
            args,
            kwargs,
            rngs=self.rngs,
            method=None,
        )


def compact(
    fn: Callable[Concatenate[_M, _P], _R],
) -> Callable[Concatenate[_M, _P], _R]:
    """Decorate a ``linen.Module`` forward method for inline submodule and parameter definition.

    Wraps ``fn`` in lexical ``_LinenScope`` entry/exit so inline submodule instantiations
    (e.g., ``Dense(8)(x)``) and ``self.param(...)`` / ``self.variable(...)`` calls resolve
    deterministically against the active ``FrozenDict`` variable tree.

    Args:
        fn: Method on a ``linen.Module`` subclass.

    Returns:
        Scope-managed method preserving ``fn``'s exact static type signature.
    """

    def _wrapped(self: _M, /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        """Execute ``fn`` inside ``self``'s lexical ``_LinenScope``.

        Args:
            self: Owning ``linen.Module`` instance.
            *args: Positional arguments forwarded to ``fn``.
            **kwargs: Keyword arguments forwarded to ``fn``.

        Returns:
            Result of ``fn(self, *args, **kwargs)``.
        """
        return self._call_in_scope(lambda: fn(self, *args, **kwargs))

    return _wrapped


class Module:
    """Stateless functional base class for `zero_flax.linen` neural network modules.

    Subclasses either define inline submodules inside a ``@linen.compact`` ``__call__``
    method or assign submodules inside ``setup(self) -> None``, storing all trainable
    parameters and mutable state externally in ``zero_flax.core.FrozenDict`` trees via
    ``.init(rngs, *args, **kwargs)`` and ``.apply(variables, *args, mutable=..., **kwargs)``.

    Attributes:
        name: Optional explicit scope name for this module instance.
        parent: Optional explicit parent ``Module`` reference.
        use_running_average: Optional evaluation-mode flag honored during BatchNorm functionalization.
    """

    name: Optional[str]
    parent: Optional[Module]
    use_running_average: Optional[bool] = None
    _bound_parent_scope_id: int
    _assigned_name: Optional[str]
    _setup_scope_id: int

    def __init__(
        self,
        name: Optional[str] = None,
        parent: Optional[Module] = None,
    ) -> None:
        """Initialize a stateless ``linen.Module`` descriptor.

        When constructed while an enclosing ``_LinenScope`` is active on ``_ACTIVE_SCOPE_STACK``
        (inside ``setup()`` or ``@compact``), claims a deterministic child scope name on the
        enclosing parent scope immediately so declaration order matches scope naming order.

        Args:
            name: Optional explicit module name overriding ``"<Class>_<index>"`` auto-naming.
            parent: Optional explicit parent module reference.
        """
        self.name = name
        self.parent = parent
        self._setup_scope_id = -1
        if _ACTIVE_SCOPE_STACK:
            parent_scope = _ACTIVE_SCOPE_STACK[-1]
            self._bound_parent_scope_id = parent_scope.scope_id
            self._assigned_name = parent_scope.claim_child_name(name, _module_class_label(self))
        else:
            self._bound_parent_scope_id = -1
            self._assigned_name = name

    def setup(self) -> None:
        """Optional hook overridden by subclasses to declare submodules before ``__call__``."""

    def _active_own_scope(self) -> _LinenScope:
        """Return the currently active ``_LinenScope`` owned by ``self``.

        Returns:
            Active ``_LinenScope`` for ``self``.

        Raises:
            TypeError: If ``self`` is accessed outside ``Module.init`` or ``Module.apply``.
        """
        if not _ACTIVE_SCOPE_STACK:
            raise_flax_domain_error(
                TransformTargetDomainFault(
                    transform_name="linen.Module",
                    target_repr=_module_class_label(self),
                    detail=(
                        f"Linen Module {_module_class_label(self)!r} cannot access scope variables "
                        f"outside .init() or .apply()."
                    ),
                    is_type_error=True,
                )
            )
        return _ACTIVE_SCOPE_STACK[-1]

    def _ensure_setup_for_scope(self, scope: _LinenScope) -> None:
        """Run ``self.setup()`` once per ``scope.scope_id`` session.

        Args:
            scope: Active ``_LinenScope`` owned by ``self``.
        """
        if self._setup_scope_id != scope.scope_id:
            self._setup_scope_id = scope.scope_id
            self.setup()

    def _call_in_scope(self, thunk: Callable[[], _R]) -> _R:
        """Execute ``thunk`` inside ``self``'s lexical ``_LinenScope`` on ``_ACTIVE_SCOPE_STACK``.

        Args:
            thunk: Zero-argument callable executing the module body.

        Returns:
            Return value of ``thunk()``.

        Raises:
            TypeError: If invoked when ``_ACTIVE_SCOPE_STACK`` is empty (unbound module call).
        """
        if not _ACTIVE_SCOPE_STACK:
            raise_flax_domain_error(
                TransformTargetDomainFault(
                    transform_name="linen.Module",
                    target_repr=_module_class_label(self),
                    detail=(
                        f"Unbound Linen Module {_module_class_label(self)!r} cannot be called directly; "
                        f"use module.init(...), module.apply(variables, ...), or module.bind(variables)(...)."
                    ),
                    is_type_error=True,
                )
            )
        top_scope = _ACTIVE_SCOPE_STACK[-1]
        if top_scope.owner_module is self:
            self._ensure_setup_for_scope(top_scope)
            return thunk()

        if self._bound_parent_scope_id == top_scope.scope_id and self._assigned_name is not None:
            child_name = self._assigned_name
        else:
            child_name = top_scope.claim_child_name(self.name, _module_class_label(self))
            self._bound_parent_scope_id = top_scope.scope_id
            self._assigned_name = child_name

        child_scope = top_scope.child(child_name, self)
        _ACTIVE_SCOPE_STACK.append(child_scope)
        try:
            self._ensure_setup_for_scope(child_scope)
            return thunk()
        finally:
            _ACTIVE_SCOPE_STACK.pop()

    def is_initializing(self) -> bool:
        """Return ``True`` when currently executing inside ``Module.init(...)``.

        Returns:
            ``True`` during ``init``, ``False`` during ``apply``.
        """
        return self._active_own_scope().root.initializing

    def is_mutable_collection(self, col: str) -> bool:
        """Return ``True`` if collection ``col`` is mutable in the active scope.

        Args:
            col: Collection name (e.g., ``"params"``, ``"batch_stats"``, ``"cache"``).

        Returns:
            ``True`` if ``col`` is mutable, otherwise ``False``.
        """
        return self._active_own_scope().root.is_collection_mutable(col)

    def has_variable(self, col: str, name: str) -> bool:
        """Check whether variable ``name`` already exists in collection ``col``.

        Args:
            col: Collection name.
            name: Variable name.

        Returns:
            ``True`` if ``(col, name)`` is populated in the current scope.
        """
        return self._active_own_scope().has_variable(col, name)

    def make_rng(self, name: str = "params") -> JaxArray:
        """Draw a deterministic PRNG subkey from named RNG stream ``name``.

        Args:
            name: RNG stream collection name (e.g., ``"params"``, ``"dropout"``).

        Returns:
            2-element PRNG key ``JaxArray``.
        """
        scope = self._active_own_scope()
        return scope.root.next_rng(name, scope.path, name)

    def param(
        self,
        name: str,
        init_fn: Callable[Concatenate[JaxArray, _InitP], ArrayLike],
        *init_args: _InitP.args,
        **init_kwargs: _InitP.kwargs,
    ) -> JaxArray:
        """Declare or retrieve trainable parameter ``name`` in the ``"params"`` collection.

        Args:
            name: Parameter name within this module scope (e.g., ``"kernel"``, ``"bias"``).
            init_fn: Initializer callable ``init_fn(rng, *init_args, **init_kwargs)``.
            *init_args: Positional arguments forwarded to ``init_fn``.
            **init_kwargs: Keyword arguments forwarded to ``init_fn``.

        Returns:
            Parameter ``JaxArray`` from ``variables["params"]``.
        """
        scope = self._active_own_scope()
        if scope.has_variable("params", name):
            return scope.get_variable_value("params", name)
        rng_key = scope.root.next_rng("params", scope.path, name)
        initialized = ensure_array(init_fn(rng_key, *init_args, **init_kwargs))
        scope.set_variable_value("params", name, initialized)
        return initialized

    def variable(
        self,
        col: str,
        name: str,
        init_fn: Optional[Callable[_InitP, ArrayLike]] = None,
        *init_args: _InitP.args,
        **init_kwargs: _InitP.kwargs,
    ) -> LinenVariable:
        """Declare or retrieve a scoped state variable ``name`` in collection ``col``.

        Args:
            col: State collection name (e.g., ``"batch_stats"``, ``"cache"``).
            name: Variable name within this module scope.
            init_fn: Optional initializer callable invoked when the variable does not yet exist.
            *init_args: Positional arguments forwarded to ``init_fn``.
            **init_kwargs: Keyword arguments forwarded to ``init_fn``.

        Returns:
            Scoped ``LinenVariable`` handle supporting ``.value`` reads and updates.
        """
        scope = self._active_own_scope()
        if not scope.has_variable(col, name) and init_fn is not None:
            init_val = ensure_array(init_fn(*init_args, **init_kwargs))
            scope.set_variable_value(col, name, init_val)
        return LinenVariable(scope, col, name)

    def _invoke_root_method(
        self,
        method: Optional[LinenMethodArg],
        args: Tuple[ArrayLike, ...],
        kwargs: Mapping[str, LinenKwargVal],
    ) -> LinenOutput:
        """Invoke ``method`` (or ``self`` if callable) at the root of ``init`` or ``apply``.

        Args:
            method: Optional explicit method callable.
            args: Positional forward arguments.
            kwargs: Keyword forward arguments.

        Returns:
            Evaluated ``LinenOutput`` tensor or tuple of tensors.

        Raises:
            TypeError: If neither ``method`` nor ``self`` is callable.
        """
        if method is not None:
            from zero_jax._types import as_variadic_callable

            v_method = as_variadic_callable(method)
            raw_out = v_method(*args, **kwargs)
        elif callable(self):
            raw_out = self(*args, **kwargs)
        else:
            raise_flax_domain_error(
                TransformTargetDomainFault(
                    transform_name="linen.Module",
                    target_repr=_module_class_label(self),
                    detail=f"Linen Module {_module_class_label(self)!r} does not define a callable __call__ method.",
                    is_type_error=True,
                )
            )
        if isinstance(raw_out, tuple):
            return tuple(ensure_array(item) for item in raw_out)
        return ensure_array(raw_out)

    def init(
        self,
        rngs: RngInputSpec,
        *args: ArrayLike,
        method: Optional[LinenMethodArg] = None,
        mutable: MutableSpec = True,
        **kwargs: LinenKwargVal,
    ) -> FrozenDict:
        """Initialize all module parameters and state collections from sample inputs.

        Args:
            rngs: Integer seed, PRNG key ``JaxArray``, or mapping ``{"params": key, ...}``.
            *args: Sample positional input tensors.
            method: Optional explicit method callable (defaults to ``self.__call__``).
            mutable: Collection mutability filter during initialization. Defaults to ``True``.
            **kwargs: Additional keyword arguments forwarded to the forward method.

        Returns:
            Immutable ``FrozenDict`` mapping initialized collection names (e.g., ``"params"``,
            ``"batch_stats"``) to hierarchical parameter trees.
        """
        rng_map = _normalize_rng_dict(rngs)
        if "params" not in rng_map:
            rng_map["params"] = jrandom.PRNGKey(0)
        root_state = _RootScopeState(
            collections={},
            rng_streams=rng_map,
            initializing=True,
            mutable=mutable,
        )
        root_scope = _LinenScope(root_state, (), self)
        _ACTIVE_SCOPE_STACK.append(root_scope)
        try:
            self._ensure_setup_for_scope(root_scope)
            _ = self._invoke_root_method(method, args, kwargs)
        finally:
            _ACTIVE_SCOPE_STACK.pop()
        return FrozenDict(root_state.collections)

    def _run_apply_immutable(
        self,
        variables: Mapping[str, FrozenEntry],
        args: Tuple[ArrayLike, ...],
        kwargs: Mapping[str, LinenKwargVal],
        *,
        rngs: Optional[RngInputSpec],
        method: Optional[LinenMethodArg],
    ) -> LinenOutput:
        """Execute a read-only ``apply(..., mutable=False)`` session returning ``LinenOutput`` directly.

        Args:
            variables: ``FrozenDict`` or mapping of variable collections.
            args: Positional input tensors.
            kwargs: Keyword arguments forwarded to the forward method.
            rngs: Optional PRNG key or named stream mapping.
            method: Optional explicit method callable.

        Returns:
            Evaluated ``LinenOutput`` tensor or tuple of tensors.
        """
        unfrozen = _unfreeze_nested_collections(variables)
        rng_map = _normalize_rng_dict(rngs)
        root_state = _RootScopeState(
            collections=unfrozen,
            rng_streams=rng_map,
            initializing=False,
            mutable=False,
        )
        root_scope = _LinenScope(root_state, (), self)
        _ACTIVE_SCOPE_STACK.append(root_scope)
        try:
            self._ensure_setup_for_scope(root_scope)
            return self._invoke_root_method(method, args, kwargs)
        finally:
            _ACTIVE_SCOPE_STACK.pop()

    def _run_apply_mutable(
        self,
        variables: Mapping[str, FrozenEntry],
        args: Tuple[ArrayLike, ...],
        kwargs: Mapping[str, LinenKwargVal],
        *,
        rngs: Optional[RngInputSpec],
        method: Optional[LinenMethodArg],
        mutable: NonFalseMutableSpec,
    ) -> Tuple[LinenOutput, FrozenDict]:
        """Execute a mutable ``apply`` session returning ``(output, FrozenDict(updated_collections))``.

        Args:
            variables: ``FrozenDict`` or mapping of variable collections.
            args: Positional input tensors.
            kwargs: Keyword arguments forwarded to the forward method.
            rngs: Optional PRNG key or named stream mapping.
            method: Optional explicit method callable.
            mutable: Non-``False`` collection mutability specification.

        Returns:
            Pair ``(output, FrozenDict(updated_collections))``.
        """
        unfrozen = _unfreeze_nested_collections(variables)
        rng_map = _normalize_rng_dict(rngs)
        root_state = _RootScopeState(
            collections=unfrozen,
            rng_streams=rng_map,
            initializing=False,
            mutable=mutable,
        )
        root_scope = _LinenScope(root_state, (), self)
        _ACTIVE_SCOPE_STACK.append(root_scope)
        try:
            self._ensure_setup_for_scope(root_scope)
            out = self._invoke_root_method(method, args, kwargs)
        finally:
            _ACTIVE_SCOPE_STACK.pop()

        if mutable is True:
            return out, FrozenDict(root_state.collections)
        requested = (mutable,) if isinstance(mutable, str) else tuple(str(c) for c in mutable)
        mutated_out: dict[str, FrozenEntry] = {}
        for col_name in requested:
            if col_name in root_state.collections:
                mutated_out[col_name] = root_state.collections[col_name]
        return out, FrozenDict(mutated_out)

    def apply(
        self,
        variables: Mapping[str, FrozenEntry],
        *args: ArrayLike,
        rngs: Optional[RngInputSpec] = None,
        method: Optional[LinenMethodArg] = None,
        mutable: MutableSpec = False,
        **kwargs: LinenKwargVal,
    ) -> Union[LinenOutput, Tuple[LinenOutput, FrozenDict]]:
        """Apply the pure functional module computation to ``(variables, *args, **kwargs)``.

        Args:
            variables: ``FrozenDict`` or mapping of variable collections returned by ``.init(...)``.
            *args: Positional input tensors.
            rngs: Optional PRNG key or named stream mapping (e.g., ``{"dropout": key}``).
            method: Optional explicit method callable (defaults to ``self.__call__``).
            mutable: Collection mutability specification (``False``, ``True``, collection name,
                or sequence of collection names).
            **kwargs: Additional keyword arguments forwarded to the forward method.

        Returns:
            ``output`` when ``mutable is False``; otherwise ``(output, FrozenDict(updated_collections))``.
        """
        if mutable is False:
            return self._run_apply_immutable(
                variables,
                args,
                kwargs,
                rngs=rngs,
                method=method,
            )
        return self._run_apply_mutable(
            variables,
            args,
            kwargs,
            rngs=rngs,
            method=method,
            mutable=mutable,
        )

    def bind(
        self,
        variables: Mapping[str, FrozenEntry],
        *,
        rngs: Optional[RngInputSpec] = None,
    ) -> LinenBoundModule:
        """Bind ``variables`` (and optional ``rngs``) to ``self``, returning a callable ``LinenBoundModule``.

        Args:
            variables: ``FrozenDict`` or variable mapping.
            rngs: Optional PRNG key or named stream mapping.

        Returns:
            Callable ``LinenBoundModule`` instance.
        """
        frozen_vars = variables if isinstance(variables, FrozenDict) else FrozenDict(variables)
        norm_rngs = _normalize_rng_dict(rngs) if rngs is not None else None
        return LinenBoundModule(module=self, variables=frozen_vars, rngs=norm_rngs)


__all__ = [
    "LinenBoundModule",
    "LinenKwargVal",
    "LinenMethodArg",
    "LinenMethodProtocol",
    "LinenOutput",
    "LinenVariable",
    "Module",
    "MutableSpec",
    "NonFalseMutableSpec",
    "RngInputSpec",
    "compact",
]
