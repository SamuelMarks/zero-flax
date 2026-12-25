"""Functional transformations (`Jit`, `Remat`, `Vmap`, `Scan`, `Pmap`) for zero-flax NNX.

This module implements stateful NNX transformation wrappers that instantiate or wrap
an `nnx.Module` (or callable) and execute it under JIT compilation, gradient
checkpointing (`Remat`), vectorization (`Vmap`), sequential loop unrolling (`Scan`),
or parallel device mapping (`Pmap`).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Optional, ParamSpec, Protocol, Tuple, TypeAlias, TypeGuard, Union

import zero_jax
from ml_switcheroo_compiler.contracts import trace_functionalized_module_to_proven_graph
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig, ensure_tensor
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, trace_callable_to_proven_graph
from ml_switcheroo_compiler.transforms.pass_manager import PassManager
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import FullyVerifiedPhase, ProvenGraph, TensorSpec, prove_fully_verified
from zero_jax import ad_checkpoint as jad_checkpoint
from zero_jax import lax as jlax
from zero_jax import numpy as jnp
from zero_jax._types import PyTree as JaxPyTree
from zero_jax._types import VariadicCallable, as_variadic_callable
from zero_jax.api._graph_eval import canonicalize_graph_for_onnx
from zero_jax.sharding import Sharding
from zero_jax.stages import ArgInfo, Lowered, OutInfo, Traced

from zero_flax._errors import (
    TransformTargetDomainFault,
    raise_compiler_boundary,
    raise_flax_domain_error,
    raise_ir_boundary,
)
from zero_flax.nnx.filterlib import FilterLiteral, to_predicate
from zero_flax.nnx.module import Module, merge, split
from zero_flax.nnx.rnglib import Rngs, RngStream
from zero_flax.nnx.state import State
from zero_flax.nnx.variables import Param
from zero_flax.types import (
    ArrayLike,
    AxisName,
    InitializerLike,
    JaxArray,
    MetadataValue,
    ensure_array,
    sanitize_dtype_str,
)

InitArgValue: TypeAlias = Union[
    InitializerLike,
    Module,
    Rngs,
    RngStream,
    Sequence[int],
    int,
    float,
    str,
    bool,
    None,
]
InitArgsType: TypeAlias = Optional[Sequence[InitArgValue]]
InitKwargsType: TypeAlias = Optional[Mapping[str, InitArgValue]]
CarryStruct: TypeAlias = Union[JaxArray, Tuple[JaxArray, ...]]
TransformOutput: TypeAlias = Union[JaxArray, Tuple[Union[JaxArray, Tuple[JaxArray, ...]], ...]]


class TransformTargetProtocol(Protocol):
    """Protocol for callables or module factories wrapped by NNX transformations."""

    def __call__(
        self,
        *args: Union[ArrayLike, Tuple[ArrayLike, ...]],
        **kwargs: ArrayLike,
    ) -> Union[
        Module,
        ArrayLike,
        Tuple[Union[ArrayLike, Tuple[ArrayLike, ...]], ...],
    ]:
        """Invoke the target callable or module constructor.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Constructed ``Module``, output ``ArrayLike``, or tuple of ``ArrayLike`` tensors.
        """


class PolicyCallableProtocol(Protocol):
    """Protocol for rematerialization checkpointing policy callables."""

    def __call__(self, *args: ArrayLike) -> bool:
        """Evaluate whether an intermediate value should be checkpointed.

        Args:
            *args: Policy arguments.

        Returns:
            Boolean decision.
        """


class TwoIntModuleClassProtocol(Protocol):
    """Protocol for 2-integer ``Module`` classes such as ``Linear(in_features, out_features)``."""

    def __call__(
        self,
        in_features: int,
        out_features: int,
    ) -> Module:
        """Instantiate the 2-integer module class.

        Args:
            in_features: Input feature dimension.
            out_features: Output feature dimension.

        Returns:
            Constructed ``Module`` instance.
        """


class ModuleClassProtocol(Protocol):
    """Protocol for ``Module`` classes taking optional or arbitrary initialization arguments."""

    def __call__(
        self,
        *args: InitArgValue,
        **kwargs: InitArgValue,
    ) -> Module:
        """Instantiate the module class.

        Args:
            *args: Positional initialization arguments.
            **kwargs: Keyword initialization arguments.

        Returns:
            Constructed ``Module`` instance.
        """


class ZeroArgModuleFactoryProtocol(Protocol):
    """Protocol for zero-argument factory callables returning a ``Module``."""

    def __call__(self) -> Module:
        """Construct and return a ``Module`` instance.

        Returns:
            Constructed ``Module`` instance.
        """


ModuleTarget: TypeAlias = Union[
    Module,
    TwoIntModuleClassProtocol,
    ModuleClassProtocol,
    ZeroArgModuleFactoryProtocol,
    TransformTargetProtocol,
]
WrappedCallableType: TypeAlias = Union[
    Module,
    TwoIntModuleClassProtocol,
    ZeroArgModuleFactoryProtocol,
    TransformTargetProtocol,
]


def _is_module_class(
    target: ModuleTarget,
) -> TypeGuard[ModuleClassProtocol]:
    """Check whether ``target`` is a ``Module`` class type.

    Args:
        target: Candidate transformation target.

    Returns:
        ``True`` if ``target`` is a class inheriting from ``Module``.
    """
    return isinstance(target, type)


def _is_zero_arg_factory(
    target: Union[TwoIntModuleClassProtocol, TransformTargetProtocol, ZeroArgModuleFactoryProtocol],
) -> TypeGuard[ZeroArgModuleFactoryProtocol]:
    """Check whether ``target`` is a zero-argument callable factory.

    Args:
        target: Candidate transformation target.

    Returns:
        ``True`` if ``target`` is a zero-argument callable.
    """
    return len(inspect.signature(target).parameters) == 0


def _is_general_transform_callable(
    target: Union[TwoIntModuleClassProtocol, TransformTargetProtocol, ZeroArgModuleFactoryProtocol],
) -> TypeGuard[TransformTargetProtocol]:
    """Narrow ``target`` to ``TransformTargetProtocol``.

    Args:
        target: Candidate transformation target.

    Returns:
        ``True`` if ``target`` is callable.
    """
    return callable(target)


def _count_required_positional_params(
    target: Union[ModuleClassProtocol, TransformTargetProtocol],
) -> Tuple[int, bool]:
    """Return ``(required_positional_count, accepts_two_or_more)`` for ``target``.

    Args:
        target: Callable or ``Module`` class to inspect.

    Returns:
        Pair ``(num_required, accepts_two_args)``.
    """
    sig = inspect.signature(target)
    req = 0
    pos_cap = 0
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_cap += 1
            if param.default is inspect.Parameter.empty:
                req += 1
    return req, (has_varargs or pos_cap >= 2)


def _instantiate_target(
    target: ModuleTarget,
    init_args: InitArgsType,
    init_kwargs: InitKwargsType,
) -> WrappedCallableType:
    """Instantiate ``target`` if it is a class or factory callable, or return it if already an instance.

    Args:
        target: A ``Module`` instance, ``Module`` subclass, or factory callable.
        init_args: Optional positional initialization arguments.
        init_kwargs: Optional keyword initialization arguments.

    Returns:
        Instantiated ``Module`` or callable function.

    Raises:
        TypeError: If ``target`` is a ``Module`` class requiring positional initialization
            arguments that were not provided in ``init_args`` or ``init_kwargs``.
    """
    if isinstance(target, Module):
        return target
    resolved_args: Tuple[InitArgValue, ...] = tuple(init_args) if init_args is not None else ()
    resolved_kwargs: dict[str, InitArgValue] = dict(init_kwargs) if init_kwargs is not None else {}

    if _is_module_class(target):
        if len(resolved_args) == 0 and len(resolved_kwargs) == 0:
            req_count, _ = _count_required_positional_params(target)
            if req_count > 0:
                raise_flax_domain_error(
                    TransformTargetDomainFault(
                        transform_name="Transform",
                        target_repr=repr(target),
                        detail=(
                            f"Module class {target!r} requires {req_count} positional initialization "
                            f"argument(s); pass module_init_args or module_init_kwargs, or pass an "
                            f"already-instantiated Module."
                        ),
                        is_type_error=True,
                    )
                )
            return target()
        return target(*resolved_args, **resolved_kwargs)

    if _is_zero_arg_factory(target):
        return target()

    if (init_args is not None or init_kwargs is not None) and _is_general_transform_callable(
        target
    ):
        arr_args: Tuple[ArrayLike, ...] = tuple(
            a for a in resolved_args if isinstance(a, (int, float, bool))
        )
        arr_kwargs: dict[str, ArrayLike] = {
            k: v for k, v in resolved_kwargs.items() if isinstance(v, (int, float, bool))
        }
        created = target(*arr_args, **arr_kwargs)
        if isinstance(created, Module):
            return created
    return target


def _is_callable_target(
    instance: WrappedCallableType,
) -> TypeGuard[TransformTargetProtocol]:
    """Check whether ``instance`` has a ``__call__`` method.

    Args:
        instance: Wrapped ``Module`` or callable target.

    Returns:
        ``True`` if ``instance`` is callable, else ``False``.
    """
    return callable(instance)


def _coerce_carry_struct(raw_carry: Union[ArrayLike, Tuple[ArrayLike, ...]]) -> CarryStruct:
    """Coerce a single array or tuple of arrays into a ``CarryStruct``.

    Args:
        raw_carry: Single array or tuple of arrays representing a recurrent carry.

    Returns:
        ``JaxArray`` or ``Tuple[JaxArray, ...]`` preserving tuple structure.
    """
    if isinstance(raw_carry, tuple):
        return tuple(ensure_array(item) for item in raw_carry)
    return ensure_array(raw_carry)


def _call_wrapped(
    instance: WrappedCallableType,
    *args: Union[ArrayLike, Tuple[ArrayLike, ...]],
    **kwargs: ArrayLike,
) -> TransformOutput:
    """Invoke a wrapped ``Module`` or callable with ``*args`` and ``**kwargs``.

    Args:
        instance: Target ``Module`` or callable.
        *args: Positional array arguments.
        **kwargs: Keyword array arguments.

    Returns:
        ``JaxArray`` or tuple of ``JaxArray``s produced by ``instance(*args, **kwargs)``.

    Raises:
        TypeError: If ``instance`` is not callable or returns a ``Module`` instead of tensor output.
    """
    if not _is_callable_target(instance):
        raise_flax_domain_error(
            TransformTargetDomainFault(
                transform_name="Transform",
                target_repr=repr(instance),
                detail=f"Wrapped transformation target {instance!r} is not callable.",
                is_type_error=True,
            )
        )
    raw_res = instance(*args, **kwargs)
    if isinstance(raw_res, tuple):
        return tuple(_coerce_carry_struct(item) for item in raw_res)
    if isinstance(raw_res, Module):
        raise_flax_domain_error(
            TransformTargetDomainFault(
                transform_name="Transform",
                target_repr=repr(instance),
                detail=(
                    f"Wrapped transformation target {instance!r} returned a Module "
                    f"instead of an ArrayLike."
                ),
                is_type_error=True,
            )
        )
    return ensure_array(raw_res)


_IR_DTYPE_LOOKUP: dict[str, IRDType] = {
    "float64": IRDType.float64,
    "float32": IRDType.float32,
    "float16": IRDType.float16,
    "bfloat16": IRDType.bfloat16,
    "complex64": IRDType.complex64,
    "complex128": IRDType.complex128,
    "int64": IRDType.int64,
    "int32": IRDType.int32,
    "int16": IRDType.int16,
    "int8": IRDType.int8,
    "uint64": IRDType.uint64,
    "uint32": IRDType.uint32,
    "uint16": IRDType.uint16,
    "uint8": IRDType.uint8,
    "bool": IRDType.bool,
}


def _extract_primary_compiler_tensor(out: TransformOutput) -> CompilerTensor:
    """Extract the primary ``CompilerTensor`` leaf from a ``TransformOutput``.

    Args:
        out: Single ``JaxArray`` or nested tuple of ``JaxArray`` outputs.

    Returns:
        Primary ``CompilerTensor`` handle.
    """
    if isinstance(out, tuple):
        first = out[0] if len(out) > 0 else jnp.asarray(0.0)
        return ensure_tensor(first._tensor)
    return ensure_tensor(out._tensor)


def _extract_proven_out_info(proven: ProvenGraph[FullyVerifiedPhase]) -> OutInfo:
    """Derive ``zero_jax.stages.OutInfo`` from a ``ProvenGraph[FullyVerifiedPhase]``.

    Args:
        proven: Verified IR graph witness.

    Returns:
        Populated ``OutInfo`` descriptor for the primary graph output.
    """
    graph = proven.graph
    out_id = graph.outputs[0]
    out_node = graph.nodes.get(out_id)
    if out_node is None:
        in_spec = graph.input_specs[out_id]
        return OutInfo(shape=in_spec.shape, dtype=str(in_spec.dtype.value))
    raw_sm = out_node.shape_metadata
    shape_tup: tuple[int | str, ...] = (
        tuple(int(d) if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in raw_sm)
        if raw_sm is not None
        else ()
    )
    dt_str = str(out_node.dtype.value) if out_node.dtype is not None else "float32"
    return OutInfo(shape=shape_tup, dtype=dt_str)


def _resolve_sharding_arg(
    res: Union[Sharding, Sequence[Optional[Sharding]], MetadataValue],
) -> Union[Sharding, Sequence[Optional[Sharding]], None]:
    """Coerce ``in_axis_resources`` / ``out_axis_resources`` into ``zero_jax.jit`` sharding arguments.

    Args:
        res: Sharding specification or metadata resource descriptor.

    Returns:
        ``Sharding``, sequence of ``Optional[Sharding]``, or ``None``.
    """
    if isinstance(res, Sharding):
        return res
    if isinstance(res, (tuple, list)) and all(
        isinstance(item, Sharding) or item is None for item in res
    ):
        return [item if isinstance(item, Sharding) else None for item in res]
    return None


def _is_currently_tracing(*tensors: JaxArray) -> bool:
    """Return whether ``ml_switcheroo_compiler`` graph tracing is currently active.

    Args:
        *tensors: Optional ``JaxArray`` operands checked for ``ProxyTensor`` backing.

    Returns:
        ``True`` if tracing is active, ``not eager_mode``, or any operand is symbolic.
    """
    from zero_flax._ad_ops import is_currently_tracing

    return is_currently_tracing(*tensors)


def _coerce_transform_output(raw: JaxPyTree) -> TransformOutput:
    """Coerce a ``zero_jax`` PyTree output into a ``TransformOutput``.

    Args:
        raw: Output returned by ``zero_jax.jit``, ``vmap``, ``pmap``, or ``checkpoint``.

    Returns:
        Coerced ``TransformOutput`` (``JaxArray`` or tuple of ``JaxArray``s).
    """
    if isinstance(raw, tuple):
        out_items: list[Union[JaxArray, Tuple[JaxArray, ...]]] = [
            tuple(
                ensure_array(sub)
                for sub in item
                if isinstance(sub, (JaxArray, int, float, bool, list, tuple))
            )
            if isinstance(item, tuple)
            else ensure_array(item)
            for item in raw
            if isinstance(item, (JaxArray, int, float, bool, list, tuple))
        ]
        return tuple(out_items)
    return (
        ensure_array(raw)
        if isinstance(raw, (JaxArray, int, float, bool, list))
        else jnp.asarray(0.0)
    )


class Jit(Module):
    """Just-In-Time (JIT) compilation wrapper for NNX modules and callables.

    Splits ``wrapped_module`` into ``(GraphDef, State)``, passes ``State`` as an explicit
    traced PyTree into ``zero_jax.jit``, and merges the updated ``State`` back into the
    module on return.

    Attributes:
        module_constructor: Wrapped ``Module`` constructor or callable.
        in_axis_resources: Input sharding specification.
        out_axis_resources: Output sharding specification.
        module_init_args: Positional arguments used to initialize ``module_constructor``.
        module_init_kwargs: Keyword arguments used to initialize ``module_constructor``.
        wrapped_module: Instantiated child ``Module`` (if applicable).
    """

    module_constructor: ModuleTarget
    in_axis_resources: Union[Sharding, Sequence[Optional[Sharding]], MetadataValue]
    out_axis_resources: Union[Sharding, Sequence[Optional[Sharding]], MetadataValue]
    module_init_args: InitArgsType
    module_init_kwargs: InitKwargsType
    wrapped_module: WrappedCallableType
    _jit_fn: VariadicCallable[JaxPyTree]
    _trace_count: int

    def __init__(
        self,
        module_constructor: ModuleTarget,
        in_axis_resources: Union[Sharding, Sequence[Optional[Sharding]], MetadataValue] = None,
        out_axis_resources: Union[Sharding, Sequence[Optional[Sharding]], MetadataValue] = None,
        module_init_args: InitArgsType = None,
        module_init_kwargs: InitKwargsType = None,
        **kwargs: MetadataValue,
    ) -> None:
        """Initialize a Jit transformation wrapper.

        Args:
            module_constructor: ``Module`` instance, class, or factory callable to JIT-compile.
            in_axis_resources: Optional input sharding axis resources.
            out_axis_resources: Optional output sharding axis resources.
            module_init_args: Optional positional arguments passed to ``module_constructor``.
            module_init_kwargs: Optional keyword arguments passed to ``module_constructor``.
            **kwargs: Additional static configuration metadata.
        """
        super().__init__(**kwargs)
        self.module_constructor = module_constructor
        self.in_axis_resources = in_axis_resources
        self.out_axis_resources = out_axis_resources
        self.module_init_args = module_init_args
        self.module_init_kwargs = module_init_kwargs
        self._trace_count = 0
        inst = _instantiate_target(module_constructor, module_init_args, module_init_kwargs)
        if isinstance(inst, Module):
            self.wrapped_module = self.register_child("wrapped_module", inst)
        else:
            self.wrapped_module = inst

        in_sh = _resolve_sharding_arg(in_axis_resources)
        out_sh = _resolve_sharding_arg(out_axis_resources)
        self._jit_fn = zero_jax.jit(
            self._jit_entry,
            in_shardings=in_sh,
            out_shardings=out_sh,
        )
        self.finish_init()

    def _jit_entry(self, *args: JaxPyTree, **kwargs: JaxPyTree) -> JaxPyTree:
        """Pure entry function compiled by ``zero_jax.jit``.

        When ``self.wrapped_module`` is an ``nnx.Module``, ``args[0]`` is the split
        ``State`` PyTree; reconstructs the module via ``merge``, runs the forward pass,
        and returns ``(out, updated_state)``.

        Args:
            *args: ``(state, *call_args)`` for modules, or ``*call_args`` for callables.
            **kwargs: Keyword array arguments.

        Returns:
            ``(out, new_state)`` for modules, or ``out`` for callables.
        """
        self._trace_count += 1
        kw_arrs: dict[str, ArrayLike] = {
            k: ensure_array(v)
            for k, v in kwargs.items()
            if isinstance(v, (JaxArray, int, float, bool, list, tuple))
        }
        if (
            isinstance(self.wrapped_module, Module)
            and len(args) >= 1
            and isinstance(args[0], State)
        ):
            state_arg = args[0]
            gdef, _ = split(self.wrapped_module)
            reconstructed = merge(gdef, state_arg)
            pos_arrs: list[Union[ArrayLike, Tuple[ArrayLike, ...]]] = [
                ensure_array(a)
                for a in args[1:]
                if isinstance(a, (JaxArray, int, float, bool, list, tuple))
            ]
            out = _call_wrapped(reconstructed, *pos_arrs, **kw_arrs)
            _, new_state = split(reconstructed)
            return out, new_state

        pos_only: list[Union[ArrayLike, Tuple[ArrayLike, ...]]] = [
            ensure_array(a)
            for a in args
            if isinstance(a, (JaxArray, int, float, bool, list, tuple))
        ]
        return _call_wrapped(self.wrapped_module, *pos_only, **kw_arrs)

    @property
    def trace_count(self) -> int:
        """Return the number of distinct JIT compilations performed by this wrapper.

        Returns:
            Integer trace count.
        """
        return self._trace_count

    def _trace_to_proven_graph(
        self,
        arr_args: Tuple[JaxArray, ...],
        arr_kwargs: dict[str, JaxArray],
    ) -> Tuple[Tuple[ArgInfo, ...], ProvenGraph[FullyVerifiedPhase]]:
        """Trace ``self.wrapped_module`` into a ``ProvenGraph[FullyVerifiedPhase]``.

        Args:
            arr_args: Sample positional ``JaxArray`` arguments.
            arr_kwargs: Sample keyword ``JaxArray`` arguments.

        Returns:
            Pair ``(args_info, proven_graph)``.
        """
        from zero_flax._algebra.dialect import CANONICAL_FLAX_DTYPE_MAP, ZERO_FLAX_DIALECT_CONTRACT

        if not _is_callable_target(self.wrapped_module):
            _call_wrapped(self.wrapped_module, *arr_args, **arr_kwargs)

        args_info_list: list[ArgInfo] = []
        input_specs: list[TensorSpec] = []
        for arr in arr_args:
            dt_str = sanitize_dtype_str(str(arr.dtype).lower())
            args_info_list.append(ArgInfo(shape=arr.shape, dtype=dt_str))
            ir_dt = _IR_DTYPE_LOOKUP.get(dt_str, IRDType.float32)
            input_specs.append(TensorSpec(shape=arr.shape, dtype=ir_dt))

        if (
            isinstance(self.wrapped_module, Module)
            and len(arr_kwargs) == 0
            and len(input_specs) > 0
        ):
            proven_mod = raise_compiler_boundary(
                trace_functionalized_module_to_proven_graph(
                    ZERO_FLAX_DIALECT_CONTRACT,
                    self.wrapped_module,
                    input_specs,
                    name="NnxJitModule",
                )
            )
            return tuple(args_info_list), proven_mod

        named_specs: dict[str, TensorSpec] = {}
        for idx, spec in enumerate(input_specs):
            named_specs[f"arg_{idx}"] = spec

        def _callable_trace_thunk(*proxies: ProxyTensor) -> CompilerTensor:
            """Wrap symbolic ``ProxyTensor`` arguments into ``JaxArray``s and trace ``self.wrapped_module``.

            Args:
                *proxies: Symbolic positional ``ProxyTensor`` operands.

            Returns:
                Primary traced ``CompilerTensor`` output.
            """
            jax_proxies: list[JaxArray] = []
            for p_idx, proxy in enumerate(proxies):
                ref_arr = arr_args[p_idx]
                dt_s = sanitize_dtype_str(str(ref_arr.dtype).lower())
                c_dt = CANONICAL_FLAX_DTYPE_MAP.get(dt_s, CompilerDType.float32)
                jax_proxies.append(
                    jnp.ndarray(CompilerTensor(proxy, TensorConfig(ref_arr.shape, c_dt, None)))
                )
            if isinstance(self.wrapped_module, Module):
                gdef_t, st_t = split(self.wrapped_module)
                cloned_mod = merge(gdef_t, st_t)
                out_t = _call_wrapped(cloned_mod, *jax_proxies, **arr_kwargs)
                return _extract_primary_compiler_tensor(out_t)
            out_f = _call_wrapped(self.wrapped_module, *jax_proxies, **arr_kwargs)
            return _extract_primary_compiler_tensor(out_f)

        proven_fn = raise_compiler_boundary(
            trace_callable_to_proven_graph(
                _callable_trace_thunk,
                named_specs,
                name="NnxJitCallable",
            )
        )
        canon_fn_graph = canonicalize_graph_for_onnx(proven_fn.thaw())
        grounded_fn = raise_ir_boundary(prove_fully_verified(canon_fn_graph))
        return tuple(args_info_list), grounded_fn

    def trace(self, *args: ArrayLike, **kwargs: ArrayLike) -> Traced:
        """Trace ``self.wrapped_module`` to a :class:`zero_jax.stages.Traced` carrying ``ProvenGraph[FullyVerifiedPhase]``.

        Splits stateful ``nnx.Module`` targets via ``ZERO_FLAX_DIALECT_CONTRACT`` (`nnx.split`),
        traces the functionalized pure forward computation over symbolic ``ProxyTensor``s, and
        certifies Phase-4 ``ProvenGraph[FullyVerifiedPhase]``.

        Args:
            *args: Sample positional array arguments.
            **kwargs: Sample keyword array arguments.

        Returns:
            Populated ``zero_jax.stages.Traced`` witness carrying ``proven_graph`` and ``frozen_graph``.
        """
        from zero_flax._algebra.witnesses import freeze_flax_graph

        arr_args = tuple(ensure_array(a) for a in args)
        arr_kwargs = {k: ensure_array(v) for k, v in kwargs.items()}
        args_info, proven = self._trace_to_proven_graph(arr_args, arr_kwargs)
        frozen = freeze_flax_graph(proven.thaw())
        out_info = _extract_proven_out_info(proven)
        return Traced(
            fun=self._jit_fn,
            args_info=args_info,
            out_info=out_info,
            frozen_graph=frozen,
            proven_graph=proven,
        )

    def lower(self, *args: ArrayLike, **kwargs: ArrayLike) -> Lowered:
        """Trace, optimize via ``PassManager``, and lower to :class:`zero_jax.stages.Lowered`.

        Runs ``self.trace(*args, **kwargs)``, executes ``PassManager.run_proven`` followed by
        ``PassManager.prove_grounded_pipeline``, and returns a populated ``Lowered`` stage
        carrying the optimized ``ProvenGraph[FullyVerifiedPhase]``.

        Args:
            *args: Sample positional array arguments.
            **kwargs: Sample keyword array arguments.

        Returns:
            Populated ``zero_jax.stages.Lowered`` witness carrying ``proven_graph`` and ``frozen_graph``.
        """
        from zero_flax._algebra.witnesses import freeze_flax_graph

        arr_args = tuple(ensure_array(a) for a in args)
        arr_kwargs = {k: ensure_array(v) for k, v in kwargs.items()}
        args_info, traced_proven = self._trace_to_proven_graph(arr_args, arr_kwargs)
        pm = PassManager()
        acyc = raise_compiler_boundary(pm.run_proven(traced_proven.thaw()))
        lowered_proven = raise_ir_boundary(prove_fully_verified(acyc.thaw()))
        lowered_frozen = freeze_flax_graph(lowered_proven.thaw())
        out_info = _extract_proven_out_info(lowered_proven)
        return Lowered(
            fun=self._jit_fn,
            args_info=args_info,
            out_info=out_info,
            frozen_graph=lowered_frozen,
            proven_graph=lowered_proven,
        )

    def __call__(self, *args: ArrayLike, **kwargs: ArrayLike) -> TransformOutput:
        """Execute the JIT-wrapped module or callable on ``*args`` and ``**kwargs``.

        Splits ``self.wrapped_module`` into ``(GraphDef, State)``, executes through
        ``zero_jax.jit`` without any silent eager fallback, and merges the updated
        ``State`` back into ``self.wrapped_module``.

        Args:
            *args: Positional arguments forwarded to the wrapped module.
            **kwargs: Keyword arguments forwarded to the wrapped module.

        Returns:
            Output ``JaxArray`` or tuple of ``JaxArray``s of the wrapped module computation.
        """
        if not _is_callable_target(self.wrapped_module):
            return _call_wrapped(self.wrapped_module, *args, **kwargs)

        arr_args = tuple(ensure_array(a) for a in args)
        arr_kwargs = {k: ensure_array(v) for k, v in kwargs.items()}

        if _is_currently_tracing(*arr_args, *arr_kwargs.values()):
            if isinstance(self.wrapped_module, Module):
                gdef, st = split(self.wrapped_module)
                reconstructed = merge(gdef, st)
                out_traced = _call_wrapped(reconstructed, *arr_args, **arr_kwargs)
                _, new_st = split(reconstructed)
                self.wrapped_module.update(new_st)
                return out_traced
            return _call_wrapped(self.wrapped_module, *arr_args, **arr_kwargs)

        if isinstance(self.wrapped_module, Module):
            _, st = split(self.wrapped_module)
            jit_res = self._jit_fn(st, *arr_args, **arr_kwargs)
            out_pair = jit_res if isinstance(jit_res, tuple) else (jit_res, st)
            next_st = out_pair[1] if len(out_pair) >= 2 and isinstance(out_pair[1], State) else st
            self.wrapped_module.update(next_st)
            return _coerce_transform_output(out_pair[0])

        fn_res = self._jit_fn(*arr_args, **arr_kwargs)
        return _coerce_transform_output(fn_res)


class Remat(Module):
    """Gradient checkpointing (`Remat`) wrapper for NNX modules and callables.

    Delegates activation checkpointing to ``zero_jax.ad_checkpoint.checkpoint`` (``remat``),
    forwarding ``prevent_cse``, ``static_argnums``, and ``policy``.

    Attributes:
        module_constructor: Wrapped ``Module`` constructor or callable.
        prevent_cse: Whether common subexpression elimination is prevented across checkpoint boundaries.
        policy: Optional checkpointing policy callable or descriptor.
        static_argnums: Positional argument index or indices treated as static.
        module_init_args: Positional arguments used to initialize ``module_constructor``.
        module_init_kwargs: Keyword arguments used to initialize ``module_constructor``.
        wrapped_module: Instantiated child ``Module`` (if applicable).
    """

    module_constructor: ModuleTarget
    prevent_cse: bool
    policy: Optional[Union[PolicyCallableProtocol, str]]
    static_argnums: Union[int, Sequence[int]]
    module_init_args: InitArgsType
    module_init_kwargs: InitKwargsType
    wrapped_module: WrappedCallableType

    def __init__(
        self,
        module_constructor: ModuleTarget,
        prevent_cse: bool = True,
        policy: Optional[Union[PolicyCallableProtocol, str]] = None,
        static_argnums: Union[int, Sequence[int]] = (),
        module_init_args: InitArgsType = None,
        module_init_kwargs: InitKwargsType = None,
        **kwargs: MetadataValue,
    ) -> None:
        """Initialize a Remat gradient-checkpointing wrapper.

        Args:
            module_constructor: ``Module`` instance, class, or factory callable to wrap.
            prevent_cse: Whether to prevent CSE optimizations across rematerialization boundaries.
            policy: Optional checkpointing policy.
            static_argnums: Optional positional argument index or sequence of indices treated as static.
            module_init_args: Optional positional initialization arguments.
            module_init_kwargs: Optional keyword initialization arguments.
            **kwargs: Additional static configuration metadata.
        """
        super().__init__(**kwargs)
        self.module_constructor = module_constructor
        self.prevent_cse = bool(prevent_cse)
        self.policy = policy
        self.static_argnums = (
            int(static_argnums)
            if isinstance(static_argnums, int)
            else tuple(int(i) for i in static_argnums)
        )
        self.module_init_args = module_init_args
        self.module_init_kwargs = module_init_kwargs
        inst = _instantiate_target(module_constructor, module_init_args, module_init_kwargs)
        if isinstance(inst, Module):
            self.wrapped_module = self.register_child("wrapped_module", inst)
        else:
            self.wrapped_module = inst
        self.finish_init()

    def __call__(self, *args: ArrayLike, **kwargs: ArrayLike) -> TransformOutput:
        """Execute the checkpointed module or callable via ``zero_jax.ad_checkpoint.checkpoint``.

        Args:
            *args: Positional arguments forwarded to the wrapped module.
            **kwargs: Keyword arguments forwarded to the wrapped module.

        Returns:
            Output ``JaxArray`` or tuple of ``JaxArray``s of the wrapped module computation.
        """
        if not _is_callable_target(self.wrapped_module):
            return _call_wrapped(self.wrapped_module, *args, **kwargs)

        def _remat_body(*b_args: JaxPyTree, **b_kwargs: JaxPyTree) -> JaxPyTree:
            """Inner rematerialized callable executed inside ``ad_checkpoint.checkpoint``.

            Args:
                *b_args: Positional array arguments.
                **b_kwargs: Keyword array arguments.

            Returns:
                Checkpointed output tagged with ``checkpoint_name``.
            """
            pos_list: list[Union[ArrayLike, Tuple[ArrayLike, ...]]] = [
                ensure_array(a)
                for a in b_args
                if isinstance(a, (JaxArray, int, float, bool, list, tuple))
            ]
            kw_map: dict[str, ArrayLike] = {
                k: ensure_array(v)
                for k, v in b_kwargs.items()
                if isinstance(v, (JaxArray, int, float, bool, list, tuple))
            }
            raw_out = _call_wrapped(self.wrapped_module, *pos_list, **kw_map)
            return jad_checkpoint.checkpoint_name(raw_out, "remat_output")

        ckpt_fn = jad_checkpoint.checkpoint(
            _remat_body,
            prevent_cse=self.prevent_cse,
            policy=self.policy
            if isinstance(self.policy, str) or self.policy is None
            else self.policy,
            static_argnums=self.static_argnums,
        )
        arr_args = tuple(ensure_array(a) for a in args)
        arr_kwargs = {k: ensure_array(v) for k, v in kwargs.items()}
        res = ckpt_fn(*arr_args, **arr_kwargs)
        return _coerce_transform_output(res)


class Vmap(Module):
    """Vectorizing map (`Vmap`) wrapper mapping an NNX module across a batch axis.

    Attributes:
        module_constructor: Wrapped ``Module`` constructor or callable.
        in_axes: Input batch axis specification.
        out_axes: Output batch axis specification.
        axis_name: Optional logical batch axis name.
        axis_size: Optional explicit batch axis size.
        spmd_axis_name: Optional SPMD axis name.
        wrapped_module: Instantiated child ``Module`` (if applicable).
    """

    module_constructor: ModuleTarget
    in_axes: Union[int, Sequence[Optional[int]], None]
    out_axes: Union[int, Sequence[Optional[int]], None]
    axis_name: Optional[AxisName]
    axis_size: Optional[int]
    spmd_axis_name: Optional[AxisName]
    variable_axes: Optional[Mapping[FilterLiteral, int]]
    split_rngs: FilterLiteral
    module_init_args: InitArgsType
    module_init_kwargs: InitKwargsType
    wrapped_module: WrappedCallableType

    def __init__(
        self,
        module_constructor: ModuleTarget,
        in_axes: Union[int, Sequence[Optional[int]], None] = 0,
        out_axes: Union[int, Sequence[Optional[int]], None] = 0,
        axis_name: Optional[AxisName] = None,
        axis_size: Optional[int] = None,
        spmd_axis_name: Optional[AxisName] = None,
        variable_axes: Optional[Mapping[FilterLiteral, int]] = None,
        split_rngs: FilterLiteral = None,
        module_init_args: InitArgsType = None,
        module_init_kwargs: InitKwargsType = None,
        **kwargs: MetadataValue,
    ) -> None:
        """Initialize a Vmap vectorization wrapper.

        Args:
            module_constructor: ``Module`` instance, class, or factory callable to vectorize.
            in_axes: Integer, ``None``, or sequence specifying which input axis to map over. Defaults to ``0``.
            out_axes: Integer, ``None``, or sequence specifying where the mapped axis appears in the output.
            axis_name: Optional name for the mapped batch axis.
            axis_size: Optional explicit size of the mapped axis.
            spmd_axis_name: Optional SPMD mesh axis name.
            variable_axes: Optional mapping of variable filters to mapped axes.
            split_rngs: Filter specifying which RNG streams to split across batch elements.
            module_init_args: Optional positional initialization arguments.
            module_init_kwargs: Optional keyword initialization arguments.
            **kwargs: Additional static configuration metadata.
        """
        super().__init__(**kwargs)
        self.module_constructor = module_constructor
        self.in_axes = in_axes
        self.out_axes = out_axes
        self.axis_name = axis_name
        self.axis_size = axis_size
        self.spmd_axis_name = spmd_axis_name
        self.variable_axes = variable_axes
        self.split_rngs = split_rngs
        self.module_init_args = module_init_args
        self.module_init_kwargs = module_init_kwargs
        inst = _instantiate_target(module_constructor, module_init_args, module_init_kwargs)
        if isinstance(inst, Module):
            self.wrapped_module = self.register_child("wrapped_module", inst)
        else:
            self.wrapped_module = inst
        self.finish_init()

    def _resolve_arg_axis(self, arg_index: int) -> Optional[int]:
        """Resolve the mapped input axis for argument at ``arg_index``.

        Args:
            arg_index: Positional argument index.

        Returns:
            Axis index integer or ``None`` if unmapped.
        """
        if self.in_axes is None:
            return None
        if isinstance(self.in_axes, int):
            return self.in_axes
        if arg_index < len(self.in_axes):
            return self.in_axes[arg_index]
        return 0

    def _build_state_axes(self, state: State, prefix: Tuple[str, ...] = ()) -> Optional[State]:
        """Build a parallel ``State`` of integer/``None`` axis specifications from ``self.variable_axes``.

        Args:
            state: Module ``State`` to match.
            prefix: Key path prefix for filter predicate evaluation.

        Returns:
            ``State`` of axis specifications if ``self.variable_axes`` is set, else ``None``.
        """
        if not self.variable_axes:
            return None
        pred_axes = [(to_predicate(flt), int(ax)) for flt, ax in self.variable_axes.items()]

        def _populate(sub_state: State, cur_prefix: Tuple[str, ...]) -> State:
            """Recursively populate axis specifications for ``sub_state``.

            Args:
                sub_state: Current nested ``State`` mapping.
                cur_prefix: Tuple of string path keys leading to ``sub_state``.

            Returns:
                Parallel ``State`` mapping keys to matched integer axes or ``None``.
            """
            axes_state = State()
            for key, entry in sub_state.items():
                cur_path = cur_prefix + (key,)
                if isinstance(entry, State):
                    axes_state[key] = _populate(entry, cur_path)
                else:
                    matched_ax: Optional[int] = None
                    for pred, ax_val in pred_axes:
                        if pred(cur_path, entry):
                            matched_ax = ax_val
                            break
                    axes_state[key] = matched_ax
            return axes_state

        return _populate(state, prefix)

    def __call__(self, *args: ArrayLike, **kwargs: ArrayLike) -> TransformOutput:
        """Vectorize execution of ``self.wrapped_module`` across ``in_axes`` using ``zero_jax.vmap``.

        Args:
            *args: Positional batched input arrays.
            **kwargs: Keyword arguments forwarded to the wrapped module.

        Returns:
            Stacked ``JaxArray`` (or tuple of stacked ``JaxArray``s) of vectorized outputs along ``out_axes``.

        Raises:
            ValueError: If mapped input arguments have inconsistent batch dimension sizes.
        """
        if len(args) == 0 and self.axis_size is None:
            return _call_wrapped(self.wrapped_module, **kwargs)

        arr_args = [ensure_array(a) for a in args]
        arg_axes = [self._resolve_arg_axis(i) for i in range(len(arr_args))]

        batch_len: Optional[int] = self.axis_size
        for arr_a, ax_a in zip(arr_args, arg_axes, strict=False):
            if ax_a is not None and arr_a.ndim > 0:
                norm_ax = ax_a if ax_a >= 0 else arr_a.ndim + ax_a
                dim_sz = arr_a.shape[norm_ax]
                if batch_len is None:
                    batch_len = dim_sz
                elif dim_sz != batch_len:
                    raise_flax_domain_error(
                        TransformTargetDomainFault(
                            transform_name="Vmap",
                            target_repr=str(dim_sz),
                            detail=(
                                f"Vmap got inconsistent batch axis sizes: expected {batch_len}, "
                                f"got {dim_sz}."
                            ),
                            is_type_error=False,
                        )
                    )
        if batch_len is None:
            return _call_wrapped(self.wrapped_module, *args, **kwargs)

        state_axes_tree: Optional[State] = None
        if isinstance(self.wrapped_module, Module):
            _, cur_st = split(self.wrapped_module)
            state_axes_tree = self._build_state_axes(cur_st)

        arr_kwargs = {k: ensure_array(v) for k, v in kwargs.items()}
        ax_name_str = str(self.axis_name) if self.axis_name is not None else "_nnx_vmap_axis"
        spmd_str = str(self.spmd_axis_name) if self.spmd_axis_name is not None else None
        eff_in_axes_list: list[Optional[int]] = []
        for arr_a, ax_a in zip(arr_args, arg_axes, strict=False):
            eff_in_axes_list.append(ax_a if (ax_a is not None and arr_a.ndim > 0) else None)

        def _vmap_single(*v_args: ArrayLike) -> JaxPyTree:
            """Single-element callable mapped by ``zero_jax.vmap``.

            Args:
                *v_args: Sliced positional arguments for one batch element.

            Returns:
                Output for the single batch element.
            """
            jlax.control_flow.apply_axis_collective("all_gather", jnp.asarray(0.0), ax_name_str)
            s_args: list[JaxArray] = [ensure_array(a_item) for a_item in v_args]
            if isinstance(self.wrapped_module, Module) and state_axes_tree is not None:
                gdef_v, st_v = split(self.wrapped_module)
                mod_v = merge(gdef_v, st_v)
                res_v = _call_wrapped(mod_v, *s_args, **arr_kwargs)
                _, new_st_v = split(mod_v)
                self.wrapped_module.update(new_st_v)
                return res_v
            return _call_wrapped(self.wrapped_module, *s_args, **arr_kwargs)

        vmapped_fn = zero_jax.vmap(
            _vmap_single,
            in_axes=tuple(eff_in_axes_list),
            axis_name=ax_name_str,
            axis_size=batch_len,
            out_axes=self.out_axes,
            spmd_axis_name=spmd_str,
        )
        vmap_out = vmapped_fn(*arr_args)
        return _coerce_transform_output(vmap_out)


class Scan(Module):
    """Stateful sequential scan (`Scan`) wrapper unrolling a module across a sequence axis.

    Delegates sequential loop execution to ``zero_jax.lax.scan`` while tracking and updating
    ``nnx.Module`` state across iterations.

    Attributes:
        module_constructor: Wrapped ``Module`` constructor or callable.
        in_axes: Input sequence axis index.
        out_axes: Output sequence axis index.
        length: Optional explicit sequence length.
        reverse: Whether to scan in reverse order.
        unroll: Loop unroll factor.
        carry_argnum: Index of the carry argument.
        scan_output: Whether the wrapped callable returns ``(carry, y)`` or only ``carry``.
        wrapped_module: Instantiated child ``Module`` (if applicable).
    """

    module_constructor: ModuleTarget
    in_axes: int
    out_axes: int
    length: Optional[int]
    reverse: bool
    unroll: int
    data_transform: Optional[TransformTargetProtocol]
    variable_axes: Optional[Mapping[FilterLiteral, int]]
    variable_broadcast: FilterLiteral
    variable_carry: FilterLiteral
    split_rngs: FilterLiteral
    carry_argnum: int
    scan_output: bool
    module_init_args: InitArgsType
    module_init_kwargs: InitKwargsType
    wrapped_module: WrappedCallableType

    def __init__(
        self,
        module_constructor: ModuleTarget,
        in_axes: int = 1,
        out_axes: int = 1,
        length: Optional[int] = None,
        reverse: bool = False,
        unroll: int = 1,
        data_transform: Optional[TransformTargetProtocol] = None,
        variable_axes: Optional[Mapping[FilterLiteral, int]] = None,
        variable_broadcast: FilterLiteral = None,
        variable_carry: FilterLiteral = None,
        split_rngs: FilterLiteral = None,
        carry_argnum: int = 0,
        scan_output: bool = True,
        module_init_args: InitArgsType = None,
        module_init_kwargs: InitKwargsType = None,
        **kwargs: MetadataValue,
    ) -> None:
        """Initialize a Scan loop transformation wrapper.

        Args:
            module_constructor: ``Module`` instance, class, or factory callable to scan.
            in_axes: Input axis along which sequence elements are sliced. Defaults to ``1``.
            out_axes: Output axis along which step outputs are stacked. Defaults to ``1``.
            length: Optional explicit number of scan iterations.
            reverse: Whether to iterate from the end of the sequence to the start.
            unroll: Loop unroll factor.
            data_transform: Optional data transformation hook.
            variable_axes: Optional mapping of variable filters to scanned axes.
            variable_broadcast: Filter for broadcast variables.
            variable_carry: Filter for carried variables.
            split_rngs: Filter for split RNG streams.
            carry_argnum: Positional argument index of the loop carry.
            scan_output: Whether the scanned callable emits per-step outputs alongside carry.
            module_init_args: Optional positional initialization arguments.
            module_init_kwargs: Optional keyword initialization arguments.
            **kwargs: Additional static configuration metadata.
        """
        super().__init__(**kwargs)
        self.module_constructor = module_constructor
        self.in_axes = int(in_axes)
        self.out_axes = int(out_axes)
        self.length = length
        self.reverse = bool(reverse)
        self.unroll = int(unroll)
        self.data_transform = data_transform
        self.variable_axes = variable_axes
        self.variable_broadcast = variable_broadcast
        self.variable_carry = variable_carry
        self.split_rngs = split_rngs
        self.carry_argnum = int(carry_argnum)
        self.scan_output = bool(scan_output)
        self.module_init_args = module_init_args
        self.module_init_kwargs = module_init_kwargs
        inst = _instantiate_target(module_constructor, module_init_args, module_init_kwargs)
        if isinstance(inst, Module):
            self.wrapped_module = self.register_child("wrapped_module", inst)
        else:
            self.wrapped_module = inst
        self.finish_init()

    def __call__(
        self,
        *args: Union[ArrayLike, Tuple[ArrayLike, ...]],
        **kwargs: ArrayLike,
    ) -> TransformOutput:
        """Execute the scanned loop over ``*args`` via ``zero_jax.lax.scan``.

        Args:
            *args: Either ``(carry, *xs)`` or ``(xs,)`` depending on the wrapped module signature.
            **kwargs: Keyword arguments forwarded to each scan step.

        Returns:
            ``(final_carry, stacked_outputs)`` when ``carry`` and ``xs`` are provided,
            or ``stacked_outputs`` when a single tensor is scanned.
        """
        if len(args) == 0:
            return _call_wrapped(self.wrapped_module, **kwargs)
        if len(args) == 1:
            xs = ensure_array(args[0])
            if self.data_transform is not None:
                dt_res = self.data_transform(xs)
                if not isinstance(dt_res, (Module, tuple)):
                    xs = ensure_array(dt_res)
            norm_in_ax = self.in_axes if self.in_axes >= 0 else max(0, xs.ndim + self.in_axes)
            ax = norm_in_ax if norm_in_ax < xs.ndim else 0
            seq_len = self.length if self.length is not None else xs.shape[ax]
            if seq_len == 0:
                return xs
            xs_tm: JaxArray = jnp.moveaxis(xs, ax, 0) if ax != 0 else xs

            def _single_scan_step(
                dummy_c: JaxArray,
                step_x: JaxArray,
            ) -> Tuple[JaxArray, JaxArray]:
                """Single-input scan step executed inside ``zero_jax.lax.scan``.

                Args:
                    dummy_c: Placeholder carry tensor.
                    step_x: Input slice for the current sequence step.

                Returns:
                    Pair ``(dummy_c, step_y)``.
                """
                step_res = _call_wrapped(self.wrapped_module, step_x, **kwargs)
                step_first = step_res[0] if isinstance(step_res, tuple) else step_res
                step_y = step_first[0] if isinstance(step_first, tuple) else step_first
                return dummy_c, step_y

            _, single_stacked = jlax.scan(
                _single_scan_step,
                jnp.zeros((1,), dtype="float32"),
                xs_tm,
                length=seq_len,
                reverse=self.reverse,
                unroll=max(1, self.unroll),
            )
            stacked_single: JaxArray = ensure_array(single_stacked)
            if self.reverse:
                stacked_single = jnp.flip(stacked_single, axis=0)
            return jnp.moveaxis(stacked_single, 0, ax) if ax != 0 else stacked_single

        carry_idx = self.carry_argnum if 0 <= self.carry_argnum < len(args) else 0
        carry: CarryStruct = _coerce_carry_struct(args[carry_idx])
        scanned_indices = [i for i in range(len(args)) if i != carry_idx]
        scanned_arrays: list[JaxArray] = []
        for s_i in scanned_indices:
            arr_s = ensure_array(args[s_i])
            if self.data_transform is not None:
                dt_s = self.data_transform(arr_s)
                if not isinstance(dt_s, (Module, tuple)):
                    arr_s = ensure_array(dt_s)
            scanned_arrays.append(arr_s)

        first_xs = scanned_arrays[0]
        norm_in_ax = self.in_axes if self.in_axes >= 0 else max(0, first_xs.ndim + self.in_axes)
        ax = norm_in_ax if norm_in_ax < first_xs.ndim else 0
        norm_out_ax = self.out_axes if self.out_axes >= 0 else max(0, first_xs.ndim + self.out_axes)
        out_ax = norm_out_ax if norm_out_ax <= first_xs.ndim else 0
        seq_len = self.length if self.length is not None else first_xs.shape[ax]
        if seq_len == 0:
            ref_c = carry[0] if isinstance(carry, tuple) else carry
            empty_shape = list(ref_c.shape)
            empty_shape.insert(out_ax, 0)
            c_dt = sanitize_dtype_str(str(ref_c.dtype).lower())
            empty_out: JaxArray = ensure_array(jnp.zeros(tuple(empty_shape)), dtype=c_dt)
            if self.scan_output:
                return carry, empty_out
            return carry

        accepts_two = False
        if _is_callable_target(self.wrapped_module):
            _, accepts_two = _count_required_positional_params(self.wrapped_module)

        scanned_tm: Tuple[JaxArray, ...] = tuple(
            jnp.moveaxis(arr_s, ax, 0) if ax != 0 else arr_s for arr_s in scanned_arrays
        )

        def _carry_scan_step(
            cur_carry: CarryStruct,
            sliced_xs: Tuple[JaxArray, ...],
        ) -> Tuple[CarryStruct, JaxArray]:
            """Carry-and-input scan step executed inside ``zero_jax.lax.scan``.

            Args:
                cur_carry: Current loop carry state.
                sliced_xs: Tuple of input slices for the current sequence step.

            Returns:
                Updated ``(next_carry, step_y)`` pair.
            """
            step_x = sliced_xs[0]
            if _is_callable_target(self.wrapped_module):
                if accepts_two:
                    call_args: list[Union[ArrayLike, Tuple[ArrayLike, ...]]] = list(sliced_xs)
                    call_args.insert(carry_idx, cur_carry)
                    raw_out = self.wrapped_module(*call_args, **kwargs)
                else:
                    raw_out = self.wrapped_module(step_x, **kwargs)
            else:
                raw_out = step_x
            if isinstance(raw_out, tuple) and len(raw_out) == 2:
                next_carry = _coerce_carry_struct(raw_out[0])
                step_y = ensure_array(raw_out[1])
            elif not isinstance(raw_out, (Module, tuple)):
                next_carry = ensure_array(raw_out)
                step_y = next_carry
            else:
                next_carry = cur_carry
                step_y = cur_carry[0] if isinstance(cur_carry, tuple) else cur_carry
            return next_carry, step_y

        scan_res = jlax.scan(
            _carry_scan_step,
            carry,
            scanned_tm,
            length=seq_len,
            reverse=self.reverse,
            unroll=max(1, self.unroll),
        )
        final_carry: CarryStruct = _coerce_carry_struct(scan_res[0])
        stacked_0: JaxArray = ensure_array(scan_res[1])
        if self.reverse:
            stacked_0 = jnp.flip(stacked_0, axis=0)
        stacked: JaxArray = jnp.moveaxis(stacked_0, 0, out_ax) if out_ax != 0 else stacked_0
        if self.scan_output:
            return final_carry, stacked
        return final_carry


class Pmap(Module):
    """Parallel map (`Pmap`) wrapper executing an NNX module across parallel devices.

    Delegates single-program multi-device execution to ``zero_jax.pmap`` and validates
    device availability via ``zero_chex.assert_devices_available``.

    Attributes:
        module_constructor: Wrapped ``Module`` constructor or callable.
        axis_name: Optional parallel axis name.
        in_axes: Input device axis index.
        out_axes: Output device axis index.
        wrapped_module: Instantiated child ``Module`` (if applicable).
    """

    module_constructor: ModuleTarget
    axis_name: Optional[AxisName]
    in_axes: int
    out_axes: int
    static_broadcasted_argnums: Sequence[int]
    devices: Optional[Sequence[str]]
    backend: Optional[str]
    axis_size: Optional[int]
    donate_argnums: Sequence[int]
    global_arg_shapes: Optional[Sequence[Tuple[int, ...]]]
    module_init_args: InitArgsType
    module_init_kwargs: InitKwargsType
    wrapped_module: WrappedCallableType

    def __init__(
        self,
        module_constructor: ModuleTarget,
        axis_name: Optional[AxisName] = None,
        *,
        in_axes: int = 0,
        out_axes: int = 0,
        static_broadcasted_argnums: Sequence[int] = (),
        devices: Optional[Sequence[str]] = None,
        backend: Optional[str] = None,
        axis_size: Optional[int] = None,
        donate_argnums: Sequence[int] = (),
        global_arg_shapes: Optional[Sequence[Tuple[int, ...]]] = None,
        module_init_args: InitArgsType = None,
        module_init_kwargs: InitKwargsType = None,
        **kwargs: MetadataValue,
    ) -> None:
        """Initialize a Pmap parallel device mapping wrapper.

        Args:
            module_constructor: ``Module`` instance, class, or factory callable to map across devices.
            axis_name: Optional name for the parallel device axis.
            in_axes: Input axis index mapped across devices. Defaults to ``0``.
            out_axes: Output axis index mapped across devices. Defaults to ``0``.
            static_broadcasted_argnums: Indices of static broadcasted arguments.
            devices: Optional sequence of target device identifiers.
            backend: Optional execution backend name (`"cpu"`, `"gpu"`, `"tpu"`).
            axis_size: Optional explicit size of the parallel axis.
            donate_argnums: Argument indices whose buffers can be donated.
            global_arg_shapes: Optional global shapes for multi-host execution.
            module_init_args: Optional positional initialization arguments.
            module_init_kwargs: Optional keyword initialization arguments.
            **kwargs: Additional static configuration metadata.
        """
        super().__init__(**kwargs)
        self.module_constructor = module_constructor
        self.axis_name = axis_name
        self.in_axes = int(in_axes)
        self.out_axes = int(out_axes)
        self.static_broadcasted_argnums = tuple(int(i) for i in static_broadcasted_argnums)
        self.devices = devices
        self.backend = backend
        self.axis_size = axis_size
        self.donate_argnums = tuple(int(i) for i in donate_argnums)
        self.global_arg_shapes = global_arg_shapes
        self.module_init_args = module_init_args
        self.module_init_kwargs = module_init_kwargs
        inst = _instantiate_target(module_constructor, module_init_args, module_init_kwargs)
        if isinstance(inst, Module):
            self.wrapped_module = self.register_child("wrapped_module", inst)
        else:
            self.wrapped_module = inst
        self.finish_init()

    def __call__(self, *args: ArrayLike, **kwargs: ArrayLike) -> TransformOutput:
        """Execute ``self.wrapped_module`` across the parallel device axis via ``zero_jax.pmap``.

        Args:
            *args: Positional device-sharded input arrays.
            **kwargs: Keyword arguments forwarded to the wrapped module.

        Returns:
            Device-mapped output ``JaxArray`` or tuple of ``JaxArray``s.

        Raises:
            ValueError: If non-broadcasted input arguments have inconsistent device axis sizes.
        """
        from zero_chex import assert_devices_available

        assert_devices_available(1, devtype="cpu", not_less_than=True)

        if len(args) == 0 and self.axis_size is None:
            return _call_wrapped(self.wrapped_module, **kwargs)

        arr_args = [ensure_array(a) for a in args]
        num_devices: Optional[int] = self.axis_size
        for arg_idx, arr_a in enumerate(arr_args):
            if arg_idx not in self.static_broadcasted_argnums and arr_a.ndim > 0:
                norm_ax = self.in_axes if self.in_axes >= 0 else arr_a.ndim + self.in_axes
                dim_sz = arr_a.shape[norm_ax]
                if num_devices is None:
                    num_devices = dim_sz
                elif dim_sz != num_devices:
                    raise_flax_domain_error(
                        TransformTargetDomainFault(
                            transform_name="Pmap",
                            target_repr=str(dim_sz),
                            detail=(
                                f"Pmap got inconsistent device axis sizes: expected {num_devices}, "
                                f"got {dim_sz}."
                            ),
                            is_type_error=False,
                        )
                    )
        if num_devices is None:
            return _call_wrapped(self.wrapped_module, *args, **kwargs)

        arr_kwargs = {k: ensure_array(v) for k, v in kwargs.items()}
        ax_name_str = str(self.axis_name) if self.axis_name is not None else "_nnx_pmap_axis"
        eff_pmap_axes_list: list[Optional[int]] = []
        for arg_idx, arr_a in enumerate(arr_args):
            if arg_idx not in self.static_broadcasted_argnums and arr_a.ndim > 0:
                eff_pmap_axes_list.append(self.in_axes)
            else:
                eff_pmap_axes_list.append(None)

        def _pmap_single(*p_args: ArrayLike) -> JaxPyTree:
            """Single-replica callable mapped by ``zero_jax.pmap``.

            Args:
                *p_args: Sliced positional arguments for one device replica.

            Returns:
                Output for the single device replica.
            """
            jlax.control_flow.apply_axis_collective("all_gather", jnp.asarray(0.0), ax_name_str)
            s_args: list[JaxArray] = [ensure_array(a_item) for a_item in p_args]
            return _call_wrapped(self.wrapped_module, *s_args, **arr_kwargs)

        pmapped_fn = zero_jax.pmap(
            _pmap_single,
            axis_name=ax_name_str,
            in_axes=tuple(eff_pmap_axes_list),
            out_axes=self.out_axes,
            devices=self.devices,
            axis_size=num_devices,
            backend=self.backend,
            donate_argnums=self.donate_argnums,
        )
        pmap_out = pmapped_fn(*arr_args)
        return _coerce_transform_output(pmap_out)


AdArgType: TypeAlias = Union[Module, JaxPyTree]
_AdP = ParamSpec("_AdP")


class AdResultCallableProtocol(Protocol):
    """Protocol for reverse-mode ``value_and_grad`` callables over ``Module`` or ``PyTree`` inputs."""

    def __call__(self, *args: AdArgType, **kwargs: JaxPyTree) -> Tuple[JaxPyTree, JaxPyTree]:
        """Evaluate value and gradient at ``(*args, **kwargs)``.

        Args:
            *args: Positional ``Module`` or ``PyTree`` arguments.
            **kwargs: Keyword ``PyTree`` arguments.

        Returns:
            Pair ``(value_or_value_aux, gradients)``.
        """


class GradResultCallableProtocol(Protocol):
    """Protocol for reverse-mode ``grad`` callables over ``Module`` or ``PyTree`` inputs."""

    def __call__(self, *args: AdArgType, **kwargs: JaxPyTree) -> JaxPyTree:
        """Evaluate reverse-mode gradient at ``(*args, **kwargs)``.

        Args:
            *args: Positional ``Module`` or ``PyTree`` arguments.
            **kwargs: Keyword ``PyTree`` arguments.

        Returns:
            Gradient ``PyTree`` (or ``(gradients, aux)`` when ``has_aux=True``).
        """


def _filter_non_module_pytrees(raw_args: Sequence[AdArgType]) -> Tuple[JaxPyTree, ...]:
    """Extract non-``Module`` PyTree arguments from ``raw_args`` without generator ``if`` filters.

    Args:
        raw_args: Sequence of positional ``AdArgType`` operands.

    Returns:
        Tuple of ``JaxPyTree`` operands.

    Raises:
        TypeError: If an unexpected ``nnx.Module`` appears in a pure-PyTree position.
    """
    out: list[JaxPyTree] = []
    for item in raw_args:
        if isinstance(item, Module):
            raise_flax_domain_error(
                TransformTargetDomainFault(
                    transform_name="nnx.value_and_grad",
                    target_repr=str(type(item)),
                    detail="Secondary nnx.Module argument is not a pure JaxPyTree; pass Module at argnums=0.",
                    is_type_error=True,
                )
            )
        out.append(item)
    return tuple(out)


def value_and_grad(
    fun: Callable[_AdP, JaxPyTree],
    argnums: Union[int, Sequence[int]] = 0,
    *,
    has_aux: bool = False,
) -> AdResultCallableProtocol:
    """Compute value and reverse-mode gradients of ``fun`` over ``nnx.Module`` or ``PyTree`` inputs.

    When the differentiated target at ``argnums == 0`` is an ``nnx.Module``, splits the module via
    ``nnx.split(module, Param)``, differentiates symbolically with ``zero_jax.value_and_grad``
    over the ``Param`` ``State`` PyTree, updates non-parameter buffers (`BatchStat`/`Cache`) on
    the module, and returns ``(value, param_state_grads)``.

    Args:
        fun: Differentiable scalar-loss function (or ``(loss, aux)`` when ``has_aux=True``).
        argnums: Argument index or sequence of indices to differentiate with respect to.
        has_aux: Whether ``fun`` returns ``(loss, aux_data)``.

    Returns:
        Wrapped callable returning ``(loss_or_pair, grads)``.
    """
    v_fun = as_variadic_callable(fun)

    def _wrapped(*args: AdArgType, **kwargs: JaxPyTree) -> Tuple[JaxPyTree, JaxPyTree]:
        """Evaluate value and gradient of ``fun`` at ``(*args, **kwargs)``.

        Args:
            *args: Positional arguments (first argument may be an ``nnx.Module`` or ``PyTree``).
            **kwargs: Keyword PyTree arguments.

        Returns:
            Pair ``(value_or_value_aux, gradients)``.
        """
        if len(args) >= 1 and isinstance(args[0], Module) and argnums == 0:
            target_mod = args[0]
            gdef, param_st, rest_st = split(target_mod, Param)
            tail_args = _filter_non_module_pytrees(args[1:])

            def _state_loss(p_st: State, *r_args: JaxPyTree, **r_kw: JaxPyTree) -> JaxPyTree:
                """Evaluate ``fun`` on a reconstructed ``nnx.Module`` from ``p_st``.

                Args:
                    p_st: Differentiated ``Param`` ``State`` PyTree.
                    *r_args: Remaining positional arguments.
                    **r_kw: Keyword arguments.

                Returns:
                    Scalar loss (or ``(loss, aux)``).
                """
                merged = merge(gdef, p_st, rest_st)
                out_loss = v_fun(merged, *r_args, **r_kw)
                _, _, next_rest = split(merged, Param)
                target_mod.update(next_rest)
                return out_loss

            vg = zero_jax.value_and_grad(_state_loss, argnums=0, has_aux=has_aux)
            val_m, grads_m = vg(param_st, *tail_args, **kwargs)
            return val_m, grads_m

        pytree_args = _filter_non_module_pytrees(args)
        vg_tree = zero_jax.value_and_grad(v_fun, argnums=argnums, has_aux=has_aux)
        val_t, grads_t = vg_tree(*pytree_args, **kwargs)
        return val_t, grads_t

    return _wrapped


def grad(
    fun: Callable[_AdP, JaxPyTree],
    argnums: Union[int, Sequence[int]] = 0,
    *,
    has_aux: bool = False,
) -> GradResultCallableProtocol:
    """Compute reverse-mode gradients of ``fun`` over ``nnx.Module`` or ``PyTree`` inputs.

    Args:
        fun: Differentiable scalar-loss function (or ``(loss, aux)`` when ``has_aux=True``).
        argnums: Argument index or sequence of indices to differentiate with respect to.
        has_aux: Whether ``fun`` returns ``(loss, aux_data)``.

    Returns:
        Wrapped callable returning ``grads`` (or ``(grads, aux)`` when ``has_aux=True``).
    """
    vg_fn = value_and_grad(fun, argnums=argnums, has_aux=has_aux)

    def _grad_wrapped(*args: AdArgType, **kwargs: JaxPyTree) -> JaxPyTree:
        """Evaluate reverse-mode gradients of ``fun`` at ``(*args, **kwargs)``.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            ``grads`` when ``not has_aux``, else ``(grads, aux)``.
        """
        val_out, grads_out = vg_fn(*args, **kwargs)
        if has_aux and isinstance(val_out, tuple) and len(val_out) == 2:
            return grads_out, val_out[1]
        return grads_out

    return _grad_wrapped


__all__ = [
    "AdArgType",
    "InitArgValue",
    "InitArgsType",
    "InitKwargsType",
    "Jit",
    "ModuleTarget",
    "Pmap",
    "PolicyCallableProtocol",
    "Remat",
    "Scan",
    "TransformOutput",
    "TransformTargetProtocol",
    "Vmap",
    "grad",
    "value_and_grad",
]
