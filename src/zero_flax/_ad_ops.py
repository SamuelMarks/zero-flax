"""Shared AoT- and AD-safe canonical IR helper operations for NNX and Linen layers.

This module provides zero-copy, reflection-free tensor primitives that route 100%
through `zero-jax` -> `ml-switcheroo-compiler` -> `ml-switcheroo-ir` across eager
execution, Ahead-of-Time `ProvenGraph[FullyVerifiedPhase]` tracing, and symbolic
reverse-mode compiler automatic differentiation (`zero_jax.value_and_grad`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Optional, Union

from ml_switcheroo_compiler.core.config import config as _compiler_config
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from zero_jax import lax as jlax
from zero_jax import nn as jnn
from zero_jax import numpy as jnp
from zero_jax import random as jrandom

from zero_flax.types import (
    ArrayLike,
    DType,
    JaxArray,
    NestedScalarSequence,
    PRNGKeyLike,
    Scalar,
    ensure_array,
    sanitize_dtype_str,
)


def is_currently_tracing(*tensors: JaxArray) -> bool:
    """Return ``True`` when symbolic or Ahead-of-Time ``ml_switcheroo_compiler`` graph tracing is active.

    Args:
        *tensors: Optional ``JaxArray`` operands checked for symbolic ``ProxyTensor`` backing.

    Returns:
        ``True`` if ``_tracer.is_tracing`` is active, ``not _compiler_config.eager_mode``,
        or any operand in ``tensors`` wraps a ``ProxyTensor``; otherwise ``False``.
    """
    return bool(
        _tracer.is_tracing
        or not _compiler_config.eager_mode
        or any(is_proxy_jax_array(arr) for arr in tensors)
    )


def is_ad_tracing() -> bool:
    """Return ``True`` when tracing inside ``zero_jax.grad`` or ``zero_jax.value_and_grad``.

    Returns:
        ``True`` if both ``_tracer.is_tracing`` and AD tracing depth are positive.
    """
    return bool(_tracer.is_tracing and jlax.control_flow._GRAD_TRACING_DEPTH[0] > 0)


def is_proxy_jax_array(arr: JaxArray) -> bool:
    """Return ``True`` when ``arr`` wraps a symbolic AoT ``ProxyTensor``.

    Args:
        arr: Candidate ``JaxArray`` instance.

    Returns:
        ``True`` if ``arr._tensor.data`` is a ``ProxyTensor``, otherwise ``False``.
    """
    return isinstance(arr._tensor.data, ProxyTensor)


def ad_broadcast(x: JaxArray, target_shape: tuple[int, ...]) -> JaxArray:
    """Broadcast ``x`` explicitly via ``jnp.broadcast_to`` during compiler AD so reverse-mode VJP reduces broadcasted axes.

    Args:
        x: Input ``JaxArray`` broadcastable to ``target_shape``.
        target_shape: Destination shape tuple.

    Returns:
        ``jnp.broadcast_to(x, target_shape)`` when ``is_ad_tracing()`` and ``x.shape != target_shape``, else ``x``.
    """
    if is_ad_tracing() and x.shape != target_shape:
        anchored = ensure_array(x + 0.0)
        return ensure_array(jnp.broadcast_to(anchored, target_shape))
    return x


def flax_sigmoid(x: ArrayLike) -> JaxArray:
    r"""Compute $\sigma(x) = \frac{1}{1 + e^{-x}}$ using scalar constants without ``ConstantOfShape``.

    Args:
        x: Input array-like operand.

    Returns:
        Elementwise sigmoid ``JaxArray`` matching the shape of ``x``.
    """
    arr = ensure_array(x)
    res: JaxArray = 1.0 / (1.0 + jnp.exp(-arr))
    return res


def flax_silu(x: ArrayLike) -> JaxArray:
    r"""Compute $\text{SiLU}(x) = x \cdot \sigma(x)$ without ``ConstantOfShape``.

    Args:
        x: Input array-like operand.

    Returns:
        Elementwise SiLU/Swish ``JaxArray`` matching the shape of ``x``.
    """
    arr = ensure_array(x)
    res: JaxArray = arr * flax_sigmoid(arr)
    return res


def _unit_basis_tensor(
    length: int,
    active_index: int,
    norm_axis: int,
    out_ndim: int,
    dtype_str: str,
) -> JaxArray:
    """Construct a constant one-hot basis tensor with ``length`` along ``norm_axis`` and ``1`` elsewhere.

    Args:
        length: Size of the stacked axis.
        active_index: Active unit coordinate in ``[0, length)``.
        norm_axis: Non-negative axis position in ``[0, out_ndim)``.
        out_ndim: Total rank of the output broadcast tensor.
        dtype_str: Canonical dtype string for the basis constant.

    Returns:
        Broadcastable unit basis ``JaxArray``.
    """
    trailing = out_ndim - 1 - norm_axis
    one_elem: Union[Scalar, NestedScalarSequence] = 1.0
    zero_elem: Union[Scalar, NestedScalarSequence] = 0.0
    for _ in range(trailing):
        one_elem = [one_elem]
        zero_elem = [zero_elem]
    axis_vals: list[Union[Scalar, NestedScalarSequence]] = []
    for idx in range(length):
        axis_vals.append(one_elem if idx == active_index else zero_elem)
    nested: NestedScalarSequence = axis_vals
    for _ in range(norm_axis):
        nested = [nested]
    return ensure_array(nested, dtype=dtype_str)


def ad_stack(items: Sequence[JaxArray], axis: int = 0) -> JaxArray:
    r"""Stack ``items`` of identical shape along ``axis`` via ``Unsqueeze``, ``Mul``, and ``Add``.

    Uses basis-vector outer-product summation $\sum_i e_i \otimes x_i$ so reverse-mode VJP
    projects upstream cotangents cleanly without ``Concatenate`` or ``Reshape``.

    Args:
        items: Non-empty sequence of ``JaxArray`` tensors with identical shape.
        axis: Target axis along which ``items`` are stacked.

    Returns:
        Stacked ``JaxArray`` with rank ``items[0].ndim + 1``.
    """
    first = items[0]
    out_ndim = first.ndim + 1
    norm_ax = axis if axis >= 0 else out_ndim + axis
    if len(items) == 1:
        single: JaxArray = ensure_array(jnp.expand_dims(first, axis=norm_ax))
        return single
    dt_str = sanitize_dtype_str(str(first.dtype).lower())
    count = len(items)
    out_shape = (*first.shape[:norm_ax], count, *first.shape[norm_ax:])
    first_exp = ad_broadcast(ensure_array(jnp.expand_dims(first, axis=norm_ax)), out_shape)
    acc: JaxArray = first_exp * _unit_basis_tensor(count, 0, norm_ax, out_ndim, dt_str)
    for idx in range(1, count):
        item_exp = ad_broadcast(ensure_array(jnp.expand_dims(items[idx], axis=norm_ax)), out_shape)
        term = item_exp * _unit_basis_tensor(count, idx, norm_ax, out_ndim, dt_str)
        acc = acc + term
    return acc


def block_projection_matrix(
    in_dim: int,
    total_dim: int,
    offset: int,
    dtype: DType = "float32",
) -> JaxArray:
    r"""Construct a constant ``(in_dim, total_dim)`` block-embedding matrix $[0 \mid I_{\text{in\_dim}} \mid 0]$.

    Args:
        in_dim: Input feature block width.
        total_dim: Total concatenated feature width.
        offset: Starting column offset of the identity block.
        dtype: Target floating-point data type.

    Returns:
        Constant ``JaxArray`` of shape ``(in_dim, total_dim)``.
    """
    rows: list[list[float]] = []
    for r_idx in range(in_dim):
        row: list[float] = []
        for c_idx in range(total_dim):
            row.append(1.0 if c_idx == offset + r_idx else 0.0)
        rows.append(row)
    return ensure_array(rows, dtype=dtype)


def linear_matmul_nd(x: JaxArray, kernel: JaxArray) -> JaxArray:
    """Contract the last axis of N-D ``x`` with axis ``0`` of 2-D ``kernel``.

    Uses ``jnp.dot`` directly in eager and AoT modes, and decomposes higher-rank inputs
    into exact 2-D ``jnp.matmul`` slices reassembled via ``ad_stack`` during compiler AD.

    Args:
        x: Input ``JaxArray`` of shape ``(..., in_features)`` with ``x.ndim >= 1``.
        kernel: Weight ``JaxArray`` of shape ``(in_features, out_features)``.

    Returns:
        Contracted ``JaxArray`` of shape ``(*x.shape[:-1], out_features)``.
    """
    if not is_ad_tracing() or x.ndim == 2:
        res_dot: JaxArray = jnp.dot(x, kernel)
        return res_dot
    if x.ndim == 1:
        x_2d = ensure_array(jnp.expand_dims(x, axis=0))
        y_2d: JaxArray = jnp.matmul(x_2d, kernel)
        res_1d: JaxArray = y_2d[0]
        return res_1d
    slices: list[JaxArray] = []
    for idx in range(x.shape[0]):
        slices.append(linear_matmul_nd(x[idx], kernel))
    return ad_stack(slices, axis=0)


def _embed_lookup_ad(table: JaxArray, idx: JaxArray, dt_str: str) -> JaxArray:
    """Compute differentiable embedding lookup via one-hot indicator projection ``OneHot(idx) @ table``.

    Args:
        table: Embedding matrix of shape ``(num_embeddings, features)``.
        idx: Integer index tensor of arbitrary rank.
        dt_str: Canonical floating-point dtype string of ``table``.

    Returns:
        Embedded ``JaxArray`` of shape ``(*idx.shape, features)``.
    """
    num_embeddings = table.shape[0]
    if idx.ndim == 0:
        idx_1d = ensure_array(jnp.expand_dims(idx, axis=0))
        out_1d = _embed_lookup_ad(table, idx_1d, dt_str)
        res_0d: JaxArray = out_1d[0]
        return res_0d
    if idx.ndim == 1:
        vocab_row = ensure_array(jnp.expand_dims(jnp.arange(num_embeddings, dtype="int32"), axis=0))
        idx_col = ensure_array(jnp.expand_dims(idx, axis=-1))
        one_hot = ensure_array((idx_col == vocab_row).astype(dt_str))
        out_2d: JaxArray = jnp.matmul(one_hot, table)
        return out_2d
    parts: list[JaxArray] = []
    for pos in range(idx.shape[0]):
        parts.append(_embed_lookup_ad(table, idx[pos], dt_str))
    return ad_stack(parts, axis=0)


def embed_lookup(table: JaxArray, idx: JaxArray) -> JaxArray:
    """Look up rows ``idx`` from ``table`` across eager, AoT ``ProvenGraph``, and compiler AD modes.

    - In eager mode: executes ``zero_jax.numpy.take(table, idx, axis=0)`` emitting an eager ``Take`` step.
    - In AoT ``ProvenGraph`` tracing mode: emits canonical ONNX ``Gather(axis=0)`` via ``table[idx]``.
    - In compiler AD mode: emits exact linear one-hot projection ``OneHot(idx) @ table``.

    Args:
        table: Embedding parameter ``JaxArray`` of shape ``(num_embeddings, features)``.
        idx: Integer token ID ``JaxArray``.

    Returns:
        Embedded ``JaxArray`` of shape ``(*idx.shape, features)``.
    """
    if not is_currently_tracing(table, idx):
        res_eager: JaxArray = jnp.take(table, idx, axis=0)
        return res_eager
    if not is_ad_tracing():
        res_aot: JaxArray = table[idx]
        return res_aot
    dt_str = sanitize_dtype_str(str(table.dtype).lower())
    return _embed_lookup_ad(table, idx, dt_str)


def rope_concat_last_axis(parts: Sequence[JaxArray], total_dim: int) -> JaxArray:
    """Concatenate ``parts`` along ``axis=-1`` across eager, AoT, and compiler AD modes.

    Args:
        parts: Sequence of ``JaxArray`` blocks sharing all leading dimensions.
        total_dim: Sum of last-axis sizes across ``parts``.

    Returns:
        Concatenated ``JaxArray`` with last dimension ``total_dim``.
    """
    if not is_currently_tracing(*parts):
        res_cat: JaxArray = jnp.concatenate(list(parts), axis=-1)
        return res_cat
    dt_str = sanitize_dtype_str(str(parts[0].dtype).lower())
    first_dim = parts[0].shape[-1]
    acc: JaxArray = linear_matmul_nd(
        parts[0], block_projection_matrix(first_dim, total_dim, 0, dtype=dt_str)
    )
    offset = first_dim
    for part in parts[1:]:
        p_dim = part.shape[-1]
        proj = block_projection_matrix(p_dim, total_dim, offset, dtype=dt_str)
        acc = acc + linear_matmul_nd(part, proj)
        offset += p_dim
    return acc


def _nest_flat_vectors(
    rows: Sequence[Sequence[float]],
    outer_dims: Sequence[int],
) -> NestedScalarSequence:
    """Pack ``rows`` (each of length ``half_dim``) into a nested list of shape ``(*outer_dims, half_dim)``.

    Args:
        rows: Sequence of ``prod(outer_dims)`` vectors, each of length ``half_dim``.
        outer_dims: Leading dimensions before ``half_dim``.

    Returns:
        Nested float sequence of shape ``(*outer_dims, half_dim)``.
    """
    if len(outer_dims) == 1:
        return [list(rows[i]) for i in range(outer_dims[0])]
    first_dim = outer_dims[0]
    rest_dims = outer_dims[1:]
    stride = int(math.prod(rest_dims))
    blocks: list[Union[Scalar, NestedScalarSequence]] = []
    for idx in range(first_dim):
        sub_rows = rows[idx * stride : (idx + 1) * stride]
        blocks.append(_nest_flat_vectors(sub_rows, rest_dims))
    return blocks


def compute_rope_cos_sin(
    x1_shape: tuple[int, ...],
    x_ndim: int,
    seq_axis: int,
    seq_len: int,
    half_dim: int,
    theta: float,
    max_seq_len: Optional[int],
    positions: Optional[ArrayLike],
    in_dt: str,
) -> tuple[JaxArray, JaxArray]:
    """Compute broadcastable ``(cos_b, sin_b)`` tensors for ``RoPE`` across eager, AoT, and AD modes.

    When ``positions`` is ``None`` or concrete, constructs leaf ``Constant`` tensors directly in
    ``bcast_shape`` without emitting traced ``Reshape``/``Unsqueeze`` ancestor nodes that would be
    traversed during reverse-mode AD. When ``positions`` is a symbolic ``ProxyTensor``, emits
    dynamic ``jnp.cos``/``jnp.sin`` graph nodes.

    Args:
        x1_shape: Shape of the half-width slice ``x[..., :half_dim]``.
        x_ndim: Rank of the full ``RoPE`` input ``x``.
        seq_axis: Negative sequence axis index (``-3`` for 4-D+, ``-2`` for 2-D/3-D).
        seq_len: Sequence length along ``seq_axis``.
        half_dim: Number of rotated frequency pairs.
        theta: Base rotational wavelength.
        max_seq_len: Optional maximum sequence length cap.
        positions: Optional explicit position tensor or sequence.
        in_dt: Canonical dtype string of ``x``.

    Returns:
        Pair ``(cos_b, sin_b)`` broadcastable against ``x1_shape``.
    """
    pos_arr: Optional[JaxArray] = (
        ensure_array(positions, dtype="float32") if positions is not None else None
    )
    pos_shape: tuple[int, ...] = pos_arr.shape if pos_arr is not None else (seq_len,)
    bcast_shape = [1] * len(x1_shape)
    pos_elems = int(math.prod(pos_shape)) if len(pos_shape) > 0 else 1
    if (
        x_ndim >= 3
        and len(x1_shape) >= 1
        and len(pos_shape) == 2
        and pos_shape[0] == x1_shape[0]
        and pos_shape[1] == seq_len
    ):
        bcast_shape[0] = x1_shape[0]
        bcast_shape[seq_axis] = seq_len
    elif pos_elems == seq_len:
        bcast_shape[seq_axis] = seq_len
    bcast_shape[-1] = half_dim

    if pos_arr is not None and is_proxy_jax_array(pos_arr):
        pos_sym = pos_arr
        if max_seq_len is not None:
            pos_sym = jnp.minimum(pos_sym, float(max(0, max_seq_len - 1)))
        freq_indices = jnp.arange(half_dim, dtype="float32")
        inv_freq = 1.0 / (theta ** (2.0 * freq_indices / float(max(2, 2 * half_dim))))
        pos_flat = jnp.reshape(pos_sym, (-1,)) if pos_sym.ndim != 1 else pos_sym
        angles = ensure_array(jnp.expand_dims(pos_flat, axis=1)) * ensure_array(
            jnp.expand_dims(inv_freq, axis=0)
        )
        cos_val = ensure_array(jnp.cos(angles), dtype=in_dt)
        sin_val = ensure_array(jnp.sin(angles), dtype=in_dt)
        return (
            ensure_array(jnp.reshape(cos_val, tuple(bcast_shape))),
            ensure_array(jnp.reshape(sin_val, tuple(bcast_shape))),
        )

    if pos_arr is None:
        raw_positions = [float(i) for i in range(seq_len)]
    else:
        flat_pos = jnp.reshape(pos_arr, (-1,))
        raw_positions = [float(flat_pos[i].item()) for i in range(flat_pos.shape[0])]

    if max_seq_len is not None:
        cap = float(max(0, max_seq_len - 1))
        raw_positions = [min(p, cap) for p in raw_positions]

    denom_dim = float(max(2, 2 * half_dim))
    inv_freqs = [1.0 / (theta ** (2.0 * float(k) / denom_dim)) for k in range(half_dim)]
    target_rows = int(math.prod(bcast_shape[:-1]))
    eff_positions = (
        raw_positions[:target_rows]
        if len(raw_positions) >= target_rows
        else (raw_positions + [0.0] * (target_rows - len(raw_positions)))
    )
    cos_rows = [[math.cos(p * inv_f) for inv_f in inv_freqs] for p in eff_positions]
    sin_rows = [[math.sin(p * inv_f) for inv_f in inv_freqs] for p in eff_positions]
    cos_nested = _nest_flat_vectors(cos_rows, bcast_shape[:-1])
    sin_nested = _nest_flat_vectors(sin_rows, bcast_shape[:-1])
    return ensure_array(cos_nested, dtype=in_dt), ensure_array(sin_nested, dtype=in_dt)


def _extract_strided_spatial_patch(
    x_group: JaxArray,
    offsets: tuple[int, ...],
    out_spatial: tuple[int, ...],
    strides: tuple[int, ...],
) -> JaxArray:
    """Extract a strided spatial patch of shape ``(N, *out_spatial, C_in_g)`` without strided ``Slice`` VJP gaps.

    Args:
        x_group: Padded input tensor of shape ``(N, *padded_spatial, C_in_g)``.
        offsets: Per-spatial-axis starting offset from kernel tap and dilation.
        out_spatial: Output spatial dimension tuple.
        strides: Per-spatial-axis convolution strides.

    Returns:
        Patch ``JaxArray`` of shape ``(N, *out_spatial, C_in_g)``.
    """
    cur = x_group
    for sp_idx, (off, out_len, st) in enumerate(zip(offsets, out_spatial, strides, strict=False)):
        ax = sp_idx + 1
        if st == 1:
            prefix = (slice(None),) * ax
            cur = cur[prefix + (slice(off, off + out_len),)]
        else:
            step_slices: list[JaxArray] = []
            prefix = (slice(None),) * ax
            for o_i in range(out_len):
                pos = off + o_i * st
                step_slices.append(cur[prefix + (pos,)])
            cur = ad_stack(step_slices, axis=ax)
    return cur


def _iter_kernel_coords(kernel_size: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Enumerate all multi-indices in ``kernel_size`` in lexicographical order.

    Args:
        kernel_size: Tuple of positive spatial kernel dimensions.

    Returns:
        List of spatial coordinate tuples.
    """
    coords: list[tuple[int, ...]] = [()]
    for dim_sz in kernel_size:
        next_coords: list[tuple[int, ...]] = []
        for prefix in coords:
            for idx in range(dim_sz):
                next_coords.append(prefix + (idx,))
        coords = next_coords
    return coords


def _pad_and_dilate_spatial_ad(
    x_nhwc: JaxArray,
    padding_pairs: Sequence[tuple[int, int]],
    lhs_dilation: tuple[int, ...],
) -> JaxArray:
    """Apply ``lhs_dilation`` and spatial zero-padding to ``x_nhwc`` without ``ConstantOfShape``.

    Args:
        x_nhwc: Input tensor of shape ``(N, *spatial, C_in)``.
        padding_pairs: Per-spatial-axis ``(pad_before, pad_after)`` pairs.
        lhs_dilation: Per-spatial-axis input dilation factors.

    Returns:
        Dilated and padded ``JaxArray``.
    """
    cur = x_nhwc
    num_spatial = len(lhs_dilation)
    for sp_idx in range(num_spatial):
        ax = sp_idx + 1
        dil = lhs_dilation[sp_idx]
        pad_lo, pad_hi = padding_pairs[sp_idx]
        if dil == 1 and pad_lo == 0 and pad_hi == 0:
            continue
        in_len = cur.shape[ax]
        prefix = (slice(None),) * ax
        zero_slice = cur[prefix + (0,)] * 0.0
        pieces: list[JaxArray] = []
        for _ in range(pad_lo):
            pieces.append(zero_slice)
        for pos in range(in_len):
            pieces.append(cur[prefix + (pos,)])
            if dil > 1 and pos < in_len - 1:
                for _ in range(dil - 1):
                    pieces.append(zero_slice)
        for _ in range(pad_hi):
            pieces.append(zero_slice)
        cur = ad_stack(pieces, axis=ax)
    return cur


def conv_spatial_ad(
    x_nhwc: JaxArray,
    kernel_hwio: JaxArray,
    strides: tuple[int, ...],
    padding_pairs: Sequence[tuple[int, int]],
    lhs_dilation: tuple[int, ...],
    kernel_dilation: tuple[int, ...],
    feature_group_count: int,
) -> JaxArray:
    """Compute exact N-D ``NHWC`` dilated grouped convolution using AD-differentiable 2-D contractions.

    Args:
        x_nhwc: Input tensor of shape ``(N, *spatial, C_in)``.
        kernel_hwio: Filter tensor of shape ``(*kernel_size, C_in // groups, C_out)``.
        strides: Spatial stride tuple.
        padding_pairs: Per-spatial-axis ``(pad_before, pad_after)`` pairs.
        lhs_dilation: Spatial input dilation tuple.
        kernel_dilation: Spatial kernel dilation tuple.
        feature_group_count: Positive channel group count.

    Returns:
        Convolved ``JaxArray`` of shape ``(N, *out_spatial, C_out)``.
    """
    x_padded = _pad_and_dilate_spatial_ad(x_nhwc, padding_pairs, lhs_dilation)
    num_spatial = len(strides)
    k_spatial = tuple(kernel_hwio.shape[i] for i in range(num_spatial))
    c_in_per_group = kernel_hwio.shape[num_spatial]
    c_out = kernel_hwio.shape[num_spatial + 1]
    out_spatial: list[int] = []
    for sp_i in range(num_spatial):
        eff_k = (k_spatial[sp_i] - 1) * kernel_dilation[sp_i] + 1
        out_spatial.append((x_padded.shape[sp_i + 1] - eff_k) // strides[sp_i] + 1)
    out_sp_tup = tuple(out_spatial)
    coords = _iter_kernel_coords(k_spatial)

    group_outputs: list[JaxArray] = []
    c_out_per_group = c_out // feature_group_count
    for g_idx in range(feature_group_count):
        if feature_group_count == 1:
            x_g = x_padded
            k_g = kernel_hwio
        else:
            in_lo = g_idx * c_in_per_group
            out_lo = g_idx * c_out_per_group
            x_g = x_padded[..., in_lo : in_lo + c_in_per_group]
            k_g = kernel_hwio[..., out_lo : out_lo + c_out_per_group]
        first_coord = coords[0]
        first_off = tuple(first_coord[i] * kernel_dilation[i] for i in range(num_spatial))
        first_patch = _extract_strided_spatial_patch(x_g, first_off, out_sp_tup, strides)
        acc_g: JaxArray = linear_matmul_nd(first_patch, k_g[first_coord])
        for coord in coords[1:]:
            offsets = tuple(coord[i] * kernel_dilation[i] for i in range(num_spatial))
            patch = _extract_strided_spatial_patch(x_g, offsets, out_sp_tup, strides)
            w_tap = k_g[coord]
            acc_g = acc_g + linear_matmul_nd(patch, w_tap)
        group_outputs.append(acc_g)

    if len(group_outputs) == 1:
        return group_outputs[0]
    return rope_concat_last_axis(group_outputs, c_out)


def _causal_float_matrix(q_len: int, kv_len: int, dt_str: str) -> JaxArray:
    """Build a constant ``(q_len, kv_len)`` lower-triangular ``1.0`` / ``0.0`` mask tensor.

    Args:
        q_len: Query sequence length.
        kv_len: Key/value sequence length.
        dt_str: Canonical floating-point dtype string.

    Returns:
        Constant ``JaxArray`` of shape ``(q_len, kv_len)``.
    """
    rows: list[list[float]] = []
    for r_i in range(q_len):
        row: list[float] = []
        for c_i in range(kv_len):
            row.append(1.0 if c_i <= r_i else 0.0)
        rows.append(row)
    return ensure_array(rows, dtype=dt_str)


def _causal_additive_bias(q_len: int, kv_len: int, dt_str: str) -> JaxArray:
    """Build a constant ``(q_len, kv_len)`` additive lower-triangular causal bias (``0.0`` / ``-1e9``).

    Args:
        q_len: Query sequence length.
        kv_len: Key/value sequence length.
        dt_str: Canonical floating-point dtype string.

    Returns:
        Additive causal bias ``JaxArray`` of shape ``(q_len, kv_len)``.
    """
    rows: list[list[float]] = []
    for r_idx in range(q_len):
        row: list[float] = []
        for c_idx in range(kv_len):
            row.append(0.0 if c_idx <= r_idx else -1e9)
        rows.append(row)
    return ensure_array(rows, dtype=dt_str)


def _extract_2d_mask_slice(
    mask_arr: JaxArray,
    batch_idx: int,
    head_idx: int,
    dt_str: str,
) -> JaxArray:
    """Project a 2-D, 3-D, or 4-D attention mask down to a 2-D ``(q_len, kv_len)`` float mask for ``(batch_idx, head_idx)``.

    Args:
        mask_arr: Boolean or numeric attention mask tensor.
        batch_idx: Active batch index.
        head_idx: Active head index.
        dt_str: Target floating-point dtype string.

    Returns:
        Float ``0.0``/``1.0`` ``JaxArray`` of shape ``(q_len, kv_len)``.
    """
    cur = ensure_array(mask_arr.astype(dt_str))
    if cur.ndim == 4:
        b_i = batch_idx if cur.shape[0] > 1 else 0
        h_i = head_idx if cur.shape[1] > 1 else 0
        return cur[b_i, h_i]
    if cur.ndim == 3:
        b_i = batch_idx if cur.shape[0] > 1 else 0
        return cur[b_i]
    return cur


def sdpa_attention_core(
    q_b: JaxArray,
    k_b: JaxArray,
    v_b: JaxArray,
    *,
    scale: Optional[float] = None,
    bias: Optional[ArrayLike] = None,
    mask: Optional[ArrayLike] = None,
    is_causal: bool = False,
    broadcast_dropout: bool = True,
    dropout_rng: PRNGKeyLike = None,
    dropout_rate: float = 0.0,
    deterministic: bool = False,
) -> tuple[JaxArray, JaxArray]:
    """Compute scaled dot-product attention ``(attended, weights)`` without ``Einsum`` AD gaps.

    In eager and AoT tracing modes, uses ``swapaxes`` + ``matmul`` + ``where`` + ``softmax``
    for compact canonical ONNX IR. During compiler AD over 4-D ``(B, T, H, D)`` tensors,
    unrolls across ``(B, H)`` into exact 2-D ``MatMul`` + ``Softmax`` contractions.

    Args:
        q_b: Query tensor of shape ``(*batch, q_len, num_heads, head_dim)``.
        k_b: Key tensor of shape ``(*batch, kv_len, num_heads, head_dim)``.
        v_b: Value tensor of shape ``(*batch, kv_len, num_heads, head_dim)``.
        scale: Optional explicit query scale factor (defaults to ``1 / sqrt(head_dim)``).
        bias: Optional additive attention bias.
        mask: Optional boolean attention mask.
        is_causal: Whether to apply a lower-triangular causal mask.
        broadcast_dropout: Whether to broadcast dropout across batch and head dimensions.
        dropout_rng: Optional PRNG key for attention dropout.
        dropout_rate: Dropout probability in ``[0.0, 1.0)``.
        deterministic: Whether dropout is disabled.

    Returns:
        Pair ``(attended, weights)`` where ``attended`` has shape ``(*batch, q_len, num_heads, head_dim)``
        and ``weights`` has shape ``(*batch, num_heads, q_len, kv_len)``.
    """
    head_dim = max(1, int(q_b.shape[-1]))
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(head_dim)))

    if is_ad_tracing() and q_b.ndim == 4:
        dt_str = sanitize_dtype_str(str(q_b.dtype).lower())
        bsz, q_len, num_heads, _ = q_b.shape
        kv_len = k_b.shape[1]
        causal_2d = _causal_float_matrix(q_len, kv_len, dt_str) if is_causal else None
        bias_arr = ensure_array(bias, dtype=dt_str) if bias is not None else None
        mask_arr = ensure_array(mask) if mask is not None else None

        batch_attended: list[JaxArray] = []
        batch_weights: list[JaxArray] = []
        for b_idx in range(bsz):
            head_attended: list[JaxArray] = []
            head_weights: list[JaxArray] = []
            qb_slice = q_b[b_idx]
            kb_slice = k_b[b_idx]
            vb_slice = v_b[b_idx]
            for h_idx in range(num_heads):
                qh = qb_slice[:, h_idx, :] * eff_scale
                kh = kb_slice[:, h_idx, :]
                vh = vb_slice[:, h_idx, :]
                scores_2d: JaxArray = jnp.matmul(qh, jnp.transpose(kh))
                if bias_arr is not None:
                    b_slice = _extract_2d_mask_slice(bias_arr, b_idx, h_idx, dt_str)
                    scores_2d = scores_2d + b_slice
                if causal_2d is not None:
                    scores_2d = scores_2d * causal_2d + (1.0 - causal_2d) * (-1e9)
                if mask_arr is not None:
                    m_2d = _extract_2d_mask_slice(mask_arr, b_idx, h_idx, dt_str)
                    scores_2d = scores_2d * m_2d + (1.0 - m_2d) * (-1e9)
                w_2d: JaxArray = jnn.softmax(scores_2d, axis=-1)
                head_weights.append(w_2d)
                head_attended.append(jnp.matmul(w_2d, vh))
            batch_weights.append(ad_stack(head_weights, axis=0))
            batch_attended.append(ad_stack(head_attended, axis=1))
        return ad_stack(batch_attended, axis=0), ad_stack(batch_weights, axis=0)

    q_scaled = q_b * eff_scale
    q_bhqd = jnp.swapaxes(q_scaled, -3, -2)
    k_bhdk = jnp.swapaxes(jnp.swapaxes(k_b, -3, -2), -2, -1)
    logits: JaxArray = jnp.matmul(q_bhqd, k_bhdk)
    if bias is not None:
        logits = logits + ensure_array(bias)
    if is_causal:
        q_len_c = int(q_b.shape[-3])
        kv_len_c = int(k_b.shape[-3])
        if is_proxy_jax_array(logits):
            dt_causal = sanitize_dtype_str(str(q_b.dtype).lower())
            logits = logits + _causal_additive_bias(q_len_c, kv_len_c, dt_causal)
        else:
            q_idx = jnp.reshape(jnp.arange(q_len_c), (q_len_c, 1))
            k_idx = jnp.reshape(jnp.arange(kv_len_c), (1, kv_len_c))
            causal_mask = k_idx <= q_idx
            logits = jnp.where(causal_mask, logits, -1e9)
    if mask is not None:
        mask_arr_e = ensure_array(mask)
        logits = jnp.where(mask_arr_e, logits, -1e9)

    weights: JaxArray = jnn.softmax(logits, axis=-1)
    if not deterministic and dropout_rate > 0.0:
        keep_prob = 1.0 - float(dropout_rate)
        rng = jrandom.PRNGKey(0) if dropout_rng is None else ensure_array(dropout_rng)
        if broadcast_dropout and weights.ndim >= 3:
            mask_shape = (1,) * (weights.ndim - 2) + (weights.shape[-2], weights.shape[-1])
        else:
            mask_shape = weights.shape
        keep_mask = jrandom.bernoulli(rng, p=keep_prob, shape=mask_shape)
        weights = jnp.where(keep_mask, weights / keep_prob, 0.0)

    v_bhkd = jnp.swapaxes(v_b, -3, -2)
    attended_bhqd: JaxArray = jnp.matmul(weights, v_bhkd)
    attended: JaxArray = jnp.swapaxes(attended_bhqd, -3, -2)
    return attended, weights


__all__ = [
    "ad_broadcast",
    "ad_stack",
    "block_projection_matrix",
    "compute_rope_cos_sin",
    "conv_spatial_ad",
    "embed_lookup",
    "flax_sigmoid",
    "flax_silu",
    "is_ad_tracing",
    "is_currently_tracing",
    "is_proxy_jax_array",
    "linear_matmul_nd",
    "rope_concat_last_axis",
    "sdpa_attention_core",
]
