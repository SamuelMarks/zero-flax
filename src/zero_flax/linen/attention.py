"""Stateless functional `MultiHeadDotProductAttention`, `MultiHeadAttention`, and `RoPE` for `zero_flax.linen`.

Supports Grouped-Query Attention (`num_kv_heads`), Q/K normalization (`normalize_qk=True`,
`qk_norm_type="layernorm" | "rmsnorm"`), causal masking (`make_causal_mask`), and
ProxyTensor-safe dynamic KV-cache updates (`lax.dynamic_update_slice`) in `"cache"`.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

from zero_jax import lax as jlax
from zero_jax import numpy as jnp

from zero_flax._ad_ops import (
    ad_stack,
    compute_rope_cos_sin,
    linear_matmul_nd,
    rope_concat_last_axis,
)
from zero_flax._errors import (
    HyperparameterDomainFault,
    ShapeDimensionDomainFault,
    raise_flax_domain_error,
)
from zero_flax.linen.linear import Dense
from zero_flax.linen.module import Module, compact
from zero_flax.linen.normalization import LayerNorm, RMSNorm
from zero_flax.nnx.attention import (
    QKNormKind,
    combine_masks,
    dot_product_attention,
    make_attention_mask,
    make_causal_mask,
)
from zero_flax.types import (
    ArrayLike,
    AttentionFnT,
    DType,
    InitializerLike,
    JaxArray,
    PrecisionSpec,
    default_bias_init,
    default_kernel_init,
    ensure_array,
    sanitize_dtype_str,
)


def _zeros_cache(shape: Tuple[int, ...]) -> JaxArray:
    """Create a zero-initialized ``float32`` KV-cache tensor of ``shape``.

    Args:
        shape: Cache tensor shape ``(*batch, max_len, num_kv_heads, head_dim)``.

    Returns:
        Zero-filled ``JaxArray``.
    """
    res: JaxArray = jnp.zeros(shape, dtype="float32")
    return res


def _zero_index() -> JaxArray:
    """Create a zero-initialized scalar ``int32`` decoding step counter.

    Returns:
        Scalar ``int32`` ``JaxArray`` equal to ``0``.
    """
    return ensure_array(0, dtype="int32")


def _split_heads(proj: JaxArray, num_heads: int, head_dim: int) -> JaxArray:
    """Split trailing ``num_heads * head_dim`` features of ``proj`` into ``(num_heads, head_dim)``.

    Uses slice stacking (avoiding ``Reshape`` VJP gaps) so both AoT ``ProvenGraph`` and
    reverse-mode compiler AD preserve exact head structure.

    Args:
        proj: Projected activation tensor of shape ``(*batch, seq_len, num_heads * head_dim)``.
        num_heads: Number of attention heads.
        head_dim: Feature dimension per head.

    Returns:
        Head-split ``JaxArray`` of shape ``(*batch, seq_len, num_heads, head_dim)``.
    """
    heads: list[JaxArray] = []
    for h_idx in range(num_heads):
        lo = h_idx * head_dim
        hi = lo + head_dim
        heads.append(proj[..., lo:hi])
    return ad_stack(heads, axis=proj.ndim - 1)


def _merge_heads(attended: JaxArray, total_dim: int) -> JaxArray:
    """Merge trailing ``(num_heads, head_dim)`` axes of ``attended`` back into ``total_dim``.

    Args:
        attended: Head-split attention output of shape ``(*batch, seq_len, num_heads, head_dim)``.
        total_dim: ``num_heads * head_dim`` concatenated width.

    Returns:
        Merged ``JaxArray`` of shape ``(*batch, seq_len, total_dim)``.
    """
    num_heads = attended.shape[-2]
    parts: list[JaxArray] = []
    for h_idx in range(num_heads):
        parts.append(attended[..., h_idx, :])
    if len(parts) == 1:
        return parts[0]
    return rope_concat_last_axis(parts, total_dim)


class MultiHeadDotProductAttention(Module):
    r"""Stateless Linen Multi-Head Dot-Product Attention supporting GQA and QK-LayerNorm/RMSNorm.

    Attributes:
        num_heads: Number of query attention heads.
        dtype: Optional computation data type.
        param_dtype: Parameter initialization data type.
        qkv_features: Optional total query projection width across all query heads.
        out_features: Optional output feature width.
        num_kv_heads: Optional number of key/value heads for Grouped-Query Attention.
        broadcast_dropout: Whether to broadcast attention dropout across batch and heads.
        dropout_rate: Attention dropout probability.
        deterministic: Optional default dropout determinism flag.
        use_bias: Whether Q/K/V and output projections include bias parameters.
        decode: Whether autoregressive KV-caching in ``"cache"`` is enabled.
        normalize_qk: Whether projected queries and keys are normalized per head.
        qk_norm_type: Normalization type applied when ``normalize_qk=True`` (``"layernorm"`` or ``"rmsnorm"``).
        use_rotary_embedding: Whether projected queries and keys are rotated with ``RoPE``.
        rope_theta: Base rotational period $\theta$ for ``RoPE``.
        qk_norm_epsilon: Numerical stability epsilon for Q/K normalizers.
        qk_zero_centered_rmsnorm: Whether ``RMSNorm`` Q/K normalizers use ``(1.0 + scale)``.
        is_causal: Whether lower-triangular causal masking is applied by default.
    """

    num_heads: int
    dtype: Optional[DType]
    param_dtype: DType
    qkv_features: Optional[int]
    out_features: Optional[int]
    num_kv_heads: Optional[int]
    broadcast_dropout: bool
    dropout_rate: float
    deterministic: Optional[bool]
    precision: PrecisionSpec
    kernel_init: InitializerLike
    out_kernel_init: InitializerLike
    bias_init: InitializerLike
    out_bias_init: InitializerLike
    use_bias: bool
    attention_fn: AttentionFnT
    decode: bool
    normalize_qk: bool
    qk_norm_type: QKNormKind
    use_rotary_embedding: bool
    rope_theta: float
    qk_norm_epsilon: float
    qk_zero_centered_rmsnorm: bool
    is_causal: bool

    def __init__(
        self,
        num_heads: int,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
        qkv_features: Optional[int] = None,
        out_features: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        broadcast_dropout: bool = True,
        dropout_rate: float = 0.0,
        deterministic: Optional[bool] = None,
        precision: PrecisionSpec = None,
        kernel_init: InitializerLike = default_kernel_init,
        out_kernel_init: InitializerLike = None,
        bias_init: InitializerLike = default_bias_init,
        out_bias_init: InitializerLike = None,
        use_bias: bool = True,
        attention_fn: AttentionFnT = None,
        decode: bool = False,
        normalize_qk: bool = False,
        qk_norm_type: Union[QKNormKind, str] = "layernorm",
        use_rotary_embedding: bool = False,
        rope_theta: float = 10000.0,
        qk_norm_epsilon: float = 1e-6,
        qk_zero_centered_rmsnorm: bool = False,
        is_causal: bool = False,
        name: Optional[str] = None,
    ) -> None:
        r"""Initialize a stateless Linen ``MultiHeadDotProductAttention`` layer.

        Args:
            num_heads: Number of query attention heads.
            dtype: Optional computation data type.
            param_dtype: Parameter initialization data type. Defaults to ``"float32"``.
            qkv_features: Optional internal Q projection feature dimension.
            out_features: Optional output feature dimension.
            num_kv_heads: Optional number of K/V heads for GQA (defaults to ``num_heads``).
            broadcast_dropout: Whether to broadcast dropout across batch/head axes.
            dropout_rate: Attention weight dropout rate. Defaults to ``0.0``.
            deterministic: Optional default flag disabling dropout when ``True``.
            precision: Optional contraction precision specification.
            kernel_init: Q/K/V projection weight initializer.
            out_kernel_init: Optional output projection weight initializer override.
            bias_init: Q/K/V projection bias initializer.
            out_bias_init: Optional output projection bias initializer override.
            use_bias: Whether Q/K/V and output projections use bias vectors. Defaults to ``True``.
            attention_fn: Optional custom attention callable.
            decode: Whether autoregressive single-step KV-cache decoding is active.
            normalize_qk: Whether to normalize projected queries and keys per head.
            qk_norm_type: Normalization variant (``"layernorm"`` or ``"rmsnorm"``).
            use_rotary_embedding: Whether to apply ``RoPE`` to projected queries and keys.
            rope_theta: Base rotational period $\theta$ when ``use_rotary_embedding=True``.
            qk_norm_epsilon: Numerical stability epsilon for ``query_ln`` and ``key_ln``.
            qk_zero_centered_rmsnorm: Whether ``RMSNorm`` Q/K normalizers use ``(1.0 + scale)``.
            is_causal: Whether to apply a lower-triangular causal attention mask by default.
            name: Optional explicit module scope name.

        Raises:
            ValueError: If ``num_heads <= 0``, if ``num_kv_heads`` does not divide ``num_heads``,
                or if ``qk_norm_type`` is invalid.
        """
        super().__init__(name=name)
        self.num_heads = int(num_heads)
        if self.num_heads <= 0:
            raise_flax_domain_error(
                HyperparameterDomainFault(
                    layer_name="linen.MultiHeadDotProductAttention",
                    param_name="num_heads",
                    actual_repr=repr(num_heads),
                    constraint=">= 1",
                    detail=f"num_heads must be positive, got {num_heads}.",
                )
            )
        resolved_kv_heads = self.num_heads if num_kv_heads is None else int(num_kv_heads)
        if resolved_kv_heads <= 0 or self.num_heads % resolved_kv_heads != 0:
            raise_flax_domain_error(
                HyperparameterDomainFault(
                    layer_name="linen.MultiHeadDotProductAttention",
                    param_name="num_kv_heads",
                    actual_repr=repr(num_kv_heads),
                    constraint=f"positive divisor of num_heads ({self.num_heads})",
                    detail=(
                        f"num_heads ({self.num_heads}) must be divisible by "
                        f"num_kv_heads ({resolved_kv_heads})."
                    ),
                )
            )
        if qk_norm_type not in ("layernorm", "rmsnorm"):
            raise_flax_domain_error(
                HyperparameterDomainFault(
                    layer_name="linen.MultiHeadDotProductAttention",
                    param_name="qk_norm_type",
                    actual_repr=repr(qk_norm_type),
                    constraint="one of ('layernorm', 'rmsnorm')",
                    detail=f"qk_norm_type must be 'layernorm' or 'rmsnorm', got {qk_norm_type!r}.",
                )
            )
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.qkv_features = None if qkv_features is None else int(qkv_features)
        self.out_features = None if out_features is None else int(out_features)
        self.num_kv_heads = resolved_kv_heads
        self.broadcast_dropout = bool(broadcast_dropout)
        self.dropout_rate = float(dropout_rate)
        self.deterministic = deterministic
        self.precision = precision
        self.kernel_init = kernel_init
        self.out_kernel_init = kernel_init if out_kernel_init is None else out_kernel_init
        self.bias_init = bias_init
        self.out_bias_init = bias_init if out_bias_init is None else out_bias_init
        self.use_bias = bool(use_bias)
        self.attention_fn = attention_fn
        self.decode = bool(decode)
        self.normalize_qk = bool(normalize_qk)
        self.qk_norm_type = "rmsnorm" if qk_norm_type == "rmsnorm" else "layernorm"
        self.use_rotary_embedding = bool(use_rotary_embedding)
        self.rope_theta = float(rope_theta)
        self.qk_norm_epsilon = float(qk_norm_epsilon)
        self.qk_zero_centered_rmsnorm = bool(qk_zero_centered_rmsnorm)
        self.is_causal = bool(is_causal)

    @compact
    def __call__(
        self,
        inputs_q: ArrayLike,
        inputs_k: Optional[ArrayLike] = None,
        inputs_v: Optional[ArrayLike] = None,
        *,
        mask: Optional[ArrayLike] = None,
        deterministic: Optional[bool] = None,
        decode: Optional[bool] = None,
        positions: Optional[ArrayLike] = None,
        is_causal: Optional[bool] = None,
    ) -> JaxArray:
        """Compute multi-head dot-product attention over ``(inputs_q, inputs_k, inputs_v)``.

        Args:
            inputs_q: Query tensor of shape ``(*batch, q_len, features)`` or ``(batch, features)``.
            inputs_k: Optional key tensor (defaults to ``inputs_q`` for self-attention).
            inputs_v: Optional value tensor (defaults to ``inputs_k``).
            mask: Optional boolean attention mask.
            deterministic: Optional override for ``self.deterministic``.
            decode: Optional override for ``self.decode``.
            positions: Optional explicit rotary position indices forwarded when ``use_rotary_embedding=True``.
            is_causal: Optional override for ``self.is_causal``.

        Returns:
            Output ``JaxArray`` of shape ``(*inputs_q.shape[:-1], out_features)``.

        Raises:
            ValueError: If ``qkv_features`` is not divisible by ``num_heads``.
        """
        q_in = ensure_array(inputs_q)
        k_in = q_in if inputs_k is None else ensure_array(inputs_k)
        v_in = k_in if inputs_v is None else ensure_array(inputs_v)

        in_features = q_in.shape[-1] if q_in.ndim > 0 else 1
        qkv_dim = in_features if self.qkv_features is None else self.qkv_features
        if qkv_dim <= 0 or qkv_dim % self.num_heads != 0:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="linen.MultiHeadDotProductAttention",
                    expected=f"qkv_features divisible by num_heads ({self.num_heads})",
                    actual_shape=q_in.shape,
                    detail=(
                        f"qkv_features ({qkv_dim}) must be a positive multiple of "
                        f"num_heads ({self.num_heads})."
                    ),
                )
            )
        out_dim = in_features if self.out_features is None else self.out_features
        head_dim = qkv_dim // self.num_heads
        kv_heads = self.num_kv_heads if self.num_kv_heads is not None else self.num_heads
        kv_dim = kv_heads * head_dim

        orig_ndim = q_in.ndim
        added_seq = False
        if orig_ndim == 2:
            q_in = ensure_array(jnp.expand_dims(q_in, axis=1))
            k_in = ensure_array(jnp.expand_dims(k_in, axis=1))
            v_in = ensure_array(jnp.expand_dims(v_in, axis=1))
            added_seq = True

        q_flat = Dense(
            qkv_dim,
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            precision=self.precision,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init,
            name="query",
        )(q_in)
        k_flat = Dense(
            kv_dim,
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            precision=self.precision,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init,
            name="key",
        )(k_in)
        v_flat = Dense(
            kv_dim,
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            precision=self.precision,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init,
            name="value",
        )(v_in)

        q_proj = _split_heads(q_flat, self.num_heads, head_dim)
        k_proj = _split_heads(k_flat, kv_heads, head_dim)
        v_proj = _split_heads(v_flat, kv_heads, head_dim)

        if self.normalize_qk:
            if self.qk_norm_type == "rmsnorm":
                q_proj = RMSNorm(
                    epsilon=self.qk_norm_epsilon,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    zero_centered=self.qk_zero_centered_rmsnorm,
                    name="query_ln",
                )(q_proj)
                k_proj = RMSNorm(
                    epsilon=self.qk_norm_epsilon,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    zero_centered=self.qk_zero_centered_rmsnorm,
                    name="key_ln",
                )(k_proj)
            else:
                q_proj = LayerNorm(
                    epsilon=self.qk_norm_epsilon,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    use_bias=False,
                    name="query_ln",
                )(q_proj)
                k_proj = LayerNorm(
                    epsilon=self.qk_norm_epsilon,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    use_bias=False,
                    name="key_ln",
                )(k_proj)

        if self.use_rotary_embedding:
            rope_mod = RoPE(theta=self.rope_theta, name="rope")
            q_proj = rope_mod(q_proj, positions=positions)
            k_proj = rope_mod(k_proj, positions=positions)

        do_decode = bool(decode if decode is not None else self.decode)
        if do_decode:
            cache_shape = k_proj.shape
            cached_k = self.variable("cache", "cached_key", _zeros_cache, cache_shape)
            cached_v = self.variable("cache", "cached_value", _zeros_cache, cache_shape)
            cache_idx = self.variable("cache", "cache_index", _zero_index)
            if not self.is_initializing():
                idx_arr = ensure_array(cache_idx.value, dtype="int32")
                cur_k = cached_k.value
                cur_v = cached_v.value
                step_len = k_proj.shape[-3]
                max_len = cur_k.shape[-3]
                seq_axis = cur_k.ndim - 3
                zero_i = ensure_array(0, dtype="int32")
                starts: list[JaxArray] = []
                for ax_i in range(cur_k.ndim):
                    starts.append(idx_arr if ax_i == seq_axis else zero_i)
                next_k = ensure_array(jlax.dynamic_update_slice(cur_k, k_proj, tuple(starts)))
                next_v = ensure_array(jlax.dynamic_update_slice(cur_v, v_proj, tuple(starts)))
                if self.is_mutable_collection("cache"):
                    cached_k.value = next_k
                    cached_v.value = next_v
                    cache_idx.value = ensure_array(idx_arr + step_len)
                k_proj = next_k
                v_proj = next_v
                if mask is None:
                    k_pos = jnp.reshape(jnp.arange(max_len, dtype="int32"), (1, max_len))
                    q_pos = (
                        jnp.reshape(jnp.arange(step_len, dtype="int32"), (step_len, 1)) + idx_arr
                    )
                    mask = k_pos <= q_pos

        det = bool(
            True
            if (deterministic is None and self.deterministic is None)
            else (deterministic if deterministic is not None else self.deterministic)
        )
        eff_causal = bool(self.is_causal if is_causal is None else is_causal) and not do_decode
        drop_key = self.make_rng("dropout") if (not det and self.dropout_rate > 0.0) else None

        if self.attention_fn is not None:
            attn_heads = ensure_array(
                self.attention_fn(
                    q_proj,
                    k_proj,
                    v_proj,
                    mask=mask,
                    dropout_rng=drop_key,
                    dropout_rate=self.dropout_rate,
                    broadcast_dropout=self.broadcast_dropout,
                    deterministic=det,
                    dtype=self.dtype,
                    precision=self.precision,
                )
            )
        else:
            attn_heads = dot_product_attention(
                q_proj,
                k_proj,
                v_proj,
                mask=mask,
                dropout_rng=drop_key,
                dropout_rate=self.dropout_rate,
                broadcast_dropout=self.broadcast_dropout,
                deterministic=det,
                dtype=self.dtype,
                precision=self.precision,
                is_causal=eff_causal,
            )

        merged = _merge_heads(attn_heads, qkv_dim)
        output = Dense(
            out_dim,
            use_bias=self.use_bias,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            precision=self.precision,
            kernel_init=self.out_kernel_init,
            bias_init=self.out_bias_init,
            name="out",
        )(merged)
        if added_seq:
            squeezed: JaxArray = output[:, 0, :]
            return squeezed
        return output


class MultiHeadAttention(MultiHeadDotProductAttention):
    """Alias subclass for ``linen.MultiHeadDotProductAttention``."""


class RoPE(Module):
    r"""Stateless Linen Rotary Positional Embedding (`RoPE`) supporting 2-D, 3-D, and 4-D inputs.

    Attributes:
        theta: Base rotational wavelength $\theta$.
        embedding_size: Optional even feature width to rotate (defaults to ``inputs.shape[-1]``).
        max_seq_len: Optional maximum sequence length cap.
    """

    theta: float
    embedding_size: Optional[int]
    max_seq_len: Optional[int]

    def __init__(
        self,
        theta: float = 10000.0,
        embedding_size: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        r"""Initialize a stateless Linen ``RoPE`` module.

        Args:
            theta: Base rotational period $\theta$. Defaults to ``10000.0``.
            embedding_size: Optional positive even dimension size to rotate.
            max_seq_len: Optional maximum sequence length cap.
            name: Optional explicit module scope name.

        Raises:
            ValueError: If ``embedding_size`` is provided and is not a positive even integer.
        """
        super().__init__(name=name)
        self.theta = float(theta)
        if embedding_size is not None:
            emb_sz = int(embedding_size)
            if emb_sz <= 0 or emb_sz % 2 != 0:
                raise_flax_domain_error(
                    HyperparameterDomainFault(
                        layer_name="linen.RoPE",
                        param_name="embedding_size",
                        actual_repr=repr(embedding_size),
                        constraint="positive even integer",
                        detail=f"linen.RoPE embedding_size must be positive and even, got {embedding_size}.",
                    )
                )
            self.embedding_size = emb_sz
        else:
            self.embedding_size = None
        self.max_seq_len = None if max_seq_len is None else int(max_seq_len)

    @compact
    def __call__(
        self,
        inputs: ArrayLike,
        positions: Optional[ArrayLike] = None,
    ) -> JaxArray:
        """Apply Rotary Positional Embedding to 2-D, 3-D ``(B, T, D)``, or 4-D ``(B, T, H, head_dim)`` ``inputs``.

        Args:
            inputs: Activation tensor to rotate.
            positions: Optional explicit position indices.

        Returns:
            Position-rotated ``JaxArray`` matching the shape and dtype of ``inputs``.

        Raises:
            ValueError: If ``inputs.shape[-1] < self.embedding_size``.
        """
        x = ensure_array(inputs)
        if x.ndim < 2:
            return x
        if self.embedding_size is not None and x.shape[-1] < self.embedding_size:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="linen.RoPE",
                    expected=f"last_dim >= {self.embedding_size}",
                    actual_shape=x.shape,
                    detail=(
                        f"linen.RoPE input last dimension ({x.shape[-1]}) is smaller than "
                        f"embedding_size ({self.embedding_size})."
                    ),
                )
            )
        feat_dim = self.embedding_size if self.embedding_size is not None else x.shape[-1]
        half_dim = feat_dim // 2
        if half_dim == 0:
            return x

        seq_axis = -3 if x.ndim >= 4 else -2
        seq_len = x.shape[seq_axis]
        in_dt = sanitize_dtype_str(str(x.dtype).lower())
        x1 = x[..., :half_dim]
        x2 = x[..., half_dim : 2 * half_dim]
        cos_b, sin_b = compute_rope_cos_sin(
            x1.shape,
            x.ndim,
            seq_axis,
            seq_len,
            half_dim,
            self.theta,
            self.max_seq_len,
            positions,
            in_dt,
        )
        rot_x1 = x1 * cos_b - x2 * sin_b
        rot_x2 = x1 * sin_b + x2 * cos_b
        if x.shape[-1] > 2 * half_dim:
            rest = x[..., 2 * half_dim :]
            return rope_concat_last_axis([rot_x1, rot_x2, rest], x.shape[-1])
        return rope_concat_last_axis([rot_x1, rot_x2], 2 * half_dim)


RotaryEmbedding = RoPE

__all__ = [
    "MultiHeadAttention",
    "MultiHeadDotProductAttention",
    "RoPE",
    "RotaryEmbedding",
    "combine_masks",
    "dot_product_attention",
    "linear_matmul_nd",
    "make_attention_mask",
    "make_causal_mask",
]
