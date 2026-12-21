"""Multi-head attention, Rotary Positional Embedding (`RoPE`), and `PReLU` for zero-flax NNX.

This module implements `MultiHeadAttention`, `MultiHeadDotProductAttention`,
`dot_product_attention`, `RoPE`, and `PReLU` with exact `flax_nnx_v0.12.10`
parameter signatures and mathematical forward-pass execution.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Optional, Protocol, TypeAlias, Union

from zero_jax import lax as jlax
from zero_jax import numpy as jnp

from zero_flax._ad_ops import (
    ad_stack,
    compute_rope_cos_sin,
    is_ad_tracing,
    is_proxy_jax_array,
    rope_concat_last_axis,
    sdpa_attention_core,
)
from zero_flax._errors import (
    HyperparameterDomainFault,
    ShapeDimensionDomainFault,
    raise_flax_domain_error,
)
from zero_flax.nnx.linear import LinearGeneral
from zero_flax.nnx.module import Module
from zero_flax.nnx.normalization import LayerNorm, RMSNorm
from zero_flax.nnx.rnglib import Rngs, RngStream, resolve_rng_key
from zero_flax.nnx.variables import Cache, Intermediate, Param
from zero_flax.types import (
    EMPTY_METADATA,
    ArrayLike,
    AttentionFnT,
    DotGeneralLike,
    DotGeneralT,
    DType,
    InitializerLike,
    JaxArray,
    MetadataMapping,
    PrecisionSpec,
    PRNGKeyLike,
    PromoteDtypeFn,
    default_bias_init,
    default_kernel_init,
    default_promote_dtype,
    ensure_array,
    ones_init,
    sanitize_dtype_str,
)


class PairwiseMaskFnProtocol(Protocol):
    """Protocol for binary pairwise mask comparison callables."""

    def __call__(self, lhs: JaxArray, rhs: JaxArray) -> JaxArray:
        """Compare broadcasted query and key mask tensors elementwise.

        Args:
            lhs: Expanded query mask tensor.
            rhs: Expanded key mask tensor.

        Returns:
            Elementwise boolean or numeric comparison ``JaxArray``.
        """


class QKNormCallableProtocol(Protocol):
    """Protocol for custom query/key normalization modules or callables."""

    def __call__(self, x: ArrayLike) -> ArrayLike:
        """Normalize projected query or key head activations.

        Args:
            x: Projected query or key tensor of shape ``(*batch, seq_len, num_heads, head_dim)``.

        Returns:
            Normalized tensor of identical shape.
        """


QKNormLayerType: TypeAlias = Union[LayerNorm, RMSNorm, QKNormCallableProtocol]
QKNormKind: TypeAlias = Literal["layernorm", "rmsnorm"]


def make_attention_mask(
    query_input: ArrayLike,
    key_input: ArrayLike,
    pairwise_fn: Optional[PairwiseMaskFnProtocol] = None,
    extra_batch_dims: int = 0,
    dtype: DType = "bool",
) -> JaxArray:
    """Construct a broadcastable pairwise attention mask of shape ``(*batch, 1, ..., q_len, kv_len)``.

    Args:
        query_input: Query token/padding tensor of shape ``(*batch_dims, q_len)``.
        key_input: Key token/padding tensor of shape ``(*batch_dims, kv_len)``.
        pairwise_fn: Optional pairwise combiner (defaults to ``(q > 0) * (k > 0)``).
        extra_batch_dims: Number of additional singleton broadcast axes inserted after batch dims.
        dtype: Output mask data type. Defaults to ``"bool"``.

    Returns:
        Attention mask ``JaxArray`` of shape ``(*batch_dims, *(1,) * (1 + extra_batch_dims), q_len, kv_len)``.
    """
    q_arr = ensure_array(query_input)
    k_arr = ensure_array(key_input)
    q_exp = ensure_array(jnp.expand_dims(q_arr, axis=-1))
    k_exp = ensure_array(jnp.expand_dims(k_arr, axis=-2))
    if pairwise_fn is not None:
        mask = pairwise_fn(q_exp, k_exp)
    else:
        q_pos = ensure_array((q_exp > 0).astype("int32"))
        k_pos = ensure_array((k_exp > 0).astype("int32"))
        mask = (q_pos * k_pos) > 0
    insert_axis = max(0, mask.ndim - 2)
    for _ in range(1 + max(0, int(extra_batch_dims))):
        mask = ensure_array(jnp.expand_dims(mask, axis=insert_axis))
    return ensure_array(mask.astype(dtype))


def make_causal_mask(
    x: ArrayLike,
    extra_batch_dims: int = 0,
    dtype: DType = "bool",
) -> JaxArray:
    """Construct a causal autoregressive attention mask for token sequence ``x``.

    For ``x`` of shape ``(*batch_dims, seq_len)``, produces a lower-triangular mask of
    shape ``(*batch_dims, *(1,) * (1 + extra_batch_dims), seq_len, seq_len)`` where position
    ``i`` attends only to positions ``j <= i``.

    Args:
        x: Token or sequence tensor whose last axis is ``seq_len`` (or 3-D ``(B, T, D)``).
        extra_batch_dims: Number of extra singleton dimensions inserted before ``(seq_len, seq_len)``.
        dtype: Output mask data type. Defaults to ``"bool"``.

    Returns:
        Lower-triangular causal mask ``JaxArray``.
    """
    arr = ensure_array(x)
    seq_len = arr.shape[-1] if arr.ndim > 0 else 1
    batch_dims = arr.shape[:-1] if arr.ndim > 1 else ()
    row_idx = ensure_array(jnp.expand_dims(jnp.arange(seq_len, dtype="int32"), axis=1))
    col_idx = ensure_array(jnp.expand_dims(jnp.arange(seq_len, dtype="int32"), axis=0))
    cur = ensure_array((col_idx <= row_idx).astype(dtype))
    for _ in range(1 + max(0, int(extra_batch_dims))):
        cur = ensure_array(jnp.expand_dims(cur, axis=0))
    if batch_dims:
        target_shape = (*batch_dims, *cur.shape)
        cur = ensure_array(jnp.broadcast_to(cur, target_shape))
    return cur


def combine_masks(
    *masks: Optional[ArrayLike],
    dtype: DType = "bool",
) -> Optional[JaxArray]:
    """Combine multiple optional attention masks via logical conjunction.

    Args:
        *masks: Optional mask tensors broadcastable to a common attention mask shape.
        dtype: Output mask data type. Defaults to ``"bool"``.

    Returns:
        Combined ``JaxArray`` mask cast to ``dtype``, or ``None`` if all inputs are ``None``.
    """
    acc: Optional[JaxArray] = None
    for item in masks:
        if item is None:
            continue
        m_bool = ensure_array(ensure_array(item).astype("bool"))
        acc = m_bool if acc is None else ensure_array(jnp.logical_and(acc, m_bool))
    if acc is None:
        return None
    return ensure_array(acc.astype(dtype))


def _assert_axis_dim(tensor: JaxArray, axis: int, expected: int) -> None:
    """Validate that ``tensor`` has size ``expected`` along ``axis`` via ``zero_chex``.

    Args:
        tensor: Input ``JaxArray`` to validate.
        axis: Axis index to check.
        expected: Expected dimension size along ``axis``.
    """
    from zero_chex.assertions import assert_axis_dimension

    assert_axis_dimension(tensor, axis, expected)


def _maybe_repeat_kv_heads(kv_b: JaxArray, num_q_heads: int) -> JaxArray:
    """Repeat key or value heads in contiguous groups to match ``num_q_heads`` for GQA.

    Expands ``[kv_0, kv_1]`` with ``repeats = num_q_heads // num_kv_heads = 2`` into
    ``[kv_0, kv_0, kv_1, kv_1]`` (``kv_i = h_i // repeats``), matching PyTorch ``repeat_kv``,
    JAX ``dot_product_attention``, Gemma 4, and Qwen 3 Grouped-Query Attention semantics.

    Args:
        kv_b: Key or value tensor of shape ``(*batch, kv_len, num_kv_heads, head_dim)``.
        num_q_heads: Number of query attention heads.

    Returns:
        Contiguously group-repeated ``JaxArray`` of shape ``(*batch, kv_len, num_q_heads, head_dim)``.
    """
    num_kv_heads = kv_b.shape[-2]
    if num_q_heads == num_kv_heads or num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return kv_b
    repeats = num_q_heads // num_kv_heads
    if is_ad_tracing():
        heads: list[JaxArray] = []
        for h_i in range(num_q_heads):
            kv_i = h_i // repeats
            heads.append(kv_b[..., kv_i, :])
        return ad_stack(heads, axis=kv_b.ndim - 2)
    expanded = ensure_array(jnp.expand_dims(kv_b, axis=-2))
    bcast_shape = (*kv_b.shape[:-2], num_kv_heads, repeats, kv_b.shape[-1])
    broadcasted = ensure_array(jnp.broadcast_to(expanded, bcast_shape))
    target_shape = (*kv_b.shape[:-2], num_q_heads, kv_b.shape[-1])
    return ensure_array(jnp.reshape(broadcasted, target_shape))


def _compute_attention_weights(
    q_b: JaxArray,
    k_b: JaxArray,
    bias: Optional[ArrayLike] = None,
    mask: Optional[ArrayLike] = None,
    broadcast_dropout: bool = True,
    dropout_rng: PRNGKeyLike = None,
    dropout_rate: float = 0.0,
    deterministic: bool = False,
    scale: Optional[float] = None,
    is_causal: bool = False,
) -> JaxArray:
    """Compute normalized (and optionally dropped-out) attention weights.

    Args:
        q_b: Batched query tensor of shape ``(*batch, q_len, num_heads, head_dim)``.
        k_b: Batched key tensor of shape ``(*batch, kv_len, num_kv_heads, head_dim)``.
        bias: Optional additive attention bias.
        mask: Optional boolean attention mask.
        broadcast_dropout: Whether to broadcast dropout across batch and head dimensions.
        dropout_rng: Optional PRNG key for attention dropout.
        dropout_rate: Attention dropout probability.
        deterministic: Whether dropout is disabled.
        scale: Optional explicit scaling factor for queries (defaults to ``1 / sqrt(head_dim)``).
        is_causal: Whether to apply a lower-triangular causal attention mask.

    Returns:
        Attention weight tensor of shape ``(*batch, num_heads, q_len, kv_len)``.
    """
    k_rep = _maybe_repeat_kv_heads(k_b, q_b.shape[-2])
    _, weights = sdpa_attention_core(
        q_b,
        k_rep,
        k_rep,
        scale=scale,
        bias=bias,
        mask=mask,
        is_causal=is_causal,
        broadcast_dropout=broadcast_dropout,
        dropout_rng=dropout_rng,
        dropout_rate=dropout_rate,
        deterministic=deterministic,
    )
    return weights


def dot_product_attention(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    bias: Optional[ArrayLike] = None,
    mask: Optional[ArrayLike] = None,
    broadcast_dropout: bool = True,
    dropout_rng: PRNGKeyLike = None,
    dropout_rate: float = 0.0,
    deterministic: bool = False,
    dtype: Optional[DType] = None,
    precision: PrecisionSpec = None,
    module: Optional[Module] = None,
    *,
    scale: Optional[float] = None,
    is_causal: bool = False,
) -> JaxArray:
    r"""Compute scaled dot-product attention ``softmax(Q K^T / sqrt(d_k) + B) V``.

    Args:
        query: Query tensor of shape ``(*batch, q_len, num_heads, head_dim)`` or ``(q_len, num_heads, head_dim)``.
        key: Key tensor of shape ``(*batch, kv_len, num_kv_heads, head_dim)`` or ``(kv_len, num_kv_heads, head_dim)``.
        value: Value tensor of shape ``(*batch, kv_len, num_kv_heads, head_dim)`` or ``(kv_len, num_kv_heads, head_dim)``.
        bias: Optional additive attention bias broadcastable to attention logits.
        mask: Optional boolean attention mask where ``False`` entries are masked with ``-1e9``.
        broadcast_dropout: Whether to broadcast the dropout mask across batch and head dimensions.
        dropout_rng: Optional PRNG key used when ``dropout_rate > 0.0`` and ``not deterministic``.
        dropout_rate: Dropout probability in ``[0.0, 1.0)`` applied to attention weights.
        deterministic: Whether to disable attention dropout.
        dtype: Optional computation data type.
        precision: Optional contraction precision specification.
        module: Optional calling ``Module`` instance in which to sow ``attention_weights``.
        scale: Optional explicit scaling factor for queries (defaults to ``1 / sqrt(head_dim)``).
        is_causal: Whether to apply a lower-triangular causal attention mask.

    Returns:
        Attended value ``JaxArray`` of the same shape as ``query``.
    """
    _ = precision
    q = ensure_array(query, dtype=dtype)
    k = ensure_array(key, dtype=dtype)
    v = ensure_array(value, dtype=dtype)

    if q.ndim == 3:
        q_b = jnp.expand_dims(q, axis=0)
        k_b = jnp.expand_dims(k, axis=0)
        v_b = jnp.expand_dims(v, axis=0)
        squeeze_batch = True
    else:
        q_b = q
        k_b = k
        v_b = v
        squeeze_batch = False

    from zero_chex.assertions import assert_axis_dimension, assert_equal_rank

    assert_equal_rank([q_b, k_b, v_b])
    assert_axis_dimension(k_b, -1, int(q_b.shape[-1]))

    num_q_heads = q_b.shape[-2]
    k_b = _maybe_repeat_kv_heads(k_b, num_q_heads)
    v_b = _maybe_repeat_kv_heads(v_b, num_q_heads)

    attended, weights = sdpa_attention_core(
        q_b,
        k_b,
        v_b,
        scale=scale,
        bias=bias,
        mask=mask,
        is_causal=is_causal,
        broadcast_dropout=broadcast_dropout,
        dropout_rng=dropout_rng,
        dropout_rate=dropout_rate,
        deterministic=deterministic,
    )
    if module is not None:
        sown = weights[0] if squeeze_batch else weights
        module.register_variable("attention_weights", Intermediate(sown))

    if squeeze_batch:
        return attended[0]
    return attended


class MultiHeadAttention(Module):
    r"""Multi-Head Dot-Product Attention module supporting grouped-query attention and QK norm.

    Attributes:
        num_heads: Number of query attention heads.
        in_features: Input query feature dimension.
        qkv_features: Total internal projection dimension across all heads.
        out_features: Output feature dimension.
        in_kv_features: Input key/value feature dimension.
        num_kv_heads: Number of key/value heads (for Grouped-Query Attention).
        head_dim: Feature dimension per head (``qkv_features // num_heads``).
        query: ``LinearGeneral`` projection for queries.
        key: ``LinearGeneral`` projection for keys.
        value: ``LinearGeneral`` projection for values.
        out: ``LinearGeneral`` output projection.
        query_ln: Optional ``LayerNorm`` applied to projected queries when ``normalize_qk=True``.
        key_ln: Optional ``LayerNorm`` applied to projected keys when ``normalize_qk=True``.
    """

    num_heads: int
    in_features: int
    qkv_features: int
    out_features: int
    in_kv_features: int
    num_kv_heads: int
    head_dim: int
    dtype: Optional[DType]
    param_dtype: DType
    broadcast_dropout: bool
    dropout_rate: float
    deterministic: Optional[bool]
    precision: PrecisionSpec
    use_bias: bool
    attention_fn: AttentionFnT
    decode: Optional[bool]
    normalize_qk: bool
    qk_norm_type: QKNormKind
    qk_norm_epsilon: float
    qk_zero_centered_rmsnorm: bool
    use_rotary_embedding: bool
    rope_theta: float
    is_causal: bool
    keep_rngs: bool
    rngs: Optional[Union[Rngs, RngStream]]
    query: LinearGeneral
    key: LinearGeneral
    value: LinearGeneral
    out: LinearGeneral
    query_ln: Optional[QKNormLayerType]
    key_ln: Optional[QKNormLayerType]
    rope: Optional[RoPE]
    cached_key: Optional[Cache[JaxArray]]
    cached_value: Optional[Cache[JaxArray]]
    cache_index: Optional[Cache[Union[int, JaxArray]]]
    attention_weights: Optional[Intermediate[JaxArray]]

    def __init__(
        self,
        num_heads: int,
        in_features: int,
        qkv_features: Optional[int] = None,
        out_features: Optional[int] = None,
        in_kv_features: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        *,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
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
        decode: Optional[bool] = None,
        normalize_qk: bool = False,
        qk_norm_type: Union[QKNormKind, str] = "layernorm",
        query_ln: Optional[QKNormLayerType] = None,
        key_ln: Optional[QKNormLayerType] = None,
        qkv_promote_dtype: PromoteDtypeFn = default_promote_dtype,
        out_promote_dtype: PromoteDtypeFn = default_promote_dtype,
        ln_promote_dtype: PromoteDtypeFn = default_promote_dtype,
        rngs: Optional[Union[Rngs, RngStream]] = None,
        keep_rngs: bool = True,
        kernel_metadata: MetadataMapping = EMPTY_METADATA,
        out_kernel_metadata: MetadataMapping = EMPTY_METADATA,
        bias_metadata: MetadataMapping = EMPTY_METADATA,
        out_bias_metadata: MetadataMapping = EMPTY_METADATA,
        query_ln_scale_metadata: MetadataMapping = EMPTY_METADATA,
        key_ln_scale_metadata: MetadataMapping = EMPTY_METADATA,
        qkv_dot_general: DotGeneralLike = None,
        qkv_dot_general_cls: Optional[type[DotGeneralT]] = None,
        out_dot_general_cls: Optional[type[DotGeneralT]] = None,
        out_dot_general: DotGeneralLike = None,
        use_rotary_embedding: bool = False,
        rope_theta: float = 10000.0,
        qk_norm_epsilon: float = 1e-6,
        qk_zero_centered_rmsnorm: bool = False,
        is_causal: bool = False,
    ) -> None:
        r"""Initialize a MultiHeadAttention layer.

        Args:
            num_heads: Number of query attention heads.
            in_features: Input feature dimension for queries.
            qkv_features: Total internal projection dimension across heads; defaults to ``in_features``.
            out_features: Output feature dimension; defaults to ``in_features``.
            in_kv_features: Input feature dimension for keys and values; defaults to ``in_features``.
            num_kv_heads: Optional number of key/value heads (defaults to ``num_heads``).
            dtype: Computation data type.
            param_dtype: Parameter initialization data type.
            broadcast_dropout: Whether to broadcast attention dropout masks across batches.
            dropout_rate: Attention weight dropout rate.
            deterministic: Default flag controlling whether attention dropout is disabled.
            precision: Numerical precision specification.
            kernel_init: Initializer for Q/K/V projection weights.
            out_kernel_init: Optional initializer override for the output projection weights.
            bias_init: Initializer for Q/K/V projection biases.
            out_bias_init: Optional initializer override for the output projection bias.
            use_bias: Whether Q/K/V and output projections include bias parameters.
            attention_fn: Attention computation callable (defaults to ``dot_product_attention``).
            decode: Whether to operate in autoregressive single-step decoding mode by default.
            normalize_qk: Whether to apply Q/K normalization to projected queries and keys.
            qk_norm_type: Q/K normalization type (``"layernorm"`` or ``"rmsnorm"``).
            query_ln: Optional custom normalization module or callable override for queries.
            key_ln: Optional custom normalization module or callable override for keys.
            qkv_promote_dtype: Dtype promotion callable for Q/K/V projections.
            out_promote_dtype: Dtype promotion callable for the output projection.
            ln_promote_dtype: Dtype promotion callable for Q/K normalizers.
            rngs: Random number generator stream(s).
            keep_rngs: Whether to store the ``rngs`` stream for runtime dropout.
            kernel_metadata: Metadata mapping for Q/K/V kernels.
            out_kernel_metadata: Metadata mapping for the output kernel.
            bias_metadata: Metadata mapping for Q/K/V biases.
            out_bias_metadata: Metadata mapping for the output bias.
            query_ln_scale_metadata: Metadata mapping for ``query_ln`` scale.
            key_ln_scale_metadata: Metadata mapping for ``key_ln`` scale.
            qkv_dot_general: Optional ``dot_general`` callable for Q/K/V projections.
            qkv_dot_general_cls: Optional ``DotGeneralT`` class for Q/K/V projections.
            out_dot_general_cls: Optional ``DotGeneralT`` class for the output projection.
            out_dot_general: Optional ``dot_general`` callable for the output projection.
            use_rotary_embedding: Whether to apply ``RoPE`` to projected queries and keys.
            rope_theta: Base rotational period $\theta$ when ``use_rotary_embedding=True``.
            qk_norm_epsilon: Numerical stability epsilon for ``query_ln`` and ``key_ln``.
            qk_zero_centered_rmsnorm: Whether ``RMSNorm`` Q/K normalizers use ``(1.0 + scale)``.
            is_causal: Whether to apply a lower-triangular causal attention mask by default.

        Raises:
            ValueError: If ``qkv_features`` is not divisible by ``num_heads``, if
                ``num_heads`` is not divisible by ``num_kv_heads``, or if ``qk_norm_type``
                is neither ``"layernorm"`` nor ``"rmsnorm"``.
        """
        super().__init__()
        self.num_heads = int(num_heads)
        self.in_features = int(in_features)
        resolved_qkv = self.in_features if qkv_features is None else int(qkv_features)
        if resolved_qkv <= 0 or resolved_qkv % self.num_heads != 0:
            raise_flax_domain_error(
                HyperparameterDomainFault(
                    layer_name="MultiHeadAttention",
                    param_name="qkv_features",
                    actual_repr=repr(resolved_qkv),
                    constraint=f"positive multiple of num_heads ({self.num_heads})",
                    detail=(
                        f"qkv_features ({resolved_qkv}) must be a positive multiple of "
                        f"num_heads ({self.num_heads})."
                    ),
                )
            )
        self.qkv_features = resolved_qkv
        self.out_features = self.in_features if out_features is None else int(out_features)
        self.in_kv_features = self.in_features if in_kv_features is None else int(in_kv_features)
        self.num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else self.num_heads
        if self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads != 0:
            raise_flax_domain_error(
                HyperparameterDomainFault(
                    layer_name="MultiHeadAttention",
                    param_name="num_kv_heads",
                    actual_repr=repr(self.num_kv_heads),
                    constraint=f"positive divisor of num_heads ({self.num_heads})",
                    detail=(
                        f"num_heads ({self.num_heads}) must be divisible by "
                        f"num_kv_heads ({self.num_kv_heads})."
                    ),
                )
            )
        self.head_dim = self.qkv_features // self.num_heads

        self.dtype = dtype
        self.param_dtype = param_dtype
        self.broadcast_dropout = bool(broadcast_dropout)
        self.dropout_rate = float(dropout_rate)
        self.deterministic = deterministic
        self.precision = precision
        self.use_bias = bool(use_bias)
        self.attention_fn = attention_fn
        self.decode = decode
        self.normalize_qk = bool(normalize_qk)
        if qk_norm_type not in ("layernorm", "rmsnorm"):
            raise_flax_domain_error(
                HyperparameterDomainFault(
                    layer_name="MultiHeadAttention",
                    param_name="qk_norm_type",
                    actual_repr=repr(qk_norm_type),
                    constraint="one of ('layernorm', 'rmsnorm')",
                    detail=(
                        f"MultiHeadAttention qk_norm_type must be 'layernorm' or 'rmsnorm', "
                        f"got {qk_norm_type!r}."
                    ),
                )
            )
        self.qk_norm_type = "rmsnorm" if qk_norm_type == "rmsnorm" else "layernorm"
        self.qk_norm_epsilon = float(qk_norm_epsilon)
        self.qk_zero_centered_rmsnorm = bool(qk_zero_centered_rmsnorm)
        self.use_rotary_embedding = bool(use_rotary_embedding)
        self.rope_theta = float(rope_theta)
        self.is_causal = bool(is_causal)
        self.keep_rngs = bool(keep_rngs)
        if self.keep_rngs and isinstance(rngs, (Rngs, RngStream)):
            self.rngs = self.register_child("rngs", rngs)
        else:
            self.rngs = None

        init_rngs: Union[Rngs, RngStream] = rngs if rngs is not None else Rngs(0)
        eff_out_k_init = kernel_init if out_kernel_init is None else out_kernel_init
        eff_out_b_init = bias_init if out_bias_init is None else out_bias_init

        self.query = self.register_child(
            "query",
            LinearGeneral(
                self.in_features,
                (self.num_heads, self.head_dim),
                use_bias=self.use_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=kernel_init,
                bias_init=bias_init,
                precision=precision,
                promote_dtype=qkv_promote_dtype,
                dot_general=qkv_dot_general,
                dot_general_cls=qkv_dot_general_cls,
                rngs=init_rngs,
                kernel_metadata=kernel_metadata,
                bias_metadata=bias_metadata,
            ),
        )
        self.key = self.register_child(
            "key",
            LinearGeneral(
                self.in_kv_features,
                (self.num_kv_heads, self.head_dim),
                use_bias=self.use_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=kernel_init,
                bias_init=bias_init,
                precision=precision,
                promote_dtype=qkv_promote_dtype,
                dot_general=qkv_dot_general,
                dot_general_cls=qkv_dot_general_cls,
                rngs=init_rngs,
                kernel_metadata=kernel_metadata,
                bias_metadata=bias_metadata,
            ),
        )
        self.value = self.register_child(
            "value",
            LinearGeneral(
                self.in_kv_features,
                (self.num_kv_heads, self.head_dim),
                use_bias=self.use_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=kernel_init,
                bias_init=bias_init,
                precision=precision,
                promote_dtype=qkv_promote_dtype,
                dot_general=qkv_dot_general,
                dot_general_cls=qkv_dot_general_cls,
                rngs=init_rngs,
                kernel_metadata=kernel_metadata,
                bias_metadata=bias_metadata,
            ),
        )
        self.out = self.register_child(
            "out",
            LinearGeneral(
                (self.num_heads, self.head_dim),
                self.out_features,
                axis=(-2, -1),
                use_bias=self.use_bias,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=eff_out_k_init,
                bias_init=eff_out_b_init,
                precision=precision,
                promote_dtype=out_promote_dtype,
                dot_general=out_dot_general,
                dot_general_cls=out_dot_general_cls,
                rngs=init_rngs,
                kernel_metadata=out_kernel_metadata,
                bias_metadata=out_bias_metadata,
            ),
        )

        if self.normalize_qk:
            if query_ln is not None:
                self.query_ln = (
                    self.register_child("query_ln", query_ln)
                    if isinstance(query_ln, Module)
                    else query_ln
                )
            elif self.qk_norm_type == "rmsnorm":
                self.query_ln = self.register_child(
                    "query_ln",
                    RMSNorm(
                        self.head_dim,
                        epsilon=self.qk_norm_epsilon,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        promote_dtype=ln_promote_dtype,
                        rngs=init_rngs,
                        scale_metadata=query_ln_scale_metadata,
                        zero_centered=self.qk_zero_centered_rmsnorm,
                    ),
                )
            else:
                self.query_ln = self.register_child(
                    "query_ln",
                    LayerNorm(
                        self.head_dim,
                        epsilon=self.qk_norm_epsilon,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        use_bias=False,
                        promote_dtype=ln_promote_dtype,
                        rngs=init_rngs,
                        scale_metadata=query_ln_scale_metadata,
                    ),
                )

            if key_ln is not None:
                self.key_ln = (
                    self.register_child("key_ln", key_ln) if isinstance(key_ln, Module) else key_ln
                )
            elif self.qk_norm_type == "rmsnorm":
                self.key_ln = self.register_child(
                    "key_ln",
                    RMSNorm(
                        self.head_dim,
                        epsilon=self.qk_norm_epsilon,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        promote_dtype=ln_promote_dtype,
                        rngs=init_rngs,
                        scale_metadata=key_ln_scale_metadata,
                        zero_centered=self.qk_zero_centered_rmsnorm,
                    ),
                )
            else:
                self.key_ln = self.register_child(
                    "key_ln",
                    LayerNorm(
                        self.head_dim,
                        epsilon=self.qk_norm_epsilon,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        use_bias=False,
                        promote_dtype=ln_promote_dtype,
                        rngs=init_rngs,
                        scale_metadata=key_ln_scale_metadata,
                    ),
                )
        else:
            self.query_ln = None
            self.key_ln = None

        if self.use_rotary_embedding:
            self.rope = self.register_child("rope", RoPE(theta=self.rope_theta))
        else:
            self.rope = None

        self.cached_key = None
        self.cached_value = None
        self.cache_index = None
        self.attention_weights = None
        self.finish_init()

    def init_cache(self, input_shape: Sequence[int], dtype: DType = "float32") -> None:
        r"""Initialize autoregressive decoding cache variables for ``input_shape``.

        Args:
            input_shape: Sequence ``(*batch_dims, max_length, in_features)``.
            dtype: Data type for cached key and value tensors.

        Raises:
            ValueError: If ``input_shape`` has fewer than 2 dimensions or its last
                dimension does not match ``self.in_features``.
        """
        if len(input_shape) < 2 or int(input_shape[-1]) != self.in_features:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="MultiHeadAttention.init_cache",
                    expected=f"(*batch, max_length, {self.in_features})",
                    actual_shape=tuple(int(d) for d in input_shape),
                    detail=(
                        f"init_cache expects input_shape (*batch, max_length, {self.in_features}), "
                        f"got {tuple(input_shape)}."
                    ),
                )
            )
        cache_shape = (*tuple(int(d) for d in input_shape[:-1]), self.num_kv_heads, self.head_dim)
        self.cached_key = self.register_variable(
            "cached_key",
            Cache(ensure_array(jnp.zeros(cache_shape), dtype=dtype)),
        )
        self.cached_value = self.register_variable(
            "cached_value",
            Cache(ensure_array(jnp.zeros(cache_shape), dtype=dtype)),
        )
        self.cache_index = self.register_variable("cache_index", Cache(0))

    def __call__(
        self,
        inputs_q: Optional[ArrayLike] = None,
        inputs_k: Optional[ArrayLike] = None,
        inputs_v: Optional[ArrayLike] = None,
        *,
        mask: Optional[ArrayLike] = None,
        deterministic: Optional[bool] = None,
        rngs: Optional[Union[Rngs, RngStream]] = None,
        sow_weights: bool = False,
        decode: Optional[bool] = None,
        positions: Optional[ArrayLike] = None,
        is_causal: Optional[bool] = None,
    ) -> JaxArray:
        r"""Compute multi-head scaled dot-product attention over ``(inputs_q, inputs_k, inputs_v)``.

        Args:
            inputs_q: Query input tensor of shape ``(*batch, q_len, in_features)`` or ``(batch, in_features)``.
            inputs_k: Optional key input tensor (defaults to ``inputs_q`` for self-attention).
            inputs_v: Optional value input tensor (defaults to ``inputs_k``).
            mask: Optional boolean attention mask.
            deterministic: Optional override for ``self.deterministic``.
            rngs: Optional RNG stream(s) for attention dropout.
            sow_weights: Whether to record intermediate attention weights in ``self.attention_weights``.
            decode: Optional override for ``self.decode``.
            positions: Optional explicit rotary position indices forwarded when ``use_rotary_embedding=True``.
            is_causal: Optional override for ``self.is_causal``.

        Returns:
            Output ``JaxArray`` of shape ``(*inputs_q.shape[:-1], out_features)``.

        Raises:
            ValueError: If ``inputs_q`` is ``None``, if input feature dimensions do not match
                ``in_features`` / ``in_kv_features``, if ``decode=True`` is used before
                ``init_cache()`` has been called, or if the decoding cache overflows ``max_length``.
        """
        if inputs_q is None:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="MultiHeadAttention",
                    expected="non-None inputs_q",
                    actual_shape=(),
                    detail="MultiHeadAttention requires a non-None inputs_q tensor.",
                )
            )
        q_in = ensure_array(inputs_q)
        k_in = q_in if inputs_k is None else ensure_array(inputs_k)
        v_in = k_in if inputs_v is None else ensure_array(inputs_v)

        if q_in.ndim == 0 or q_in.shape[-1] != self.in_features:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="MultiHeadAttention",
                    expected=f"(..., {self.in_features})",
                    actual_shape=q_in.shape,
                    detail=f"Expected inputs_q with last dimension {self.in_features}, got shape {q_in.shape}.",
                )
            )
        if k_in.ndim == 0 or k_in.shape[-1] != self.in_kv_features:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="MultiHeadAttention",
                    expected=f"(..., {self.in_kv_features})",
                    actual_shape=k_in.shape,
                    detail=f"Expected inputs_k with last dimension {self.in_kv_features}, got shape {k_in.shape}.",
                )
            )
        if v_in.ndim == 0 or v_in.shape[-1] != self.in_kv_features:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="MultiHeadAttention",
                    expected=f"(..., {self.in_kv_features})",
                    actual_shape=v_in.shape,
                    detail=f"Expected inputs_v with last dimension {self.in_kv_features}, got shape {v_in.shape}.",
                )
            )
        _assert_axis_dim(q_in, -1, self.in_features)
        _assert_axis_dim(k_in, -1, self.in_kv_features)
        _assert_axis_dim(v_in, -1, self.in_kv_features)

        orig_ndim = q_in.ndim
        added_seq_dim = False
        if orig_ndim == 2:
            q_in = jnp.expand_dims(q_in, axis=1)
            k_in = jnp.expand_dims(k_in, axis=1)
            v_in = jnp.expand_dims(v_in, axis=1)
            added_seq_dim = True
        elif orig_ndim == 1:
            q_in = jnp.reshape(q_in, (1, 1, self.in_features))
            k_in = jnp.reshape(k_in, (1, 1, self.in_kv_features))
            v_in = jnp.reshape(v_in, (1, 1, self.in_kv_features))
            added_seq_dim = True

        q_proj = self.query(q_in)
        k_proj = self.key(k_in)
        v_proj = self.value(v_in)

        if self.normalize_qk and self.query_ln is not None and self.key_ln is not None:
            q_proj = ensure_array(self.query_ln(q_proj))
            k_proj = ensure_array(self.key_ln(k_proj))

        if self.use_rotary_embedding and self.rope is not None:
            q_proj = self.rope(q_proj, positions=positions)
            k_proj = self.rope(k_proj, positions=positions)

        do_decode = bool(decode if decode is not None else self.decode)
        if do_decode:
            if self.cached_key is None or self.cached_value is None or self.cache_index is None:
                raise_flax_domain_error(
                    ShapeDimensionDomainFault(
                        operation="MultiHeadAttention.decode",
                        expected="initialized cache",
                        actual_shape=(),
                        detail="Autoregressive decode=True requires init_cache() to be called before __call__.",
                    )
                )
            raw_idx = self.cache_index.value
            idx_arr = ensure_array(raw_idx, dtype="int32")
            step_len = k_proj.shape[-3]
            cur_k_cache = ensure_array(self.cached_key.value)
            cur_v_cache = ensure_array(self.cached_value.value)
            max_len = cur_k_cache.shape[-3]
            if not is_proxy_jax_array(idx_arr):
                cur_idx_int = int(raw_idx) if isinstance(raw_idx, int) else int(idx_arr.item())
                after_idx_int = cur_idx_int + step_len
                if after_idx_int > max_len:
                    raise_flax_domain_error(
                        ShapeDimensionDomainFault(
                            operation="MultiHeadAttention.decode",
                            expected=f"cache_index + step_len <= {max_len}",
                            actual_shape=k_proj.shape,
                            detail=(
                                f"Autoregressive decoding cache overflow: cache_index ({cur_idx_int}) + "
                                f"step_len ({step_len}) exceeds max_len ({max_len})."
                            ),
                        )
                    )
                next_idx_val: Union[int, JaxArray] = (
                    after_idx_int if isinstance(raw_idx, int) else ensure_array(idx_arr + step_len)
                )
            else:
                next_idx_val = ensure_array(idx_arr + step_len)

            seq_axis = cur_k_cache.ndim - 3
            zero_idx = ensure_array(0, dtype="int32")
            start_indices: list[JaxArray] = []
            for ax_i in range(cur_k_cache.ndim):
                start_indices.append(idx_arr if ax_i == seq_axis else zero_idx)
            next_k_cache = ensure_array(
                jlax.dynamic_update_slice(cur_k_cache, k_proj, tuple(start_indices))
            )
            next_v_cache = ensure_array(
                jlax.dynamic_update_slice(cur_v_cache, v_proj, tuple(start_indices))
            )
            if not is_proxy_jax_array(next_k_cache) or is_proxy_jax_array(cur_k_cache):
                self.cached_key.value = next_k_cache
                self.cached_value.value = next_v_cache
                self.cache_index.value = next_idx_val
            k_proj = next_k_cache
            v_proj = next_v_cache
            if mask is None:
                k_pos = jnp.reshape(jnp.arange(max_len, dtype="int32"), (1, max_len))
                q_pos = jnp.reshape(jnp.arange(step_len, dtype="int32"), (step_len, 1)) + idx_arr
                mask = k_pos <= q_pos

        det = bool(deterministic if deterministic is not None else self.deterministic)
        eff_causal = bool(self.is_causal if is_causal is None else is_causal) and not do_decode
        eff_rngs = rngs if rngs is not None else self.rngs
        drop_key = (
            resolve_rng_key(eff_rngs, "dropout") if not det and self.dropout_rate > 0.0 else None
        )

        if self.attention_fn is not None:
            if sow_weights:
                sown_w = _compute_attention_weights(
                    q_proj,
                    k_proj,
                    mask=mask,
                    broadcast_dropout=self.broadcast_dropout,
                    dropout_rng=drop_key,
                    dropout_rate=self.dropout_rate,
                    deterministic=det,
                    is_causal=eff_causal,
                )
                self.attention_weights = self.register_variable(
                    "attention_weights", Intermediate(sown_w)
                )
            attn_vec: JaxArray = ensure_array(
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
            attn_vec = dot_product_attention(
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
                module=self if sow_weights else None,
                is_causal=eff_causal,
            )
            if sow_weights:
                sown_var = self._variables["attention_weights"]
                self.attention_weights = self.register_variable(
                    "attention_weights",
                    Intermediate(ensure_array(sown_var.value)),
                )

        output = self.out(attn_vec)
        if added_seq_dim and orig_ndim == 2:
            return output[:, 0, :]
        if added_seq_dim and orig_ndim == 1:
            return output[0, 0, :]
        return output


class MultiHeadDotProductAttention(MultiHeadAttention):
    r"""Multi-Head Dot-Product Attention layer (alias subclass of ``MultiHeadAttention``)."""


class RoPE(Module):
    r"""Rotary Positional Embedding (`RoPE`) applying complex-plane frequency rotations.

    Attributes:
        theta: Base wavelength period $	heta$ for rotary frequencies.
        embedding_size: Optional feature dimension size to rotate.
        max_seq_len: Optional maximum sequence length.
    """

    theta: float
    embedding_size: Optional[int]
    max_seq_len: Optional[int]

    def __init__(
        self,
        theta: float = 10000.0,
        embedding_size: Optional[int] = None,
        max_seq_len: Optional[int] = None,
    ) -> None:
        r"""Initialize a RoPE positional embedding module.

        Args:
            theta: Base rotational period $	heta$. Defaults to ``10000.0``.
            embedding_size: Optional even feature dimension size (inferred from input if ``None``).
            max_seq_len: Optional maximum sequence length cap.

        Raises:
            ValueError: If ``embedding_size`` is provided and is not a positive even integer.
        """
        super().__init__()
        self.theta = float(theta)
        if embedding_size is not None:
            emb_sz = int(embedding_size)
            if emb_sz <= 0 or emb_sz % 2 != 0:
                raise_flax_domain_error(
                    HyperparameterDomainFault(
                        layer_name="RoPE",
                        param_name="embedding_size",
                        actual_repr=repr(embedding_size),
                        constraint="positive even integer",
                        detail=f"RoPE embedding_size must be a positive even integer, got {embedding_size}.",
                    )
                )
            self.embedding_size = emb_sz
        else:
            self.embedding_size = None
        self.max_seq_len = None if max_seq_len is None else int(max_seq_len)
        self.finish_init()

    def __call__(
        self,
        inputs: ArrayLike,
        positions: Optional[ArrayLike] = None,
    ) -> JaxArray:
        r"""Apply Rotary Positional Embedding to ``inputs``.

        Supports 2D ``(seq_len, features)``, 3D ``(batch, seq_len, features)``, and
        4D ``(batch, seq_len, num_heads, head_dim)`` tensors.

        Args:
            inputs: Input tensor of shape ``(*batch, seq_len, features)`` or
                ``(*batch, seq_len, num_heads, head_dim)``.
            positions: Optional explicit position indices of shape ``(seq_len,)`` or ``(*batch, seq_len)``.

        Returns:
            Position-rotated ``JaxArray`` of the same shape and dtype as ``inputs``.

        Raises:
            ValueError: If ``inputs`` has fewer than ``embedding_size`` features in its last dimension.
        """
        x = ensure_array(inputs)
        if x.ndim < 2:
            return x
        if self.embedding_size is not None and x.shape[-1] < self.embedding_size:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="RoPE",
                    expected=f"last_dim >= {self.embedding_size}",
                    actual_shape=x.shape,
                    detail=(
                        f"RoPE input last dimension ({x.shape[-1]}) is smaller than "
                        f"embedding_size ({self.embedding_size})."
                    ),
                )
            )
        _assert_axis_dim(x, -1, x.shape[-1])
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


class PReLU(Module):
    r"""Parametric Rectified Linear Unit ($	ext{PReLU}(x) = \max(0, x) + a \min(0, x)$).

    Attributes:
        negative_slope_init: Initial value for the learnable negative slope.
        dtype: Computation data type.
        param_dtype: Parameter initialization data type.
        negative_slope: Learnable slope ``Param``.
    """

    negative_slope_init: float
    dtype: Optional[DType]
    param_dtype: DType
    promote_dtype: PromoteDtypeFn
    negative_slope: Param[JaxArray]

    def __init__(
        self,
        negative_slope_init: Union[float, ArrayLike] = 0.01,
        *,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
        promote_dtype: PromoteDtypeFn = default_promote_dtype,
        negative_slope_metadata: MetadataMapping = EMPTY_METADATA,
    ) -> None:
        r"""Initialize a PReLU activation module.

        Args:
            negative_slope_init: Initial scalar or array value for the negative slope parameter. Defaults to ``0.01``.
            dtype: Computation data type.
            param_dtype: Parameter initialization data type.
            promote_dtype: Dtype promotion callable.
            negative_slope_metadata: Metadata mapping attached to ``negative_slope``.
        """
        super().__init__()
        slope_arr = ensure_array(negative_slope_init, dtype=param_dtype)
        self.negative_slope_init = (
            float(negative_slope_init) if isinstance(negative_slope_init, (int, float)) else 0.01
        )
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.promote_dtype = promote_dtype
        meta = dict(negative_slope_metadata) if negative_slope_metadata is not None else {}
        self.negative_slope = self.register_variable(
            "negative_slope",
            Param(slope_arr, **meta),
        )
        self.finish_init()

    def __call__(self, inputs: ArrayLike) -> JaxArray:
        r"""Apply Parametric ReLU activation to ``inputs``.

        Args:
            inputs: Input tensor of any shape.

        Returns:
            Activated ``JaxArray`` where negative elements are scaled by ``self.negative_slope``.
        """
        x = ensure_array(inputs, dtype=self.dtype)
        slope = ensure_array(self.negative_slope.value, dtype=self.dtype)
        if self.promote_dtype is not None:
            promoted = self.promote_dtype(x, slope, dtype=self.dtype)
            x, slope = promoted[0], promoted[1]
        res: JaxArray = jnp.where(x >= 0.0, x, slope * x)
        return res


__all__ = [
    "MultiHeadAttention",
    "MultiHeadDotProductAttention",
    "PReLU",
    "PairwiseMaskFnProtocol",
    "QKNormCallableProtocol",
    "QKNormKind",
    "QKNormLayerType",
    "RoPE",
    "RotaryEmbedding",
    "combine_masks",
    "default_bias_init",
    "dot_product_attention",
    "make_attention_mask",
    "make_causal_mask",
    "ones_init",
]
