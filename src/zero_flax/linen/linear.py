"""Stateless functional `Dense`, `Conv`, `ConvTranspose`, and `Embed` layers for `zero_flax.linen`.

All layers infer input feature dimensions lazily on first call via `self.param(...)`,
storing parameters in `FrozenDict` collections and routing 100% through `zero_jax` ->
`ml-switcheroo-compiler` -> `ml-switcheroo-ir` in eager, AoT `ProvenGraph`, and AD modes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Tuple, Union

from zero_jax import numpy as jnp

from zero_flax._ad_ops import (
    ad_broadcast,
    conv_spatial_ad,
    embed_lookup,
    is_currently_tracing,
    linear_matmul_nd,
)
from zero_flax._errors import (
    HyperparameterDomainFault,
    ShapeDimensionDomainFault,
    raise_flax_domain_error,
)
from zero_flax.linen.module import Module, compact
from zero_flax.nnx.conv import (
    _assert_conv_rank_and_channels,
    _execute_compiler_conv_general_dilated,
    _pad_circular_spatial_nd,
    _resolve_spatial_pads,
)
from zero_flax.types import (
    ArrayLike,
    ConvGeneralDilatedT,
    DotGeneralLike,
    DType,
    InitializerLike,
    JaxArray,
    PaddingSpec,
    PrecisionSpec,
    PromoteDtypeFn,
    default_bias_init,
    default_embed_init,
    default_kernel_init,
    default_promote_dtype,
    ensure_array,
    normalize_int_tuple,
    resolve_initializer,
    sanitize_dtype_str,
)


class Dense(Module):
    """Canonical stateless Linen dense linear layer ($y = x W + b$) with lazy input-shape inference.

    Attributes:
        features: Number of output features.
        use_bias: Whether to add a learnable bias vector.
        dtype: Optional computation data type.
        param_dtype: Parameter initialization data type.
        precision: Optional contraction precision specification.
        kernel_init: Weight matrix initializer.
        bias_init: Bias vector initializer.
        dot_general: Optional custom contraction callable.
        promote_dtype: Dtype promotion callable.
    """

    features: int
    use_bias: bool
    dtype: Optional[DType]
    param_dtype: DType
    precision: PrecisionSpec
    kernel_init: InitializerLike
    bias_init: InitializerLike
    dot_general: DotGeneralLike
    promote_dtype: PromoteDtypeFn

    def __init__(
        self,
        features: int,
        use_bias: bool = True,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
        precision: PrecisionSpec = None,
        kernel_init: InitializerLike = default_kernel_init,
        bias_init: InitializerLike = default_bias_init,
        dot_general: DotGeneralLike = None,
        promote_dtype: PromoteDtypeFn = default_promote_dtype,
        name: Optional[str] = None,
    ) -> None:
        """Initialize a stateless Linen ``Dense`` layer.

        Args:
            features: Number of output features.
            use_bias: Whether to add a learnable bias vector. Defaults to ``True``.
            dtype: Optional computation data type.
            param_dtype: Parameter initialization data type. Defaults to ``"float32"``.
            precision: Optional matrix multiplication precision.
            kernel_init: Initializer for ``kernel``.
            bias_init: Initializer for ``bias``.
            dot_general: Optional custom generalized dot product callable.
            promote_dtype: Dtype promotion callable.
            name: Optional explicit module scope name.
        """
        super().__init__(name=name)
        self.features = int(features)
        self.use_bias = bool(use_bias)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.kernel_init = kernel_init
        self.bias_init = bias_init
        self.dot_general = dot_general
        self.promote_dtype = promote_dtype

    @compact
    def __call__(self, inputs: ArrayLike) -> JaxArray:
        """Apply the affine transformation $y = x W + b$ to ``inputs``.

        Args:
            inputs: Input tensor of shape ``(..., in_features)`` with ``ndim >= 1``.

        Returns:
            Transformed ``JaxArray`` of shape ``(*inputs.shape[:-1], features)``.

        Raises:
            ValueError: If ``inputs`` is a 0-D scalar or ``kernel`` shape mismatches ``inputs``.
        """
        x = ensure_array(inputs)
        if x.ndim == 0:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="linen.Dense",
                    expected="(..., in_features) with ndim >= 1",
                    actual_shape=x.shape,
                    detail="linen.Dense requires an input tensor with at least 1 dimension.",
                )
            )
        in_features = x.shape[-1]
        k_fn = resolve_initializer(self.kernel_init, default_kernel_init)
        kernel = self.param("kernel", k_fn, (in_features, self.features), self.param_dtype)
        if kernel.shape[0] != in_features:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="linen.Dense",
                    expected=f"(..., {kernel.shape[0]})",
                    actual_shape=x.shape,
                    detail=(
                        f"linen.Dense input last dimension ({in_features}) does not match "
                        f"initialized kernel dimension ({kernel.shape[0]})."
                    ),
                )
            )
        bias: Optional[JaxArray] = None
        if self.use_bias:
            b_fn = resolve_initializer(self.bias_init, default_bias_init)
            bias = self.param("bias", b_fn, (self.features,), self.param_dtype)

        if self.promote_dtype is not None:
            promoted = self.promote_dtype(x, kernel, bias, dtype=self.dtype)
            x, kernel = promoted[0], promoted[1]
            if bias is not None:
                bias = promoted[2]

        if self.dot_general is not None:
            last_ax = x.ndim - 1
            out: JaxArray = self.dot_general(
                x,
                kernel,
                (((last_ax,), (0,)), ((), ())),
                precision=self.precision,
            )
        else:
            out = linear_matmul_nd(x, kernel)

        if bias is not None:
            out = out + ad_broadcast(bias, out.shape)
        return out


class Conv(Module):
    """Stateless Linen N-D spatial convolution layer in ``NHWC`` layout.

    Attributes:
        features: Number of output channels.
        kernel_size: Tuple of spatial filter dimensions.
        strides: Tuple of spatial convolution strides.
        padding: Padding specification (``"SAME"``, ``"VALID"``, ``"CAUSAL"``, ``"CIRCULAR"``, or pairs).
        input_dilation: Tuple of spatial input dilation factors.
        kernel_dilation: Tuple of spatial kernel dilation factors.
        feature_group_count: Positive number of channel groups.
        use_bias: Whether to add a learnable bias vector.
    """

    features: int
    kernel_size: Tuple[int, ...]
    strides: Tuple[int, ...]
    padding: PaddingSpec
    input_dilation: Tuple[int, ...]
    kernel_dilation: Tuple[int, ...]
    feature_group_count: int
    use_bias: bool
    mask: Optional[JaxArray]
    dtype: Optional[DType]
    param_dtype: DType
    precision: PrecisionSpec
    kernel_init: InitializerLike
    bias_init: InitializerLike
    conv_general_dilated: ConvGeneralDilatedT
    promote_dtype: PromoteDtypeFn

    def __init__(
        self,
        features: int,
        kernel_size: Union[int, Sequence[int]],
        strides: Union[None, int, Sequence[int]] = 1,
        padding: PaddingSpec = "SAME",
        input_dilation: Union[None, int, Sequence[int]] = 1,
        kernel_dilation: Union[None, int, Sequence[int]] = 1,
        feature_group_count: int = 1,
        use_bias: bool = True,
        mask: Optional[ArrayLike] = None,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
        precision: PrecisionSpec = None,
        kernel_init: InitializerLike = default_kernel_init,
        bias_init: InitializerLike = default_bias_init,
        conv_general_dilated: ConvGeneralDilatedT = None,
        promote_dtype: PromoteDtypeFn = default_promote_dtype,
        name: Optional[str] = None,
    ) -> None:
        """Initialize a stateless Linen ``Conv`` layer.

        Args:
            features: Number of output feature channels.
            kernel_size: Integer or sequence of integers specifying spatial filter dimensions.
            strides: Spatial convolution strides. Defaults to ``1``.
            padding: Spatial padding mode or explicit padding pairs. Defaults to ``"SAME"``.
            input_dilation: Spatial input dilation factors. Defaults to ``1``.
            kernel_dilation: Spatial filter dilation factors. Defaults to ``1``.
            feature_group_count: Number of grouped channel partitions. Defaults to ``1``.
            use_bias: Whether to add a learnable bias vector. Defaults to ``True``.
            mask: Optional multiplicative kernel mask.
            dtype: Optional computation data type.
            param_dtype: Parameter initialization data type. Defaults to ``"float32"``.
            precision: Optional precision specification.
            kernel_init: Filter kernel initializer.
            bias_init: Bias vector initializer.
            conv_general_dilated: Optional custom dilated convolution callable.
            promote_dtype: Dtype promotion callable.
            name: Optional explicit module scope name.

        Raises:
            ValueError: If ``feature_group_count <= 0`` or does not divide ``features``.
        """
        super().__init__(name=name)
        self.features = int(features)
        self.kernel_size = (
            (int(kernel_size),)
            if isinstance(kernel_size, int)
            else tuple(int(k) for k in kernel_size)
        )
        num_spatial = len(self.kernel_size)
        self.strides = normalize_int_tuple(strides, num_spatial, default=1)
        self.padding = padding
        self.input_dilation = normalize_int_tuple(input_dilation, num_spatial, default=1)
        self.kernel_dilation = normalize_int_tuple(kernel_dilation, num_spatial, default=1)
        self.feature_group_count = int(feature_group_count)
        if self.feature_group_count <= 0 or self.features % self.feature_group_count != 0:
            raise_flax_domain_error(
                HyperparameterDomainFault(
                    layer_name="linen.Conv",
                    param_name="feature_group_count",
                    actual_repr=repr(self.feature_group_count),
                    constraint=f"positive divisor of features ({self.features})",
                    detail=(
                        f"linen.Conv feature_group_count ({self.feature_group_count}) must be a "
                        f"positive divisor of features ({self.features})."
                    ),
                )
            )
        self.use_bias = bool(use_bias)
        self.mask = None if mask is None else ensure_array(mask)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.kernel_init = kernel_init
        self.bias_init = bias_init
        self.conv_general_dilated = conv_general_dilated
        self.promote_dtype = promote_dtype

    @compact
    def __call__(self, inputs: ArrayLike) -> JaxArray:
        """Apply N-D spatial convolution to ``inputs``.

        Args:
            inputs: Input tensor of shape ``(*batch, *spatial, in_features)`` or ``(*spatial, in_features)``.

        Returns:
            Convolved ``JaxArray`` with ``features`` output channels in the last dimension.

        Raises:
            ValueError: If ``inputs`` rank is too small, ``in_features`` is not divisible by
                ``feature_group_count``, or padded spatial size is smaller than the effective kernel.
        """
        x = ensure_array(inputs, dtype=self.dtype)
        num_spatial = len(self.kernel_size)
        if x.ndim < num_spatial + 1:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="linen.Conv",
                    expected=f"ndim >= {num_spatial + 1}",
                    actual_shape=x.shape,
                    detail=f"linen.Conv expects at least {num_spatial + 1} dimensions, got {x.shape}.",
                )
            )
        in_features = x.shape[-1]
        if in_features % self.feature_group_count != 0:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="linen.Conv",
                    expected=f"in_features divisible by {self.feature_group_count}",
                    actual_shape=x.shape,
                    detail=(
                        f"linen.Conv in_features ({in_features}) must be divisible by "
                        f"feature_group_count ({self.feature_group_count})."
                    ),
                )
            )
        k_shape = self.kernel_size + (in_features // self.feature_group_count, self.features)
        k_fn = resolve_initializer(self.kernel_init, default_kernel_init)
        k = self.param("kernel", k_fn, k_shape, self.param_dtype)
        if self.mask is not None:
            k = k * self.mask

        b_raw: Optional[JaxArray] = None
        if self.use_bias:
            b_fn = resolve_initializer(self.bias_init, default_bias_init)
            b_raw = self.param("bias", b_fn, (self.features,), self.param_dtype)

        if self.promote_dtype is not None:
            promoted = self.promote_dtype(x, k, b_raw, dtype=self.dtype)
            x, k = promoted[0], promoted[1]
            if b_raw is not None:
                b_raw = promoted[2]

        _assert_conv_rank_and_channels(x, in_features, k, num_spatial)

        if self.conv_general_dilated is not None:
            custom_out = ensure_array(self.conv_general_dilated(x, k))
            if b_raw is not None:
                custom_out = custom_out + b_raw
            return custom_out

        has_batch = x.ndim > num_spatial + 1
        batch_shape = x.shape[: x.ndim - num_spatial - 1] if has_batch else ()
        spatial_shape = x.shape[x.ndim - num_spatial - 1 : -1]
        batch_size = 1
        for b_dim in batch_shape:
            batch_size *= b_dim
        if len(batch_shape) == 1:
            x_batched = x
        elif not has_batch:
            x_batched = ensure_array(jnp.expand_dims(x, axis=0))
        else:
            x_batched = jnp.reshape(x, (batch_size, *spatial_shape, in_features))

        dilated_spatial = tuple(
            max(1, (spatial_shape[i] - 1) * self.input_dilation[i] + 1) for i in range(num_spatial)
        )
        spatial_pads, is_circular = _resolve_spatial_pads(
            dilated_spatial,
            self.kernel_size,
            self.kernel_dilation,
            self.strides,
            self.padding,
            is_transpose=False,
        )
        for idx in range(num_spatial):
            eff_k = (self.kernel_size[idx] - 1) * self.kernel_dilation[idx] + 1
            padded_size = dilated_spatial[idx] + spatial_pads[idx][0] + spatial_pads[idx][1]
            if padded_size < eff_k:
                raise_flax_domain_error(
                    ShapeDimensionDomainFault(
                        operation="linen.Conv",
                        expected=f"padded_size >= {eff_k}",
                        actual_shape=x.shape,
                        detail=(
                            f"linen.Conv padded spatial size ({padded_size}) is smaller than "
                            f"effective kernel size ({eff_k})."
                        ),
                    )
                )

        if is_circular:
            x_batched = _pad_circular_spatial_nd(x_batched, spatial_pads)
            eff_input_dilation = (1,) * num_spatial
            eff_pads = [(0, 0)] * num_spatial
        else:
            eff_input_dilation = self.input_dilation
            eff_pads = spatial_pads

        if is_currently_tracing(x_batched, k):
            acc = conv_spatial_ad(
                x_batched,
                k,
                strides=self.strides,
                padding_pairs=eff_pads,
                lhs_dilation=eff_input_dilation,
                kernel_dilation=self.kernel_dilation,
                feature_group_count=self.feature_group_count,
            )
        else:
            acc = _execute_compiler_conv_general_dilated(
                x_batched,
                k,
                window_strides=self.strides,
                padding_pairs=eff_pads,
                lhs_dilation=eff_input_dilation,
                rhs_dilation=self.kernel_dilation,
                feature_group_count=self.feature_group_count,
            )

        if b_raw is not None:
            acc = acc + ad_broadcast(b_raw, acc.shape)

        if len(batch_shape) == 1:
            return acc
        if not has_batch:
            unbatched_out: JaxArray = acc[0]
            return unbatched_out
        out_spatial = acc.shape[1:-1]
        return jnp.reshape(acc, (*batch_shape, *out_spatial, self.features))


class ConvTranspose(Module):
    """Stateless Linen N-D transposed spatial convolution layer in ``NHWC`` layout.

    Attributes:
        features: Number of output channels.
        kernel_size: Tuple of spatial filter dimensions.
        strides: Tuple of spatial strides.
        padding: Padding mode or explicit padding pairs.
        kernel_dilation: Tuple of spatial kernel dilation factors.
        use_bias: Whether to add a learnable bias vector.
        transpose_kernel: Whether to flip/transpose spatial kernel axes.
    """

    features: int
    kernel_size: Tuple[int, ...]
    strides: Tuple[int, ...]
    padding: PaddingSpec
    kernel_dilation: Tuple[int, ...]
    use_bias: bool
    mask: Optional[JaxArray]
    dtype: Optional[DType]
    param_dtype: DType
    precision: PrecisionSpec
    kernel_init: InitializerLike
    bias_init: InitializerLike
    transpose_kernel: bool
    promote_dtype: PromoteDtypeFn

    def __init__(
        self,
        features: int,
        kernel_size: Union[int, Sequence[int]],
        strides: Union[None, int, Sequence[int]] = 1,
        padding: PaddingSpec = "SAME",
        kernel_dilation: Union[None, int, Sequence[int]] = 1,
        use_bias: bool = True,
        mask: Optional[ArrayLike] = None,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
        precision: PrecisionSpec = None,
        kernel_init: InitializerLike = default_kernel_init,
        bias_init: InitializerLike = default_bias_init,
        transpose_kernel: bool = False,
        promote_dtype: PromoteDtypeFn = default_promote_dtype,
        name: Optional[str] = None,
    ) -> None:
        """Initialize a stateless Linen ``ConvTranspose`` layer.

        Args:
            features: Number of output channels.
            kernel_size: Spatial filter dimensions.
            strides: Spatial upsampling strides. Defaults to ``1``.
            padding: Spatial padding specification. Defaults to ``"SAME"``.
            kernel_dilation: Spatial kernel dilation factors. Defaults to ``1``.
            use_bias: Whether to include a learnable bias vector. Defaults to ``True``.
            mask: Optional multiplicative kernel mask.
            dtype: Optional computation data type.
            param_dtype: Parameter initialization data type. Defaults to ``"float32"``.
            precision: Optional precision specification.
            kernel_init: Filter kernel initializer.
            bias_init: Bias vector initializer.
            transpose_kernel: Whether to transpose spatial filter axes. Defaults to ``False``.
            promote_dtype: Dtype promotion callable.
            name: Optional explicit module scope name.
        """
        super().__init__(name=name)
        self.features = int(features)
        self.kernel_size = (
            (int(kernel_size),)
            if isinstance(kernel_size, int)
            else tuple(int(k) for k in kernel_size)
        )
        num_spatial = len(self.kernel_size)
        self.strides = normalize_int_tuple(strides, num_spatial, default=1)
        self.padding = padding
        self.kernel_dilation = normalize_int_tuple(kernel_dilation, num_spatial, default=1)
        self.use_bias = bool(use_bias)
        self.mask = None if mask is None else ensure_array(mask)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.kernel_init = kernel_init
        self.bias_init = bias_init
        self.transpose_kernel = bool(transpose_kernel)
        self.promote_dtype = promote_dtype

    @compact
    def __call__(self, inputs: ArrayLike) -> JaxArray:
        """Apply N-D transposed spatial convolution to ``inputs``.

        Args:
            inputs: Input tensor of shape ``(*batch, *spatial, in_features)`` or ``(*spatial, in_features)``.

        Returns:
            Transposed-convolved ``JaxArray`` with ``features`` channels in the last dimension.

        Raises:
            ValueError: If ``inputs`` has fewer than ``len(kernel_size) + 1`` dimensions.
        """
        x = ensure_array(inputs, dtype=self.dtype)
        num_spatial = len(self.kernel_size)
        if x.ndim < num_spatial + 1:
            raise_flax_domain_error(
                ShapeDimensionDomainFault(
                    operation="linen.ConvTranspose",
                    expected=f"ndim >= {num_spatial + 1}",
                    actual_shape=x.shape,
                    detail=(
                        f"linen.ConvTranspose expects at least {num_spatial + 1} dimensions, "
                        f"got {x.shape}."
                    ),
                )
            )
        in_features = x.shape[-1]
        k_shape = (
            self.kernel_size + (self.features, in_features)
            if self.transpose_kernel
            else self.kernel_size + (in_features, self.features)
        )
        k_fn = resolve_initializer(self.kernel_init, default_kernel_init)
        k = self.param("kernel", k_fn, k_shape, self.param_dtype)
        if self.mask is not None:
            k = k * self.mask

        b_raw: Optional[JaxArray] = None
        if self.use_bias:
            b_fn = resolve_initializer(self.bias_init, default_bias_init)
            b_raw = self.param("bias", b_fn, (self.features,), self.param_dtype)

        if self.promote_dtype is not None:
            promoted = self.promote_dtype(x, k, b_raw, dtype=self.dtype)
            x, k = promoted[0], promoted[1]
            if b_raw is not None:
                b_raw = promoted[2]

        if self.transpose_kernel:
            flip_slices = tuple(slice(None, None, -1) for _ in range(num_spatial)) + (
                slice(None),
                slice(None),
            )
            k_flipped = k[flip_slices]
            perm = tuple(range(num_spatial)) + (num_spatial + 1, num_spatial)
            k_eff = jnp.transpose(k_flipped, perm)
        else:
            k_eff = k

        has_batch = x.ndim > num_spatial + 1
        batch_shape = x.shape[: x.ndim - num_spatial - 1] if has_batch else ()
        spatial_shape = x.shape[x.ndim - num_spatial - 1 : -1]
        batch_size = 1
        for b_dim in batch_shape:
            batch_size *= b_dim
        if len(batch_shape) == 1:
            x_batched = x
        elif not has_batch:
            x_batched = ensure_array(jnp.expand_dims(x, axis=0))
        else:
            x_batched = jnp.reshape(x, (batch_size, *spatial_shape, in_features))

        spatial_pads, is_circular = _resolve_spatial_pads(
            spatial_shape,
            self.kernel_size,
            self.kernel_dilation,
            self.strides,
            self.padding,
            is_transpose=True,
        )
        if is_circular:
            if any(s > 1 for s in self.strides):
                x_batched = _execute_compiler_conv_general_dilated(
                    x_batched,
                    jnp.eye(in_features, dtype=sanitize_dtype_str(str(x.dtype).lower())).reshape(
                        (1,) * num_spatial + (in_features, in_features)
                    ),
                    window_strides=(1,) * num_spatial,
                    padding_pairs=[(0, 0)] * num_spatial,
                    lhs_dilation=self.strides,
                    rhs_dilation=(1,) * num_spatial,
                    feature_group_count=1,
                )
            x_batched = _pad_circular_spatial_nd(x_batched, spatial_pads)
            eff_strides = (1,) * num_spatial
            eff_pads = [(0, 0)] * num_spatial
        else:
            eff_strides = self.strides
            eff_pads = spatial_pads

        if is_currently_tracing(x_batched, k_eff):
            acc = conv_spatial_ad(
                x_batched,
                k_eff,
                strides=(1,) * num_spatial,
                padding_pairs=eff_pads,
                lhs_dilation=eff_strides,
                kernel_dilation=self.kernel_dilation,
                feature_group_count=1,
            )
        else:
            acc = _execute_compiler_conv_general_dilated(
                x_batched,
                k_eff,
                window_strides=(1,) * num_spatial,
                padding_pairs=eff_pads,
                lhs_dilation=eff_strides,
                rhs_dilation=self.kernel_dilation,
                feature_group_count=1,
            )

        if b_raw is not None:
            acc = acc + ad_broadcast(b_raw, acc.shape)

        if len(batch_shape) == 1:
            return acc
        if not has_batch:
            unbatched_t: JaxArray = acc[0]
            return unbatched_t
        out_spatial = acc.shape[1:-1]
        return jnp.reshape(acc, (*batch_shape, *out_spatial, self.features))


class Embed(Module):
    """Stateless Linen token embedding table lookup layer.

    Attributes:
        num_embeddings: Vocabulary size (number of rows in the embedding table).
        features: Embedding vector dimensionality.
        dtype: Optional output embedding data type.
        param_dtype: Parameter initialization data type.
        embedding_init: Embedding table initializer.
        promote_dtype: Dtype promotion callable.
    """

    num_embeddings: int
    features: int
    dtype: Optional[DType]
    param_dtype: DType
    embedding_init: InitializerLike
    promote_dtype: PromoteDtypeFn

    def __init__(
        self,
        num_embeddings: int,
        features: int,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
        embedding_init: InitializerLike = default_embed_init,
        promote_dtype: PromoteDtypeFn = default_promote_dtype,
        name: Optional[str] = None,
    ) -> None:
        """Initialize a stateless Linen ``Embed`` layer.

        Args:
            num_embeddings: Size of the token vocabulary.
            features: Embedding vector dimension.
            dtype: Optional output computation data type.
            param_dtype: Parameter initialization data type. Defaults to ``"float32"``.
            embedding_init: Embedding matrix initializer.
            promote_dtype: Dtype promotion callable.
            name: Optional explicit module scope name.
        """
        super().__init__(name=name)
        self.num_embeddings = int(num_embeddings)
        self.features = int(features)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.embedding_init = embedding_init
        self.promote_dtype = promote_dtype

    @compact
    def __call__(self, inputs: ArrayLike) -> JaxArray:
        """Look up embeddings for integer token IDs ``inputs``.

        Args:
            inputs: Integer token ID array in ``[0, num_embeddings)``.

        Returns:
            Embedded ``JaxArray`` of shape ``(*inputs.shape, features)``.
        """
        from zero_chex.assertions import assert_type

        idx = ensure_array(inputs, dtype="int32")
        assert_type(idx, int)
        e_fn = resolve_initializer(self.embedding_init, default_embed_init)
        table = self.param(
            "embedding",
            e_fn,
            (self.num_embeddings, self.features),
            self.param_dtype,
        )
        if self.dtype is not None:
            table = ensure_array(table, dtype=self.dtype)
        if self.promote_dtype is not None:
            table = self.promote_dtype(table, dtype=self.dtype)[0]
        return embed_lookup(table, idx)

    @compact
    def attend(self, query: ArrayLike) -> JaxArray:
        """Compute logit similarity scores between ``query`` and the embedding table ($Q E^T$).

        Args:
            query: Query activation tensor with last dimension ``features``.

        Returns:
            Logit ``JaxArray`` with last dimension ``num_embeddings``.
        """
        from zero_chex.assertions import assert_axis_dimension

        q = ensure_array(query)
        assert_axis_dimension(q, -1, self.features)
        e_fn = resolve_initializer(self.embedding_init, default_embed_init)
        table = self.param(
            "embedding",
            e_fn,
            (self.num_embeddings, self.features),
            self.param_dtype,
        )
        if self.promote_dtype is not None:
            promoted = self.promote_dtype(q, table, dtype=self.dtype)
            q, table = promoted[0], promoted[1]
        return linear_matmul_nd(q, ensure_array(jnp.transpose(table)))


__all__ = [
    "Conv",
    "ConvTranspose",
    "Dense",
    "Embed",
]
