"""Stateless functional `BatchNorm`, `LayerNorm`, and `RMSNorm` layers for `zero_flax.linen`.

All layers infer feature shapes lazily from inputs, store running statistics in the
`"batch_stats"` collection (`BatchNorm`) and trainable parameters in `"params"`, and
route 100% through `zero_jax` -> `ml-switcheroo-compiler` -> `ml-switcheroo-ir`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Tuple, Union

from zero_jax import numpy as jnp

from zero_flax._ad_ops import ad_broadcast
from zero_flax.linen.module import Module, compact
from zero_flax.nnx.normalization import (
    _assert_feature_dim,
    _compute_moments,
    _expand_axes,
    _normalize_axes,
)
from zero_flax.types import (
    ArrayLike,
    Axes,
    AxisIndexGroups,
    DType,
    InitializerLike,
    JaxArray,
    PromoteDtypeFn,
    default_promote_dtype,
    ensure_array,
    ones_init,
    resolve_initializer,
    zeros_init,
)


def _zeros_stat(shape: Tuple[int, ...]) -> JaxArray:
    """Create a zero-initialized ``float32`` running-mean buffer of ``shape``.

    Args:
        shape: Feature shape tuple.

    Returns:
        Zero-filled ``JaxArray``.
    """
    res: JaxArray = jnp.zeros(shape, dtype="float32")
    return res


def _ones_stat(shape: Tuple[int, ...]) -> JaxArray:
    """Create a ones-initialized ``float32`` running-variance buffer of ``shape``.

    Args:
        shape: Feature shape tuple.

    Returns:
        Ones-filled ``JaxArray``.
    """
    res: JaxArray = jnp.ones(shape, dtype="float32")
    return res


class BatchNorm(Module):
    """Stateless Linen Batch Normalization layer managing ``"batch_stats"`` and ``"params"``.

    Attributes:
        use_running_average: Optional default flag controlling running-statistics evaluation.
        axis: Feature/channel axis index.
        momentum: Exponential moving average decay factor.
        epsilon: Variance stabilization epsilon.
        dtype: Optional computation data type.
        param_dtype: Parameter initialization data type.
        use_bias: Whether to include a learnable bias vector.
        use_scale: Whether to include a learnable scale vector.
    """

    use_running_average: Optional[bool]
    axis: int
    momentum: float
    epsilon: float
    dtype: Optional[DType]
    param_dtype: DType
    use_bias: bool
    use_scale: bool
    bias_init: InitializerLike
    scale_init: InitializerLike
    axis_name: Optional[str]
    axis_index_groups: AxisIndexGroups
    use_fast_variance: bool
    promote_dtype: PromoteDtypeFn

    def __init__(
        self,
        use_running_average: Optional[bool] = None,
        axis: int = -1,
        momentum: float = 0.99,
        epsilon: float = 1e-5,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
        use_bias: bool = True,
        use_scale: bool = True,
        bias_init: InitializerLike = zeros_init,
        scale_init: InitializerLike = ones_init,
        axis_name: Optional[str] = None,
        axis_index_groups: AxisIndexGroups = None,
        use_fast_variance: bool = True,
        promote_dtype: PromoteDtypeFn = default_promote_dtype,
        name: Optional[str] = None,
    ) -> None:
        """Initialize a stateless Linen ``BatchNorm`` layer.

        Args:
            use_running_average: Optional default flag controlling running-statistics usage.
            axis: Feature axis index. Defaults to ``-1``.
            momentum: Exponential moving average decay factor. Defaults to ``0.99``.
            epsilon: Variance stabilization constant. Defaults to ``1e-5``.
            dtype: Optional computation data type.
            param_dtype: Parameter initialization data type. Defaults to ``"float32"``.
            use_bias: Whether to apply a learnable bias parameter. Defaults to ``True``.
            use_scale: Whether to apply a learnable scale parameter. Defaults to ``True``.
            bias_init: Bias parameter initializer.
            scale_init: Scale parameter initializer.
            axis_name: Optional parallel axis name for ``lax.pmean``.
            axis_index_groups: Optional device axis index groups.
            use_fast_variance: Whether to use fast variance formula. Defaults to ``True``.
            promote_dtype: Dtype promotion callable.
            name: Optional explicit module scope name.
        """
        super().__init__(name=name)
        self.use_running_average = use_running_average
        self.axis = int(axis)
        self.momentum = float(momentum)
        self.epsilon = float(epsilon)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.use_bias = bool(use_bias)
        self.use_scale = bool(use_scale)
        self.bias_init = bias_init
        self.scale_init = scale_init
        self.axis_name = axis_name
        self.axis_index_groups = axis_index_groups
        self.use_fast_variance = bool(use_fast_variance)
        self.promote_dtype = promote_dtype

    @compact
    def __call__(
        self,
        x: ArrayLike,
        use_running_average: Optional[bool] = None,
        *,
        mask: Optional[ArrayLike] = None,
    ) -> JaxArray:
        """Normalize ``x`` using batch statistics or ``"batch_stats"`` running averages.

        Args:
            x: Input tensor to normalize.
            use_running_average: Optional override for ``self.use_running_average``.
            mask: Optional mask tensor for masked batch statistics.

        Returns:
            Normalized ``JaxArray`` matching the shape of ``x``.
        """
        arr = ensure_array(x, dtype=self.dtype)
        feat_axis = self.axis if self.axis >= 0 else max(0, arr.ndim + self.axis)
        num_features = arr.shape[feat_axis] if arr.ndim > 0 else 1
        feat_shape = (num_features,)
        _assert_feature_dim(arr, feat_axis, num_features)

        ra_mean = self.variable("batch_stats", "mean", _zeros_stat, feat_shape)
        ra_var = self.variable("batch_stats", "var", _ones_stat, feat_shape)

        s_raw: Optional[JaxArray] = None
        if self.use_scale:
            s_fn = resolve_initializer(self.scale_init, ones_init)
            s_raw = self.param("scale", s_fn, feat_shape, self.param_dtype)
        b_raw: Optional[JaxArray] = None
        if self.use_bias:
            b_fn = resolve_initializer(self.bias_init, zeros_init)
            b_raw = self.param("bias", b_fn, feat_shape, self.param_dtype)

        if self.promote_dtype is not None:
            promoted = self.promote_dtype(arr, s_raw, b_raw, dtype=self.dtype)
            arr = promoted[0]
            if s_raw is not None:
                s_raw = promoted[1]
            if b_raw is not None:
                b_raw = promoted[2]

        use_ra = (
            use_running_average
            if use_running_average is not None
            else bool(self.use_running_average)
        )
        red_axes_list: list[int] = []
        for idx_ax in range(arr.ndim):
            if idx_ax != feat_axis:
                red_axes_list.append(idx_ax)
        reduction_axes = tuple(red_axes_list)

        if use_ra:
            mean_val = ra_mean.value
            var_val = ra_var.value
        else:
            mean_val, var_val = _compute_moments(
                arr,
                reduction_axes,
                mask=mask,
                keepdims=False,
                subtract_mean=True,
                use_fast_variance=self.use_fast_variance,
                axis_name=self.axis_name,
                axis_index_groups=self.axis_index_groups,
            )
            if not self.is_initializing() and self.is_mutable_collection("batch_stats"):
                ra_mean.value = self.momentum * ra_mean.value + (1.0 - self.momentum) * mean_val
                ra_var.value = self.momentum * ra_var.value + (1.0 - self.momentum) * var_val

        is_trailing_feat = feat_axis == arr.ndim - 1 or arr.ndim <= 1
        mean_b = mean_val if is_trailing_feat else _expand_axes(mean_val + 0.0, reduction_axes)
        var_b = var_val if is_trailing_feat else _expand_axes(var_val + 0.0, reduction_axes)
        bn_denom = ad_broadcast(ensure_array(jnp.sqrt(var_b + self.epsilon)), arr.shape)
        normed: JaxArray = (arr - ad_broadcast(mean_b, arr.shape)) / bn_denom
        if s_raw is not None:
            s_b = s_raw if is_trailing_feat else _expand_axes(s_raw + 0.0, reduction_axes)
            normed = normed * ad_broadcast(s_b, arr.shape)
        if b_raw is not None:
            b_b = b_raw if is_trailing_feat else _expand_axes(b_raw + 0.0, reduction_axes)
            normed = normed + ad_broadcast(b_b, arr.shape)
        return normed


class LayerNorm(Module):
    """Stateless Linen Layer Normalization over trailing or specified feature axes.

    Attributes:
        epsilon: Variance stabilization constant.
        dtype: Optional computation data type.
        param_dtype: Parameter initialization data type.
        use_bias: Whether to apply a learnable shift vector.
        use_scale: Whether to apply a learnable scale vector.
        reduction_axes: Axes over which mean and variance are reduced.
        feature_axes: Axes corresponding to ``scale`` and ``bias``.
    """

    epsilon: float
    dtype: Optional[DType]
    param_dtype: DType
    use_bias: bool
    use_scale: bool
    bias_init: InitializerLike
    scale_init: InitializerLike
    reduction_axes: Union[Axes, int, Sequence[int]]
    feature_axes: Union[Axes, int, Sequence[int]]
    axis_name: Optional[str]
    axis_index_groups: AxisIndexGroups
    use_fast_variance: bool
    promote_dtype: PromoteDtypeFn

    def __init__(
        self,
        epsilon: float = 1e-6,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
        use_bias: bool = True,
        use_scale: bool = True,
        bias_init: InitializerLike = zeros_init,
        scale_init: InitializerLike = ones_init,
        reduction_axes: Union[Axes, int, Sequence[int]] = -1,
        feature_axes: Union[Axes, int, Sequence[int]] = -1,
        axis_name: Optional[str] = None,
        axis_index_groups: AxisIndexGroups = None,
        use_fast_variance: bool = True,
        promote_dtype: PromoteDtypeFn = default_promote_dtype,
        name: Optional[str] = None,
    ) -> None:
        """Initialize a stateless Linen ``LayerNorm`` layer.

        Args:
            epsilon: Small float added to variance for stability. Defaults to ``1e-6``.
            dtype: Optional computation data type.
            param_dtype: Parameter initialization data type. Defaults to ``"float32"``.
            use_bias: Whether to apply a learnable bias parameter. Defaults to ``True``.
            use_scale: Whether to apply a learnable scale parameter. Defaults to ``True``.
            bias_init: Bias parameter initializer.
            scale_init: Scale parameter initializer.
            reduction_axes: Axis or axes over which moments are computed. Defaults to ``-1``.
            feature_axes: Axis or axes corresponding to ``scale`` and ``bias``. Defaults to ``-1``.
            axis_name: Optional parallel axis name.
            axis_index_groups: Optional device axis index groups.
            use_fast_variance: Whether to use fast variance computation. Defaults to ``True``.
            promote_dtype: Dtype promotion callable.
            name: Optional explicit module scope name.
        """
        super().__init__(name=name)
        self.epsilon = float(epsilon)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.use_bias = bool(use_bias)
        self.use_scale = bool(use_scale)
        self.bias_init = bias_init
        self.scale_init = scale_init
        self.reduction_axes = reduction_axes
        self.feature_axes = feature_axes
        self.axis_name = axis_name
        self.axis_index_groups = axis_index_groups
        self.use_fast_variance = bool(use_fast_variance)
        self.promote_dtype = promote_dtype

    @compact
    def __call__(self, x: ArrayLike, *, mask: Optional[ArrayLike] = None) -> JaxArray:
        """Apply Layer Normalization to ``x``.

        Args:
            x: Input tensor to normalize.
            mask: Optional mask tensor for masked normalization.

        Returns:
            Layer-normalized ``JaxArray`` matching the shape of ``x``.
        """
        arr = ensure_array(x, dtype=self.dtype)
        feat_axes = _normalize_axes(self.feature_axes, arr.ndim)
        feat_shape = tuple(arr.shape[ax] for ax in feat_axes)
        for ax, dim_sz in zip(feat_axes, feat_shape, strict=False):
            _assert_feature_dim(arr, ax, dim_sz)

        s_raw: Optional[JaxArray] = None
        if self.use_scale:
            s_fn = resolve_initializer(self.scale_init, ones_init)
            s_raw = self.param("scale", s_fn, feat_shape, self.param_dtype)
        b_raw: Optional[JaxArray] = None
        if self.use_bias:
            b_fn = resolve_initializer(self.bias_init, zeros_init)
            b_raw = self.param("bias", b_fn, feat_shape, self.param_dtype)

        if self.promote_dtype is not None:
            promoted = self.promote_dtype(arr, s_raw, b_raw, dtype=self.dtype)
            arr = promoted[0]
            if s_raw is not None:
                s_raw = promoted[1]
            if b_raw is not None:
                b_raw = promoted[2]

        red_axes = _normalize_axes(self.reduction_axes, arr.ndim)
        mean, var = _compute_moments(
            arr,
            red_axes,
            mask=mask,
            keepdims=True,
            subtract_mean=True,
            use_fast_variance=self.use_fast_variance,
            axis_name=self.axis_name,
            axis_index_groups=self.axis_index_groups,
        )
        ln_denom = ad_broadcast(ensure_array(jnp.sqrt(var + self.epsilon)), arr.shape)
        normed: JaxArray = (arr - ad_broadcast(mean, arr.shape)) / ln_denom

        non_feat_list: list[int] = []
        for idx_ax in range(arr.ndim):
            if idx_ax not in feat_axes:
                non_feat_list.append(idx_ax)
        non_feat_axes = tuple(non_feat_list)
        trailing_axes = tuple(range(arr.ndim - len(feat_axes), arr.ndim))
        is_trailing = feat_axes == trailing_axes

        if s_raw is not None:
            s_b = (
                s_raw
                if (is_trailing or not non_feat_axes)
                else _expand_axes(s_raw + 0.0, non_feat_axes)
            )
            normed = normed * ad_broadcast(s_b, arr.shape)
        if b_raw is not None:
            b_b = (
                b_raw
                if (is_trailing or not non_feat_axes)
                else _expand_axes(b_raw + 0.0, non_feat_axes)
            )
            normed = normed + ad_broadcast(b_b, arr.shape)
        return normed


class RMSNorm(Module):
    r"""Stateless Linen Root Mean Square Layer Normalization ($y = \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}} \cdot \gamma$).

    Attributes:
        epsilon: Mean-square stabilization constant.
        dtype: Optional computation data type.
        param_dtype: Parameter initialization data type.
        use_scale: Whether to apply a learnable scale vector.
        reduction_axes: Axes over which root-mean-square is computed.
        feature_axes: Axes corresponding to ``scale``.
        zero_centered: Whether to multiply by ``(1.0 + scale)`` instead of ``scale``.
    """

    epsilon: float
    dtype: Optional[DType]
    param_dtype: DType
    use_scale: bool
    scale_init: InitializerLike
    reduction_axes: Union[Axes, int, Sequence[int]]
    feature_axes: Union[Axes, int, Sequence[int]]
    axis_name: Optional[str]
    axis_index_groups: AxisIndexGroups
    use_fast_variance: bool
    promote_dtype: PromoteDtypeFn
    zero_centered: bool

    def __init__(
        self,
        epsilon: float = 1e-6,
        dtype: Optional[DType] = None,
        param_dtype: DType = "float32",
        use_scale: bool = True,
        scale_init: InitializerLike = ones_init,
        reduction_axes: Union[Axes, int, Sequence[int]] = -1,
        feature_axes: Union[Axes, int, Sequence[int]] = -1,
        axis_name: Optional[str] = None,
        axis_index_groups: AxisIndexGroups = None,
        use_fast_variance: bool = True,
        promote_dtype: PromoteDtypeFn = default_promote_dtype,
        zero_centered: bool = False,
        name: Optional[str] = None,
    ) -> None:
        """Initialize a stateless Linen ``RMSNorm`` layer.

        Args:
            epsilon: Small float added inside the square root for stability. Defaults to ``1e-6``.
            dtype: Optional computation data type.
            param_dtype: Parameter initialization data type. Defaults to ``"float32"``.
            use_scale: Whether to multiply by a learnable scale parameter. Defaults to ``True``.
            scale_init: Scale parameter initializer.
            reduction_axes: Axis or axes over which RMS is computed. Defaults to ``-1``.
            feature_axes: Axis or axes corresponding to ``scale``. Defaults to ``-1``.
            axis_name: Optional parallel axis name.
            axis_index_groups: Optional device axis index groups.
            use_fast_variance: Whether to use fast variance computation. Defaults to ``True``.
            promote_dtype: Dtype promotion callable.
            zero_centered: Whether to scale by ``(1.0 + scale)`` (Gemma-style) rather than ``scale``.
            name: Optional explicit module scope name.
        """
        super().__init__(name=name)
        self.epsilon = float(epsilon)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.use_scale = bool(use_scale)
        self.scale_init = scale_init
        self.reduction_axes = reduction_axes
        self.feature_axes = feature_axes
        self.axis_name = axis_name
        self.axis_index_groups = axis_index_groups
        self.use_fast_variance = bool(use_fast_variance)
        self.promote_dtype = promote_dtype
        self.zero_centered = bool(zero_centered)

    @compact
    def __call__(self, x: ArrayLike, *, mask: Optional[ArrayLike] = None) -> JaxArray:
        """Apply Root Mean Square Normalization to ``x``.

        Args:
            x: Input tensor to normalize.
            mask: Optional mask tensor.

        Returns:
            RMS-normalized ``JaxArray`` matching the shape of ``x``.
        """
        arr = ensure_array(x, dtype=self.dtype)
        feat_axes = _normalize_axes(self.feature_axes, arr.ndim)
        feat_shape = tuple(arr.shape[ax] for ax in feat_axes)
        for ax, dim_sz in zip(feat_axes, feat_shape, strict=False):
            _assert_feature_dim(arr, ax, dim_sz)

        s_raw: Optional[JaxArray] = None
        if self.use_scale:
            s_fn = resolve_initializer(self.scale_init, ones_init)
            s_raw = self.param("scale", s_fn, feat_shape, self.param_dtype)

        if self.promote_dtype is not None:
            promoted = self.promote_dtype(arr, s_raw, dtype=self.dtype)
            arr = promoted[0]
            if s_raw is not None:
                s_raw = promoted[1]

        red_axes = _normalize_axes(self.reduction_axes, arr.ndim)
        _, mean_sq = _compute_moments(
            arr,
            red_axes,
            mask=mask,
            keepdims=True,
            subtract_mean=False,
            use_fast_variance=self.use_fast_variance,
            axis_name=self.axis_name,
            axis_index_groups=self.axis_index_groups,
        )
        rms_denom = ad_broadcast(ensure_array(jnp.sqrt(mean_sq + self.epsilon)), arr.shape)
        normed: JaxArray = arr / rms_denom
        if s_raw is not None:
            eff_scale: JaxArray = ensure_array(1.0 + s_raw) if self.zero_centered else s_raw
            non_feat_list: list[int] = []
            for idx_ax in range(arr.ndim):
                if idx_ax not in feat_axes:
                    non_feat_list.append(idx_ax)
            non_feat_axes = tuple(non_feat_list)
            trailing_rms = tuple(range(arr.ndim - len(feat_axes), arr.ndim))
            s_b = (
                eff_scale
                if (feat_axes == trailing_rms or not non_feat_axes)
                else _expand_axes(eff_scale + 0.0, non_feat_axes)
            )
            normed = normed * ad_broadcast(s_b, arr.shape)
        return normed


__all__ = [
    "BatchNorm",
    "LayerNorm",
    "RMSNorm",
]
