"""Comprehensive 100% line, branch, and function coverage suite for `zero_flax.linen`, `_ad_ops`, `dialect`, and `nnx`.

Exercises all remaining execution paths across:
- `zero_flax.linen.module`: `setup()` vs `@compact`, weight sharing, `has_variable`, `is_mutable_collection`,
  `make_rng`, `bind()`, mutable/immutable `apply`, and domain error projections.
- `zero_flax.linen.linear`: `Dense`, `Conv`, `ConvTranspose`, and `Embed` (`__call__` and `attend`).
- `zero_flax.linen.normalization`: `BatchNorm`, `LayerNorm`, and `RMSNorm` across all axis, mask, and promotion modes.
- `zero_flax.linen.attention`: `MultiHeadDotProductAttention`, `MultiHeadAttention`, and `RoPE` (including 4-D AoT,
  autoregressive `"cache"` decoding, dropout, custom `attention_fn`, QK-LayerNorm/RMSNorm, and error guards).
- `zero_flax._ad_ops`: 1-D `linear_matmul_nd`, 0-D `embed_lookup`, strided/dilated/grouped `conv_spatial_ad`,
  dynamic `ProxyTensor` `compute_rope_cos_sin`, and `sdpa_attention_core` with causal/bias/3-D/4-D masks in AD.
- `zero_flax._algebra.dialect`: zero-copy `ProxyTensor` identity preservation, `COMPILER_TENSOR_VALUE_EQ`,
  `ZERO_FLAX_JAX_ARRAY_EQ`, variadic multi-input `FunctionalizedModule`, tuple/mapping outputs, and `Err` branches.
- `zero_flax.nnx`: `MultiHeadAttention` QK-norm overrides & traced `decode=True`, `LinearGeneral` traced/batched paths,
  unbatched/multi-batch `Conv`/`ConvTranspose`, `save_state(..., force=True)` overwrite, `Jit`, `Pmap`, `value_and_grad`, and `grad`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import zero_jax
import zero_optax
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig, ensure_tensor
from ml_switcheroo_compiler.ops import array as compiler_array
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, trace_callable_to_proven_graph
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Err, GraphCycleDiagnosticError, NodeId, Ok, TensorSpec
from zero_jax import numpy as jnp

from zero_flax import linen, nnx
from zero_flax._ad_ops import (
    compute_rope_cos_sin,
    conv_spatial_ad,
    embed_lookup,
    linear_matmul_nd,
    sdpa_attention_core,
)
from zero_flax._algebra.dialect import (
    COMPILER_TENSOR_VALUE_EQ,
    ZERO_FLAX_DIALECT_CONTRACT,
    ZERO_FLAX_JAX_ARRAY_EQ,
    ZERO_FLAX_RNG_WITNESS,
    ZERO_FLAX_TENSOR_ISO,
    functionalize_nnx_module,
)
from zero_flax._errors import raise_compiler_boundary, raise_ir_boundary
from zero_flax.core import FrozenDict, FrozenEntry
from zero_flax.nnx.state import Optimizer, save_state
from zero_flax.nnx.variables import Param, Variable, VariableBase
from zero_flax.types import (
    ArrayLike,
    DimensionNumbers,
    DType,
    JaxArray,
    PrecisionSpec,
    PRNGKeyLike,
    ensure_array,
)


def _custom_dot_general(
    lhs: ArrayLike,
    rhs: ArrayLike,
    dimension_numbers: DimensionNumbers,
    precision: PrecisionSpec = None,
    preferred_element_type: Optional[DType] = None,
) -> JaxArray:
    """Custom dot_general test helper contracting last axis of ``lhs`` with axis 0 of ``rhs``.

    Args:
        lhs: Left operand array.
        rhs: Right operand array.
        dimension_numbers: Contraction and batch dimension numbers.
        precision: Optional precision specification.
        preferred_element_type: Optional accumulation dtype.

    Returns:
        Contracted ``JaxArray``.
    """
    _ = (dimension_numbers, precision, preferred_element_type)
    res: JaxArray = jnp.dot(ensure_array(lhs), ensure_array(rhs))
    return res


def _custom_conv_op(lhs: ArrayLike, rhs: ArrayLike) -> JaxArray:
    """Custom 1x1 spatial conv callback multiplying ``lhs`` by ``rhs[0]``.

    Args:
        lhs: Input tensor ``(..., in_ch)``.
        rhs: Kernel tensor ``(1, in_ch, out_ch)``.

    Returns:
        Convolved ``JaxArray``.
    """
    k_arr = ensure_array(rhs)
    res: JaxArray = jnp.dot(ensure_array(lhs), k_arr[0])
    return res


def _custom_attention_fn(
    query: JaxArray,
    key: JaxArray,
    value: JaxArray,
    *,
    mask: Optional[ArrayLike] = None,
    dropout_rng: PRNGKeyLike = None,
    dropout_rate: float = 0.0,
    broadcast_dropout: bool = True,
    deterministic: bool = True,
    dtype: Optional[DType] = None,
    precision: PrecisionSpec = None,
) -> JaxArray:
    """Custom attention callback delegating to ``linen.dot_product_attention``.

    Args:
        query: Query head tensor.
        key: Key head tensor.
        value: Value head tensor.
        mask: Optional boolean mask.
        dropout_rng: Optional dropout PRNG key.
        dropout_rate: Dropout probability.
        broadcast_dropout: Whether to broadcast dropout.
        deterministic: Whether dropout is disabled.
        dtype: Optional dtype.
        precision: Optional precision.

    Returns:
        Attended head ``JaxArray``.
    """
    return linen.dot_product_attention(
        query,
        key,
        value,
        mask=mask,
        dropout_rng=dropout_rng,
        dropout_rate=dropout_rate,
        broadcast_dropout=broadcast_dropout,
        deterministic=deterministic,
        dtype=dtype,
        precision=precision,
    )


def test_linen_module_scope_setup_sharing_and_errors() -> None:
    """Cover setup(), shared submodules, RNG normalization, mutable specs, bind(), and error paths."""

    class SharedSetupNet(linen.Module):
        """Setup-style Linen module calling a shared Dense child twice and returning a tuple."""

        shared: linen.Dense
        late_child: Optional[linen.Dense]

        def __init__(self, name: Optional[str] = None) -> None:
            """Initialize SharedSetupNet descriptor.

            Args:
                name: Optional module scope name.
            """
            super().__init__(name=name)
            self.late_child = None

        def setup(self) -> None:
            """Declare a named shared ``Dense`` submodule."""
            self.shared = linen.Dense(3, name="shared_dense")

        def __call__(self, x: ArrayLike) -> tuple[JaxArray, JaxArray]:
            """Apply ``self.shared`` twice plus a pre-constructed child and counter state.

            Args:
                x: Input batch ``(B, 3)``.

            Returns:
                Tuple ``(primary_output, counter_value)``.
            """
            h1 = self.shared(x)
            h2 = self.shared(h1)
            has_cnt = self.has_variable("counts", "calls")
            cnt = self.variable("counts", "calls", lambda: ensure_array(0, dtype="int32"))
            if has_cnt and self.is_mutable_collection("counts"):
                cnt.value = cnt.value + 1
            if not self.is_initializing() and self.is_mutable_collection("noise"):
                _ = self.make_rng("dropout")
            ext = self.late_child(h2) if self.late_child is not None else h2
            return ext, cnt.value

        @linen.compact
        def helper_method(self, x: ArrayLike) -> JaxArray:
            """Explicit secondary method invoked via ``method=...``.

            Args:
                x: Input batch ``(B, 3)``.

            Returns:
                Projected ``JaxArray``.
            """
            return self.shared(x)

    pre_constructed = linen.Dense(3)
    net = SharedSetupNet()
    net.late_child = pre_constructed
    x = ensure_array([[1.0, 2.0, 3.0]], dtype="float32")

    # RNG normalization branches: None, Mapping with None/int/0-D/1-D key, PRNGKey array, missing "params"
    vars_no_params_key = net.init(
        {
            "dropout": 5,
            "aux_none": None,
            "zero_d": ensure_array(1, dtype="uint32"),
            "vec": jrandom_key(9),
        },
        x,
    )
    assert "params" in vars_no_params_key
    assert "counts" in vars_no_params_key

    vars_from_arr = net.init(jrandom_key(3), x)
    assert "params" in vars_from_arr
    vars_from_0d = net.init(ensure_array(7, dtype="uint32"), x)
    assert "params" in vars_from_0d
    vars_from_none = net.init({}, x)
    assert "params" in vars_from_none

    # Explicit method=... on init and apply
    vars_m = net.init(0, x, method=net.helper_method)
    out_m = net.apply(vars_m, x, method=net.helper_method)
    assert isinstance(out_m, jnp.ndarray) and out_m.shape == (1, 3)

    # Mutable variations: mutable=True, mutable="counts", mutable=["counts", "missing_col"], plain dict collections
    plain_vars: dict[str, FrozenEntry] = {
        "params": vars_no_params_key["params"].unfreeze()
        if isinstance(vars_no_params_key["params"], FrozenDict)
        else vars_no_params_key["params"],
        "counts": {"calls": ensure_array(2, dtype="int32")},
        "non_dict_top": ensure_array(1.0),
    }
    res_true = net.apply(plain_vars, x, rngs={"dropout": 11}, mutable=True)
    assert isinstance(res_true, tuple) and isinstance(res_true[1], FrozenDict)

    res_str = net.apply(vars_no_params_key, x, mutable="counts")
    assert isinstance(res_str, tuple) and "counts" in res_str[1]

    res_seq = net.apply(vars_no_params_key, x, mutable=["counts", "absent_col"])
    assert isinstance(res_seq, tuple) and "counts" in res_seq[1] and "absent_col" not in res_seq[1]

    # bind() with FrozenDict and plain dict + rngs
    bound_a = net.bind(vars_no_params_key)
    b_out = bound_a(x)
    assert isinstance(b_out, tuple) and len(b_out) == 2
    bound_b = net.bind(plain_vars, rngs=4)
    assert isinstance(bound_b(x), tuple)

    # Unbound direct call & outside-scope access errors
    unbound_dense = linen.Dense(4)
    with pytest.raises(TypeError, match="Unbound Linen Module"):
        _ = unbound_dense(x)
    with pytest.raises(TypeError, match="outside .init"):
        _ = unbound_dense.is_initializing()

    # Non-callable Linen Module without __call__
    class NoCallModule(linen.Module):
        """Module intentionally omitting ``__call__``."""

    no_call = NoCallModule()
    with pytest.raises(TypeError, match="does not define a callable __call__"):
        _ = no_call.init(0, x)

    # Missing RNG stream, missing variable, submodule-instead-of-leaf, immutable mutation, corrupted intermediate dict
    class ErrorProbeModule(linen.Module):
        """Probe module triggering scope lookup and mutability errors."""

        mode: str

        def __init__(self, mode: str) -> None:
            """Initialize ErrorProbeModule with ``mode``.

            Args:
                mode: Error branch selector string.
            """
            super().__init__()
            self.mode = mode

        @linen.compact
        def __call__(self, inp: ArrayLike) -> JaxArray:
            """Execute the selected probe branch.

            Args:
                inp: Sample input tensor.

            Returns:
                Input cast to ``JaxArray``.
            """
            arr = ensure_array(inp)
            if self.mode == "missing_rng":
                _ = self.make_rng("nonexistent_stream")
            elif self.mode == "missing_var":
                v = self.variable("stats", "missing_v")
                _ = v.value
            elif self.mode == "submodule_as_var":
                v_sub = self.variable("params", "sub_dict")
                _ = v_sub.value
            elif self.mode == "mutate_immutable":
                v_im = self.variable("stats", "val")
                v_im.value = arr
            elif self.mode == "corrupt_parent_path":
                child = ErrorProbeChild(name="leaf_clash")
                return child(arr)
            return arr

    class ErrorProbeChild(linen.Module):
        """Child module attempting to write under a non-dict path collision."""

        @linen.compact
        def __call__(self, inp: ArrayLike) -> JaxArray:
            """Attempt to write variable when parent collection entry is a tensor instead of a dict.

            Args:
                inp: Input tensor.

            Returns:
                Input ``JaxArray``.
            """
            arr = ensure_array(inp)
            v = self.variable("stats", "x", lambda: arr)
            if self.has_variable("stats", "x"):
                return v.value
            return arr

    with pytest.raises(KeyError, match="nonexistent_stream"):
        _ = ErrorProbeModule("missing_rng").apply({"params": {}}, x, rngs=None)
    with pytest.raises(KeyError, match="missing_v"):
        _ = ErrorProbeModule("missing_var").apply({"params": {}}, x)
    with pytest.raises(KeyError, match="submodule mapping"):
        _ = ErrorProbeModule("submodule_as_var").apply({"params": {"sub_dict": {"w": x}}}, x)
    with pytest.raises(KeyError, match="immutable Linen collection"):
        _ = ErrorProbeModule("mutate_immutable").apply({"stats": {"val": x}}, x, mutable=False)
    corrupt_res = ErrorProbeModule("corrupt_parent_path").apply(
        {"stats": {"leaf_clash": x}}, x, mutable=["stats"]
    )
    assert isinstance(corrupt_res, tuple)


def jrandom_key(seed: int) -> JaxArray:
    """Create a 2-element ``uint32`` PRNG key ``JaxArray`` from ``seed``.

    Args:
        seed: Integer PRNG seed.

    Returns:
        PRNG key ``JaxArray``.
    """
    return zero_jax.random.PRNGKey(seed)


def test_linen_linear_conv_convtranspose_and_embed_all_branches() -> None:
    """Cover every configuration and error branch in `zero_flax.linen.linear`."""
    # Dense: use_bias=False, promote_dtype=None, custom dot_general, 0-D error, mismatched kernel error
    d_custom = linen.Dense(3, use_bias=False, promote_dtype=None, dot_general=_custom_dot_general)
    x2 = ensure_array([[1.0, 2.0]], dtype="float32")
    vd = d_custom.init(0, x2)
    yd = d_custom.apply(vd, x2)
    assert isinstance(yd, jnp.ndarray) and yd.shape == (1, 3)

    d_bias_no_promo = linen.Dense(2, use_bias=True, promote_dtype=None)
    vb = d_bias_no_promo.init(1, x2)
    assert ensure_array(
        d_bias_no_promo.apply(vb, x2)
        if not isinstance(d_bias_no_promo.apply(vb, x2), tuple)
        else x2
    ).shape == (1, 2)

    d_nobias_promo = linen.Dense(2, use_bias=False)
    v_nbp = d_nobias_promo.init(2, x2)
    assert isinstance(d_nobias_promo.apply(v_nbp, x2), jnp.ndarray)

    with pytest.raises(ValueError, match="at least 1 dimension"):
        _ = d_custom.init(0, ensure_array(1.0))
    with pytest.raises(ValueError, match="does not match initialized kernel"):
        _ = d_custom.apply(vd, ensure_array([[1.0, 2.0, 3.0]], dtype="float32"))

    # Conv: invalid group count, rank too small, in_features % groups != 0, padded_size < eff_k
    with pytest.raises(ValueError, match="positive divisor"):
        _ = linen.Conv(4, kernel_size=3, feature_group_count=3)

    c1d = linen.Conv(
        4,
        kernel_size=2,
        feature_group_count=2,
        use_bias=False,
        mask=ensure_array([[[1.0, 1.0, 1.0, 1.0]], [[1.0, 1.0, 1.0, 1.0]]], dtype="float32"),
        promote_dtype=None,
    )
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        _ = c1d.init(0, ensure_array([1.0, 2.0]))
    with pytest.raises(ValueError, match="divisible by feature_group_count"):
        _ = c1d.init(0, ensure_array([[1.0, 2.0, 3.0]], dtype="float32"))

    # Unbatched (L, C) and multi-batch (B1, B2, L, C) and CIRCULAR padding
    x_unbatched = ensure_array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype="float32")
    vc1 = c1d.init(0, x_unbatched)
    out_unb = c1d.apply(vc1, x_unbatched)
    assert isinstance(out_unb, jnp.ndarray) and out_unb.shape == (3, 4)

    x_multibatch = ensure_array(np.ones((2, 2, 3, 2), dtype=np.float32))
    out_mb = c1d.apply(vc1, x_multibatch)
    assert isinstance(out_mb, jnp.ndarray) and out_mb.shape == (2, 2, 3, 4)

    c_circ = linen.Conv(2, kernel_size=2, padding="CIRCULAR")
    v_circ = c_circ.init(0, x_unbatched)
    assert isinstance(c_circ.apply(v_circ, x_unbatched), jnp.ndarray)

    c_valid_big = linen.Conv(2, kernel_size=5, padding="VALID")
    with pytest.raises(ValueError, match="smaller than effective kernel"):
        _ = c_valid_big.init(0, x_unbatched)

    # Custom conv_general_dilated with and without bias
    c_custom_b = linen.Conv(3, kernel_size=1, use_bias=True, conv_general_dilated=_custom_conv_op)
    v_cb = c_custom_b.init(0, x_unbatched)
    assert isinstance(c_custom_b.apply(v_cb, x_unbatched), jnp.ndarray)
    c_custom_nb = linen.Conv(3, kernel_size=1, use_bias=False, conv_general_dilated=_custom_conv_op)
    v_cnb = c_custom_nb.init(0, x_unbatched)
    assert isinstance(c_custom_nb.apply(v_cnb, x_unbatched), jnp.ndarray)

    # ConvTranspose: 1-D int kernel_size, 2-D tuple kernel_size, transpose_kernel=True/False,
    # mask, use_bias=False, promote_dtype=None, CIRCULAR with strides>1 and strides==1,
    # unbatched, 1-batch, multi-batch, rank error, and AD tracing!
    ct_err = linen.ConvTranspose(2, kernel_size=(2, 2))
    with pytest.raises(ValueError, match="at least 3 dimensions"):
        _ = ct_err.init(0, ensure_array([[1.0, 2.0]], dtype="float32"))

    ct_1d = linen.ConvTranspose(
        2,
        kernel_size=2,
        strides=2,
        padding="CIRCULAR",
        transpose_kernel=True,
        mask=ensure_array([[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]], dtype="float32"),
    )
    v_ct1 = ct_1d.init(0, x_unbatched)
    y_ct_unb = ct_1d.apply(v_ct1, x_unbatched)
    assert isinstance(y_ct_unb, jnp.ndarray) and y_ct_unb.ndim == 2
    y_ct_1b = ct_1d.apply(v_ct1, ensure_array(np.ones((2, 3, 2), dtype=np.float32)))
    assert isinstance(y_ct_1b, jnp.ndarray) and y_ct_1b.ndim == 3
    y_ct_mb = ct_1d.apply(v_ct1, x_multibatch)
    assert isinstance(y_ct_mb, jnp.ndarray) and y_ct_mb.ndim == 4

    ct_circ_s1 = linen.ConvTranspose(
        2, kernel_size=(2,), strides=1, padding="CIRCULAR", use_bias=False, promote_dtype=None
    )
    v_cts1 = ct_circ_s1.init(0, x_unbatched)
    assert isinstance(ct_circ_s1.apply(v_cts1, x_unbatched), jnp.ndarray)

    ct_nobias_promo = linen.ConvTranspose(2, kernel_size=2, use_bias=False)
    v_ct_nbp = ct_nobias_promo.init(0, x_unbatched)
    assert isinstance(ct_nobias_promo.apply(v_ct_nbp, x_unbatched), jnp.ndarray)

    ct_std = linen.ConvTranspose(2, kernel_size=2, strides=2, padding="SAME")
    x_1b = ensure_array(np.ones((2, 3, 2), dtype=np.float32))
    v_ct_std = ct_std.init(0, x_1b)

    def _ct_loss(v: FrozenDict, inp: JaxArray) -> JaxArray:
        """Compute scalar loss through ``linen.ConvTranspose`` for AD coverage.

        Args:
            v: Variable ``FrozenDict``.
            inp: 3-D input tensor.

        Returns:
            Scalar loss ``JaxArray``.
        """
        raw = ct_std.apply(v, inp)
        t = raw[0] if isinstance(raw, tuple) else raw
        arr = t[0] if isinstance(t, tuple) else t
        return ensure_array(jnp.mean(arr * arr))

    ct_l, ct_g = zero_jax.value_and_grad(_ct_loss)(v_ct_std, x_1b)
    assert ct_l.shape == ()
    assert isinstance(ct_g, FrozenDict)

    # Embed: explicit dtype, promote_dtype=None, and Embed.attend (with and without promote_dtype)
    emb = linen.Embed(num_embeddings=6, features=4, dtype="float32")
    tok = ensure_array([1, 3], dtype="int32")
    v_emb = emb.init(0, tok)
    y_emb = emb.apply(v_emb, tok)
    assert isinstance(y_emb, jnp.ndarray) and y_emb.shape == (2, 4)
    att_logits = emb.apply(v_emb, y_emb, method=emb.attend)
    assert isinstance(att_logits, jnp.ndarray) and att_logits.shape == (2, 6)

    emb_np = linen.Embed(num_embeddings=4, features=3, promote_dtype=None)
    v_emb_np = emb_np.init(0, tok)
    y_emb_np = emb_np.apply(v_emb_np, tok)
    assert isinstance(y_emb_np, jnp.ndarray)
    att_np = emb_np.apply(v_emb_np, y_emb_np, method=emb_np.attend)
    assert isinstance(att_np, jnp.ndarray) and att_np.shape == (2, 4)


def test_linen_normalization_all_branches() -> None:
    """Cover running-average, non-trailing axes, no-scale/no-bias, and promote_dtype=None in Linen norms."""
    x_nchw = ensure_array(np.ones((2, 3, 2, 2), dtype=np.float32))

    # BatchNorm: use_running_average=True, axis=1 (non-trailing), use_scale/use_bias=False, promote_dtype=None
    bn_nchw = linen.BatchNorm(axis=1, use_running_average=False)
    v_bn = bn_nchw.init(0, x_nchw)
    # Apply with mutable=False and use_running_average=False (covers is_mutable_collection False)
    out_im = bn_nchw.apply(v_bn, x_nchw, use_running_average=False, mutable=False)
    assert isinstance(out_im, jnp.ndarray) and out_im.shape == (2, 3, 2, 2)
    # Apply with use_running_average=True (covers lines 203-204!)
    out_ra = bn_nchw.apply(v_bn, x_nchw, use_running_average=True)
    assert isinstance(out_ra, jnp.ndarray) and out_ra.shape == (2, 3, 2, 2)

    bn_bare = linen.BatchNorm(
        use_running_average=True, use_scale=False, use_bias=False, promote_dtype=None
    )
    x_1d = ensure_array([1.0, 2.0, 3.0], dtype="float32")
    v_bare = bn_bare.init(0, x_1d)
    assert isinstance(bn_bare.apply(v_bare, x_1d), jnp.ndarray)

    # LayerNorm: non-trailing feature_axes=1, use_scale=False, use_bias=False, promote_dtype=None
    ln_mid = linen.LayerNorm(reduction_axes=1, feature_axes=1)
    v_ln_mid = ln_mid.init(0, x_nchw)
    assert isinstance(ln_mid.apply(v_ln_mid, x_nchw), jnp.ndarray)

    ln_bare = linen.LayerNorm(use_scale=False, use_bias=False, promote_dtype=None)
    v_ln_bare = ln_bare.init(0, x_1d)
    assert isinstance(ln_bare.apply(v_ln_bare, x_1d), jnp.ndarray)

    # RMSNorm: non-trailing feature_axes=1, use_scale=False, promote_dtype=None
    rms_mid = linen.RMSNorm(reduction_axes=1, feature_axes=1)
    v_rms_mid = rms_mid.init(0, x_nchw)
    assert isinstance(rms_mid.apply(v_rms_mid, x_nchw), jnp.ndarray)

    rms_bare = linen.RMSNorm(use_scale=False, promote_dtype=None)
    v_rms_bare = rms_bare.init(0, x_1d)
    assert isinstance(rms_bare.apply(v_rms_bare, x_1d), jnp.ndarray)

    # Default promote_dtype with use_scale=False / use_bias=False
    bn_promo_nosc = linen.BatchNorm(use_running_average=True, use_scale=False, use_bias=False)
    assert isinstance(bn_promo_nosc.apply(bn_promo_nosc.init(0, x_1d), x_1d), jnp.ndarray)
    ln_promo_nosc = linen.LayerNorm(use_scale=False, use_bias=False)
    assert isinstance(ln_promo_nosc.apply(ln_promo_nosc.init(0, x_1d), x_1d), jnp.ndarray)
    rms_promo_nosc = linen.RMSNorm(use_scale=False)
    assert isinstance(rms_promo_nosc.apply(rms_promo_nosc.init(0, x_1d), x_1d), jnp.ndarray)


def test_linen_and_nnx_attention_and_rope_all_branches() -> None:
    """Cover 1-head, 2-D, decode cache, dropout, custom attention_fn, QK-norm, masks, and RoPE branches."""
    # Mask helpers: make_attention_mask (default and pairwise_fn), make_causal_mask 1-D, combine_masks
    tok_a = ensure_array([[1, 2, 0]], dtype="int32")
    m_def = nnx.make_attention_mask(tok_a, tok_a)
    assert m_def.shape == (1, 1, 3, 3)
    m_pair = nnx.make_attention_mask(tok_a, tok_a, pairwise_fn=lambda a, b: a == b)
    assert m_pair.shape == (1, 1, 3, 3)
    m_1d = nnx.make_causal_mask(ensure_array([1, 2, 3], dtype="int32"))
    assert m_1d.shape == (1, 3, 3)
    assert nnx.combine_masks(None, None) is None
    m_comb = nnx.combine_masks(None, m_def, m_pair)
    assert m_comb is not None and m_comb.shape == (1, 1, 3, 3)

    # Linen MultiHeadDotProductAttention validation errors
    with pytest.raises(ValueError, match="num_heads must be positive"):
        _ = linen.MultiHeadDotProductAttention(num_heads=0)
    with pytest.raises(ValueError, match="divisible by num_kv_heads"):
        _ = linen.MultiHeadDotProductAttention(num_heads=4, num_kv_heads=3)
    with pytest.raises(ValueError, match="qk_norm_type"):
        _ = linen.MultiHeadDotProductAttention(num_heads=2, qk_norm_type="bad_norm")

    mha_bad_qkv = linen.MultiHeadDotProductAttention(num_heads=3, qkv_features=4)
    with pytest.raises(ValueError, match="positive multiple of num_heads"):
        _ = mha_bad_qkv.init(0, ensure_array([[[1.0, 2.0, 3.0, 4.0]]], dtype="float32"))

    # 1-head, 2-D input (B, C), normalize_qk=True ("layernorm"), dropout, custom attention_fn
    x_2d = ensure_array([[1.0, 2.0, 3.0, 4.0], [0.5, -0.5, 0.2, 0.8]], dtype="float32")
    mha_2d = linen.MultiHeadAttention(
        num_heads=1,
        normalize_qk=True,
        qk_norm_type="layernorm",
        dropout_rate=0.1,
        deterministic=False,
        attention_fn=_custom_attention_fn,
    )
    v_2d = mha_2d.init({"params": 0, "dropout": 1}, x_2d)
    y_2d = mha_2d.apply(v_2d, x_2d, rngs={"dropout": 2})
    assert isinstance(y_2d, jnp.ndarray) and y_2d.shape == (2, 4)

    # Linen decode=True autoregressive KV-cache init + mutable/immutable apply (with and without mask)
    mha_dec = linen.MultiHeadDotProductAttention(num_heads=2, decode=True)
    x_seq = ensure_array(np.ones((1, 3, 4), dtype=np.float32))
    v_dec = mha_dec.init(0, x_seq)
    assert "cache" in v_dec
    x_step = ensure_array(np.ones((1, 1, 4), dtype=np.float32))
    step_res = mha_dec.apply(v_dec, x_step, mutable=["cache"])
    assert isinstance(step_res, tuple)
    y_step, updated_cache = step_res
    assert isinstance(y_step, jnp.ndarray) and y_step.shape == (1, 1, 4)
    assert int(ensure_array(updated_cache["cache"]["cache_index"]).item()) == 1
    # Read-only apply with explicit mask when decode=True
    explicit_m = ensure_array(np.ones((1, 1, 1, 3), dtype=bool))
    y_ro = mha_dec.apply(
        {"params": v_dec["params"], "cache": updated_cache["cache"]},
        x_step,
        mask=explicit_m,
        mutable=False,
    )
    assert isinstance(y_ro, jnp.ndarray) and y_ro.shape == (1, 1, 4)

    # Linen RoPE validation errors, 1-D input, half_dim==0, odd features, max_seq_len, 2-D positions, 4-D AoT
    with pytest.raises(ValueError, match="positive and even"):
        _ = linen.RoPE(embedding_size=3)
    rope_big = linen.RoPE(embedding_size=8)
    with pytest.raises(ValueError, match="smaller than embedding_size"):
        _ = rope_big.init(0, ensure_array([[1.0, 2.0, 3.0, 4.0]], dtype="float32"))

    rope_def = linen.RoPE(max_seq_len=2)
    v_rp = rope_def.init(0, ensure_array([1.0, 2.0], dtype="float32"))
    # 1-D input (ndim < 2)
    assert ensure_array(rope_def.apply(v_rp, ensure_array([1.0, 2.0]))).shape == (2,)
    # half_dim == 0 (last dim 1)
    assert ensure_array(rope_def.apply(v_rp, ensure_array([[1.0], [2.0]]))).shape == (2, 1)
    # Odd features (last dim 5 -> rest slice concatenated!) + 2-D positions (B, T)
    x_odd = ensure_array(np.ones((2, 3, 5), dtype=np.float32))
    pos_2d = ensure_array([[0, 1, 2], [0, 1, 2]], dtype="int32")
    y_odd = rope_def.apply(v_rp, x_odd, positions=pos_2d)
    assert isinstance(y_odd, jnp.ndarray) and y_odd.shape == (2, 3, 5)

    # 4-D (B, T, H, head_dim) AoT tracing on both nnx.RoPE and linen.RoPE + dynamic ProxyTensor positions
    nnx_rope = nnx.RoPE(embedding_size=4, max_seq_len=4)
    x_4d = ensure_array(np.ones((2, 3, 2, 4), dtype=np.float32))
    lowered_rope4d = nnx.Jit(nnx_rope).lower(x_4d)
    assert lowered_rope4d.proven_graph is not None

    def _dynamic_pos_thunk(*proxies: ProxyTensor) -> CompilerTensor:
        """Trace ``compute_rope_cos_sin`` with symbolic ``ProxyTensor`` operands.

        Args:
            *proxies: Symbolic ``(p_x, p_pos)`` ``ProxyTensor`` pair.

        Returns:
            Rotated ``CompilerTensor``.
        """
        jx = jnp.ndarray(
            CompilerTensor(proxies[0], TensorConfig((2, 3, 4), CompilerDType.float32, None))
        )
        jp = jnp.ndarray(
            CompilerTensor(proxies[1], TensorConfig((2, 3), CompilerDType.float32, None))
        )
        c_b, s_b = compute_rope_cos_sin((2, 3, 2), 3, -2, 3, 2, 10000.0, 2, jp, "float32")
        c_n, s_n = compute_rope_cos_sin((2, 3, 2), 3, -2, 3, 2, 10000.0, None, jp, "float32")
        out_j = (
            nnx_rope(jx, positions=jp)
            + c_b[..., :1] * 0.0
            + s_b[..., :1] * 0.0
            + c_n[..., :1] * 0.0
            + s_n[..., :1] * 0.0
        )
        return ensure_tensor(out_j._tensor)

    dyn_res = trace_callable_to_proven_graph(
        _dynamic_pos_thunk,
        {
            "x": TensorSpec(shape=(2, 3, 4), dtype=IRDType.float32),
            "pos": TensorSpec(shape=(2, 3), dtype=IRDType.float32),
        },
        name="DynamicRoPE",
    )
    assert isinstance(dyn_res, Ok)

    # Concrete short positions padding branch in compute_rope_cos_sin
    c_short, s_short = compute_rope_cos_sin(
        (2, 3, 2), 3, -2, 3, 2, 10000.0, None, ensure_array([0.0], dtype="float32"), "float32"
    )
    assert c_short.shape == (1, 1, 2) and s_short.shape == (1, 1, 2)

    # NNX MultiHeadAttention: invalid qk_norm_type, custom query_ln/key_ln (Module and callable),
    # and decode=True traced both inside nnx.Jit.trace (ProxyTensor cache_index) and outside nnx.split!
    rngs = nnx.Rngs(0)
    with pytest.raises(ValueError, match="qk_norm_type"):
        _ = nnx.MultiHeadAttention(num_heads=2, in_features=4, qk_norm_type="invalid", rngs=rngs)

    mha_custom_a = nnx.MultiHeadAttention(
        num_heads=2,
        in_features=4,
        normalize_qk=True,
        query_ln=nnx.RMSNorm(2, rngs=rngs),
        key_ln=lambda z: ensure_array(z),
        rngs=rngs,
    )
    assert mha_custom_a(ensure_array(np.ones((1, 2, 4), dtype=np.float32))).shape == (1, 2, 4)

    mha_custom_b = nnx.MultiHeadAttention(
        num_heads=2,
        in_features=4,
        normalize_qk=True,
        query_ln=lambda z: ensure_array(z),
        key_ln=nnx.RMSNorm(2, rngs=rngs),
        rngs=rngs,
    )
    assert mha_custom_b(ensure_array(np.ones((1, 2, 4), dtype=np.float32))).shape == (1, 2, 4)

    nnx_dec = nnx.MultiHeadAttention(num_heads=2, in_features=4, decode=True, rngs=rngs)
    nnx_dec.init_cache((1, 3, 4))
    traced_dec = nnx.Jit(nnx_dec).trace(x_step)
    assert traced_dec.proven_graph is not None
    assert nnx_dec.cache_index is not None and nnx_dec.cache_index.value == 0

    def _raw_dec_trace(*proxies: ProxyTensor) -> CompilerTensor:
        """Trace ``nnx_dec`` directly without ``nnx.split`` to verify concrete cache protection.

        Args:
            *proxies: Symbolic step input ``ProxyTensor`` tuple.

        Returns:
            Traced output ``CompilerTensor``.
        """
        jx = jnp.ndarray(
            CompilerTensor(proxies[0], TensorConfig((1, 1, 4), CompilerDType.float32, None))
        )
        return ensure_tensor(nnx_dec(jx)._tensor)

    raw_dec_res = trace_callable_to_proven_graph(
        _raw_dec_trace,
        {"x": TensorSpec(shape=(1, 1, 4), dtype=IRDType.float32)},
        name="RawDecodeTrace",
    )
    assert isinstance(raw_dec_res, Ok)
    assert nnx_dec.cache_index is not None and nnx_dec.cache_index.value == 0


def test_ad_ops_and_nnx_remaining_branches(tmp_path: Path) -> None:
    """Cover 1-D linear_matmul_nd, 0-D embed_lookup, strided/dilated/grouped conv_spatial_ad, SDPA AD, and NNX edges.

    Args:
        tmp_path: Pytest temporary directory for composite ``save_state(..., force=True)``.
    """
    # 1-D linear_matmul_nd & 0-D embed_lookup in AD
    w = ensure_array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    v1 = ensure_array([0.5, -1.0], dtype="float32")
    loss_1d, g_w = zero_jax.value_and_grad(lambda k: jnp.sum(linear_matmul_nd(v1, k)))(w)
    assert loss_1d.shape == () and g_w.shape == (2, 2)

    tbl = ensure_array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype="float32")
    idx0 = ensure_array(1, dtype="int32")
    loss_0d, g_tbl = zero_jax.value_and_grad(lambda t: jnp.sum(embed_lookup(t, idx0)))(tbl)
    assert loss_0d.shape == () and g_tbl.shape == (3, 2)

    # Strided, input-dilated, padded, grouped conv_spatial_ad in AD
    x_c = ensure_array(np.ones((1, 3, 4), dtype=np.float32))
    k_c = ensure_array(np.ones((2, 2, 4), dtype=np.float32))

    def _grouped_conv_loss(kern: JaxArray) -> JaxArray:
        """Compute scalar loss on strided, padded, input-dilated, grouped ``conv_spatial_ad``.

        Args:
            kern: Grouped convolution filter ``(2, 2, 4)``.

        Returns:
            Scalar sum ``JaxArray``.
        """
        y = conv_spatial_ad(
            x_c,
            kern,
            strides=(2,),
            padding_pairs=[(1, 1)],
            lhs_dilation=(2,),
            kernel_dilation=(1,),
            feature_group_count=2,
        )
        return ensure_array(jnp.sum(y))

    lc, gc = zero_jax.value_and_grad(_grouped_conv_loss)(k_c)
    assert lc.shape == () and gc.shape == (2, 2, 4)

    # sdpa_attention_core in AD with is_causal=True, 3-D bias, and 2-D mask (plus 4-D multi-head mask)
    q4 = ensure_array(np.ones((2, 3, 2, 2), dtype=np.float32))
    b3 = ensure_array(np.zeros((2, 3, 3), dtype=np.float32))
    m2 = ensure_array(np.ones((3, 3), dtype=bool))
    m4 = ensure_array(np.ones((2, 2, 3, 3), dtype=bool))

    def _sdpa_ad_loss(q_param: JaxArray) -> JaxArray:
        """Exercise ``is_causal=True``, 3-D ``bias``, 2-D ``mask``, and 4-D ``mask`` inside AD.

        Args:
            q_param: 4-D query parameter ``(2, 3, 2, 2)``.

        Returns:
            Scalar attention sum ``JaxArray``.
        """
        a1, _ = sdpa_attention_core(q_param, q_param, q_param, bias=b3, mask=m2, is_causal=True)
        a2, _ = sdpa_attention_core(q_param, q_param, q_param, mask=m4)
        a3, _ = sdpa_attention_core(q_param, q_param, q_param, is_causal=True)
        return ensure_array(jnp.sum(a1 + a2 + a3))

    ls, gs = zero_jax.value_and_grad(_sdpa_ad_loss)(q4)
    assert ls.shape == () and gs.shape == (2, 3, 2, 2)

    # NNX LinearGeneral: 1-D out_features traced via Jit.trace + batch_axis with bias
    rngs = nnx.Rngs(0)
    lg_1d = nnx.LinearGeneral(4, 3, rngs=rngs)
    assert (
        nnx.Jit(lg_1d).trace(ensure_array([[1.0, 2.0, 3.0, 4.0]], dtype="float32")).proven_graph
        is not None
    )

    lg_batched = nnx.LinearGeneral(4, 3, batch_axis={0: 2}, use_bias=True, rngs=rngs)
    y_lgb = lg_batched(ensure_array(np.ones((2, 5, 4), dtype=np.float32)))
    assert y_lgb.shape == (2, 5, 3)

    # NNX Conv & ConvTranspose unbatched and multi-batch in traced/eager modes
    nnx_c = nnx.Conv(2, 3, kernel_size=2, rngs=rngs)
    assert nnx_c(ensure_array(np.ones((4, 2), dtype=np.float32))).shape == (4, 3)
    assert nnx_c(ensure_array(np.ones((2, 2, 4, 2), dtype=np.float32))).shape == (2, 2, 4, 3)

    nnx_ct = nnx.ConvTranspose(2, 3, kernel_size=2, rngs=rngs)
    assert nnx_ct(ensure_array(np.ones((4, 2), dtype=np.float32))).shape == (4, 3)
    assert nnx_ct(ensure_array(np.ones((2, 2, 4, 2), dtype=np.float32))).shape == (2, 2, 4, 3)
    assert (
        nnx.Jit(nnx_ct).trace(ensure_array(np.ones((1, 4, 2), dtype=np.float32))).proven_graph
        is not None
    )

    # NNX composite save_state(..., force=True) overwrite of existing directory
    lin_m = nnx.Linear(2, 2, rngs=rngs)
    opt_m = Optimizer(lin_m, zero_optax.sgd(0.01))
    ckpt_dir = tmp_path / "force_composite_ckpt"
    assert save_state(ckpt_dir, lin_m.state(), optimizer=opt_m, force=True)
    assert save_state(ckpt_dir, lin_m.state(), optimizer=opt_m, force=True)

    # NNX Jit.trace_count, non-callable Jit.trace error, callable/kwarg Jit.trace (tuple & empty tuple),
    # Pmap all_unmapped scalar fallback, secondary-Module AD error, PyTree value_and_grad, and grad(has_aux=True/False)
    j_lin = nnx.Jit(lin_m)
    assert j_lin.trace_count == 0

    # Module traced with kwargs -> routes through _callable_trace_thunk Module branch!
    class KwModule(nnx.Module):
        """NNX module accepting a keyword tensor argument."""

        w: Param[JaxArray]

        def __init__(self) -> None:
            """Initialize KwModule."""
            super().__init__()
            self.w = self.register_variable("w", Param(ensure_array([2.0, 3.0], dtype="float32")))
            self.finish_init()

        def __call__(self, x: ArrayLike, *, scale: ArrayLike = 1.0) -> JaxArray:
            """Compute ``x * w * scale``.

            Args:
                x: Input vector.
                scale: Keyword scale operand.

            Returns:
                Scaled ``JaxArray``.
            """
            return ensure_array(x) * ensure_array(self.w.value) * ensure_array(scale)

    kw_mod = KwModule()
    traced_kw = nnx.Jit(kw_mod).trace(
        ensure_array([1.0, 2.0], dtype="float32"),
        scale=ensure_array(0.5, dtype="float32"),
    )
    assert traced_kw.proven_graph is not None

    def _tup_target(*args: ArrayLike, **kwargs: ArrayLike) -> tuple[JaxArray, JaxArray]:
        """Return a 2-tuple of ``JaxArray``s for ``Jit.trace``.

        Args:
            *args: Positional array operands.
            **kwargs: Unused keyword operands.

        Returns:
            2-tuple of ``JaxArray``s.
        """
        _ = kwargs
        arr = ensure_array(args[0])
        return arr + 1.0, arr * 2.0

    def _empty_tup_target(*args: ArrayLike, **kwargs: ArrayLike) -> tuple[JaxArray, ...]:
        """Return an empty tuple for ``Jit.trace``.

        Args:
            *args: Positional array operands.
            **kwargs: Unused keyword operands.

        Returns:
            Empty tuple.
        """
        _ = (args, kwargs)
        return ()

    def _scalar_inc_target(*args: ArrayLike, **kwargs: ArrayLike) -> JaxArray:
        """Add ``1.0`` to ``args[0]`` for ``Pmap`` scalar unmapped branch.

        Args:
            *args: Positional scalar operand.
            **kwargs: Unused keyword operands.

        Returns:
            Incremented ``JaxArray``.
        """
        _ = kwargs
        return ensure_array(args[0]) + 1.0

    traced_tup = nnx.Jit(_tup_target).trace(ensure_array([1.0, 2.0], dtype="float32"))
    assert traced_tup.proven_graph is not None
    traced_empty = nnx.Jit(_empty_tup_target).trace(ensure_array([1.0, 2.0], dtype="float32"))
    assert traced_empty.proven_graph is not None

    class NonCallableNnx(nnx.Module):
        """NNX module without ``__call__``."""

        def __init__(self) -> None:
            """Initialize empty NonCallableNnx."""
            super().__init__()
            self.finish_init()

    with pytest.raises(TypeError):
        _ = nnx.Jit(NonCallableNnx()).trace(ensure_array([1.0], dtype="float32"))

    # Pmap with scalar argument (all_unmapped and axis_size is None -> line 1529)
    pm_scalar = nnx.Pmap(_scalar_inc_target)
    assert float(ensure_array(pm_scalar(ensure_array(3.0))).item()) == 4.0

    # raise_compiler_boundary & raise_ir_boundary Ok and Err branches + where VJP
    assert raise_compiler_boundary(Ok(7)) == 7
    with pytest.raises(ValueError):
        raise_compiler_boundary(
            Err(InvariantViolationFault(subsystem="zf", invariant="i", context="c"))
        )
    assert raise_ir_boundary(Ok(9)) == 9
    with pytest.raises(ValueError):
        raise_ir_boundary(
            Err(GraphCycleDiagnosticError(cycle_nodes=(NodeId("n0"),), message="cyc"))
        )

    w_val, w_grad = zero_jax.value_and_grad(
        lambda v: jnp.sum(jnp.where(ensure_array(v) > 0.0, ensure_array(v), 2.0 * ensure_array(v)))
    )(ensure_array([-1.0, 3.0], dtype="float32"))
    assert float(w_val.item()) == 1.0
    np.testing.assert_allclose(np.asarray(w_grad), np.array([2.0, 1.0], dtype=np.float32))

    # nnx.value_and_grad & nnx.grad: PyTree inputs, secondary Module error, and has_aux=True/False
    x_pt = ensure_array([2.0, -3.0], dtype="float32")
    val_pt, g_pt = nnx.value_and_grad(lambda v: jnp.sum(ensure_array(v) * ensure_array(v)))(x_pt)
    assert float(ensure_array(val_pt).item()) == 13.0
    np.testing.assert_allclose(
        np.asarray(ensure_array(g_pt)), np.array([4.0, -6.0], dtype=np.float32)
    )

    with pytest.raises(TypeError, match="Secondary nnx.Module"):
        _ = nnx.value_and_grad(lambda m1, m2: jnp.sum(ensure_array(0.0)))(lin_m, lin_m)

    g_only = nnx.grad(lambda m, inp: jnp.sum(m(inp)))(
        lin_m, ensure_array([[1.0, 2.0]], dtype="float32")
    )
    assert isinstance(g_only, nnx.State)

    def _aux_loss(m: nnx.Linear, inp: JaxArray) -> tuple[JaxArray, JaxArray]:
        """Return ``(loss, aux_prediction)`` for ``nnx.grad(..., has_aux=True)``.

        Args:
            m: Linear module.
            inp: Input batch.

        Returns:
            Pair ``(loss, prediction)``.
        """
        pred = m(inp)
        return ensure_array(jnp.sum(pred * pred)), pred

    g_aux = nnx.grad(_aux_loss, has_aux=True)(lin_m, ensure_array([[1.0, 2.0]], dtype="float32"))
    assert isinstance(g_aux, tuple) and len(g_aux) == 2


def test_dialect_zero_copy_proxy_equality_and_error_branches() -> None:
    """Cover ProxyTensor equality, Linen/NNX functionalization errors, tuple/mapping outputs, and metadata leaves."""
    p1 = ProxyTensor("sym_a", (2, 2), "float32")
    p2 = ProxyTensor("sym_b", (2, 2), "float32")
    ct_p1 = CompilerTensor(p1, TensorConfig((2, 2), CompilerDType.float32, None))
    ct_p2 = CompilerTensor(p2, TensorConfig((2, 2), CompilerDType.float32, None))
    ct_c1 = ensure_tensor(compiler_array([[1.0, 2.0], [3.0, 4.0]], dtype=CompilerDType.float32))
    ct_c_diff_shape = ensure_tensor(compiler_array([1.0, 2.0], dtype=CompilerDType.float32))

    # Zero-copy ProxyTensor identity preservation across ZERO_FLAX_TENSOR_ISO
    j_from_p1 = ZERO_FLAX_TENSOR_ISO.from_target(ct_p1)
    assert isinstance(j_from_p1, Ok)
    assert j_from_p1.value._tensor.data is p1
    ct_back = ZERO_FLAX_TENSOR_ISO.to_target(j_from_p1.value)
    assert isinstance(ct_back, Ok)
    assert ct_back.value.data is p1

    # COMPILER_TENSOR_VALUE_EQ & ZERO_FLAX_JAX_ARRAY_EQ branches
    assert not COMPILER_TENSOR_VALUE_EQ.eq(ct_c1, ct_c_diff_shape)
    assert COMPILER_TENSOR_VALUE_EQ.eq(ct_p1, ct_p1)
    assert not COMPILER_TENSOR_VALUE_EQ.eq(ct_p1, ct_p2)

    j_p2 = jnp.ndarray(ct_p2)
    j_c1 = ensure_array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    j_diff = ensure_array([1.0, 2.0], dtype="float32")
    assert not ZERO_FLAX_JAX_ARRAY_EQ.eq(j_c1, j_diff)
    assert ZERO_FLAX_JAX_ARRAY_EQ.eq(j_from_p1.value, j_from_p1.value)
    assert not ZERO_FLAX_JAX_ARRAY_EQ.eq(j_from_p1.value, j_p2)

    # NNX module with metadata None Variable, nested child, variadic 2-input forward returning dict & tuple
    class MultiIoNnx(nnx.Module):
        """Two-input NNX module returning a mapping of tensors and carrying a metadata ``Variable(None)``."""

        child: nnx.Linear
        tag: Variable[None]

        def __init__(self) -> None:
            """Initialize MultiIoNnx."""
            super().__init__()
            self.child = self.register_child("child", nnx.Linear(2, 2, rngs=nnx.Rngs(0)))
            self.tag = self.register_variable("tag", Variable(None))
            self.finish_init()

        def __call__(self, a: JaxArray, b: JaxArray) -> Mapping[str, ArrayLike]:
            """Combine ``a`` and ``b`` and return a dictionary of outputs.

            Args:
                a: First input ``(2, 2)``.
                b: Second input ``(2, 2)``.

            Returns:
                Dictionary containing ``"sum"`` and ``"proj"``.
            """
            s = a + b
            return {"sum": s, "proj": self.child(s)}

    mio = MultiIoNnx()
    f_mio_res = functionalize_nnx_module(mio)
    assert isinstance(f_mio_res, Ok)
    f_mio = f_mio_res.value
    fwd_mio = f_mio.pure_forward(
        f_mio.trainable_params,
        f_mio.non_trainable_buffers,
        (ct_c1, ct_c1),
    )
    assert isinstance(fwd_mio, Ok)
    assert isinstance(fwd_mio.value[0], dict) and "proj" in fwd_mio.value[0]

    # NNX reconstruct/pure_forward Err branches: empty inputs, non-mapping tree, unknown key,
    # non-tensor leaf, nested child Err, bad input tensor dtype, and non-callable Module
    assert isinstance(f_mio.reconstruct({}, f_mio.non_trainable_buffers), Ok)
    assert isinstance(
        f_mio.pure_forward(f_mio.trainable_params, f_mio.non_trainable_buffers, ()), Err
    )
    assert isinstance(f_mio.reconstruct((ct_c1,), f_mio.non_trainable_buffers), Err)
    assert isinstance(f_mio.reconstruct({"unknown_k": ct_c1}, f_mio.non_trainable_buffers), Err)
    assert isinstance(f_mio.reconstruct({"child": (ct_c1,)}, f_mio.non_trainable_buffers), Err)
    assert isinstance(
        f_mio.reconstruct({"child": {"kernel": (ct_c1,)}}, f_mio.non_trainable_buffers), Err
    )
    assert isinstance(f_mio.reconstruct(f_mio.trainable_params, {"bad_buf": ct_c1}), Err)
    assert isinstance(
        f_mio.pure_forward({"bad": ct_c1}, f_mio.non_trainable_buffers, (ct_c1, ct_c1)), Err
    )

    bad_dt_ct = CompilerTensor(
        compiler_array([1.0, 2.0]).data,
        TensorConfig((2,), CompilerDType.string, None),
    )
    assert isinstance(ZERO_FLAX_RNG_WITNESS.from_canonical_seed(bad_dt_ct), Err)
    assert isinstance(
        f_mio.pure_forward(f_mio.trainable_params, f_mio.non_trainable_buffers, (bad_dt_ct,)),
        Err,
    )
    assert isinstance(
        f_mio.reconstruct({"child": {"kernel": bad_dt_ct}}, f_mio.non_trainable_buffers),
        Err,
    )

    class SilentNnx(nnx.Module):
        """Non-callable NNX module for ``callable_nnx_module`` invariant check."""

        def __init__(self) -> None:
            """Initialize SilentNnx."""
            super().__init__()
            self.finish_init()

    f_silent = functionalize_nnx_module(SilentNnx())
    assert isinstance(f_silent, Ok)
    assert isinstance(f_silent.value.pure_forward({}, {}, (ct_c1,)), Err)

    # LinenBoundModule functionalization: tuple output, empty params, metadata entries, and all Err branches
    class TupleLinenMod(linen.Module):
        """Parameterless Linen module returning a 2-tuple of tensors."""

        @linen.compact
        def __call__(self, x: ArrayLike) -> tuple[JaxArray, JaxArray]:
            """Return ``(x, 2 * x)``.

            Args:
                x: Input tensor.

            Returns:
                Pair ``(x, 2 * x)``.
            """
            arr = ensure_array(x)
            return arr, arr * 2.0

    tup_l = TupleLinenMod()
    v_tup_raw: dict[str, FrozenEntry] = {
        "params": {"meta_str": "skip_me", "meta_var": VariableBase()},
    }
    bound_tup = tup_l.bind(v_tup_raw)
    f_ltup_res = functionalize_nnx_module(bound_tup)
    assert isinstance(f_ltup_res, Ok)
    f_ltup = f_ltup_res.value
    ltup_fwd = f_ltup.pure_forward(f_ltup.trainable_params, f_ltup.non_trainable_buffers, (ct_c1,))
    assert isinstance(ltup_fwd, Ok) and isinstance(ltup_fwd.value[0], tuple)

    # Parameterless LinenBoundModule with no "params" collection at all
    bound_empty = tup_l.bind(FrozenDict())
    f_lemp = functionalize_nnx_module(bound_empty)
    assert isinstance(f_lemp, Ok)
    assert isinstance(f_lemp.value.reconstruct({}, {}), Ok)

    # LinenBoundModule with Dense + BatchNorm Err branches in _tensor_tree_to_frozen_dict & _pure_forward_linen
    class BnDenseLinen(linen.Module):
        """Linen Dense + BatchNorm module for buffer/param tree error validation."""

        @linen.compact
        def __call__(self, x: ArrayLike) -> JaxArray:
            """Apply Dense and BatchNorm.

            Args:
                x: Input batch ``(2, 2)``.

            Returns:
                Normalized ``JaxArray``.
            """
            return linen.BatchNorm(use_running_average=False)(linen.Dense(2)(x))

    bnd = BnDenseLinen()
    v_bnd = bnd.init(0, j_c1)
    bound_bnd = bnd.bind(v_bnd)
    f_bnd_res = functionalize_nnx_module(bound_bnd)
    assert isinstance(f_bnd_res, Ok)
    f_bnd = f_bnd_res.value

    assert isinstance(f_bnd.reconstruct((ct_c1,), f_bnd.non_trainable_buffers), Err)
    assert isinstance(f_bnd.reconstruct({"unknown": ct_c1}, f_bnd.non_trainable_buffers), Err)
    assert isinstance(f_bnd.reconstruct({"Dense_0": (ct_c1,)}, f_bnd.non_trainable_buffers), Err)
    assert isinstance(
        f_bnd.reconstruct({"Dense_0": {"kernel": (ct_c1,)}}, f_bnd.non_trainable_buffers),
        Err,
    )
    assert isinstance(
        f_bnd.reconstruct({"Dense_0": {"kernel": bad_dt_ct}}, f_bnd.non_trainable_buffers),
        Err,
    )
    assert isinstance(f_bnd.reconstruct(f_bnd.trainable_params, {"bad_col": ct_c1}), Err)
    assert isinstance(
        f_bnd.pure_forward(f_bnd.trainable_params, f_bnd.non_trainable_buffers, ()), Err
    )
    assert isinstance(
        f_bnd.pure_forward({"bad_p": ct_c1}, f_bnd.non_trainable_buffers, (ct_c1,)),
        Err,
    )
    assert isinstance(
        ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(bound_bnd),
        Ok,
    )
