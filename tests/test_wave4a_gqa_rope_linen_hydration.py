"""Tests for Wave 4A GQA contiguous head repetition, integrated RoPE/QK-Norm, Linen tuple contract, and archive hydration."""

from __future__ import annotations

import numpy as np
import pytest
from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig
from ml_switcheroo_compiler.serialization import FrozenTensorArchive
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_compiler.verification import (
    build_seeded_tensor_archive,
    trace_and_verify_module,
)
from ml_switcheroo_ir import Ok
from zero_jax import numpy as jnp
from zero_jax import value_and_grad as jax_value_and_grad

import zero_flax
from zero_flax import linen, nnx
from zero_flax._ad_ops import is_currently_tracing
from zero_flax._algebra import (
    ZERO_FLAX_DIALECT_CONTRACT,
    hydrate_linen_variables_from_archive,
    hydrate_nnx_module_from_archive,
)
from zero_flax.core import FrozenDict, freeze
from zero_flax.nnx.variables import Param, VariableBase
from zero_flax.types import ArrayLike, DType, JaxArray, PrecisionLike, ensure_array


def test_rotary_embedding_aliases_and_zero_centered_rmsnorm() -> None:
    """Verify ``RotaryEmbedding`` aliases and ``zero_centered=True`` on NNX and Linen ``RMSNorm``."""
    assert nnx.RotaryEmbedding is nnx.RoPE
    assert linen.RotaryEmbedding is linen.RoPE
    assert zero_flax.core.RotaryEmbedding is nnx.RoPE

    x_np = np.array([[[3.0, 4.0], [6.0, 8.0]]], dtype=np.float32)
    scale_delta = ensure_array([0.5, -0.25], dtype="float32")

    nnx_rms = nnx.RMSNorm(2, epsilon=0.0, zero_centered=True, rngs=nnx.Rngs(0))
    nnx_rms.set_param_array("scale", scale_delta)
    out_nnx = np.asarray(nnx_rms(x_np))

    rms_denom = np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True))
    expected = (x_np / rms_denom) * (1.0 + np.array([0.5, -0.25], dtype=np.float32))
    np.testing.assert_allclose(out_nnx, expected, rtol=1e-5, atol=1e-5)

    linen_rms = linen.RMSNorm(epsilon=0.0, zero_centered=True)
    linen_vars = freeze({"params": {"scale": scale_delta}})
    out_linen = np.asarray(linen_rms.apply(linen_vars, x_np))
    np.testing.assert_allclose(out_linen, expected, rtol=1e-5, atol=1e-5)

    # Non-trailing feature_axes=1 with zero_centered=True on both NNX and Linen
    x_mid = np.array([[[3.0, 6.0], [4.0, 8.0]]], dtype=np.float32)
    nnx_mid = nnx.RMSNorm(
        2,
        epsilon=0.0,
        reduction_axes=1,
        feature_axes=1,
        zero_centered=True,
        rngs=nnx.Rngs(0),
    )
    nnx_mid.set_param_array("scale", scale_delta)
    linen_mid = linen.RMSNorm(
        epsilon=0.0,
        reduction_axes=1,
        feature_axes=1,
        zero_centered=True,
    )
    np.testing.assert_allclose(
        np.asarray(nnx_mid(x_mid)),
        np.asarray(linen_mid.apply(linen_vars, x_mid)),
        rtol=1e-5,
        atol=1e-5,
    )


def test_gqa_contiguous_group_head_repetition_eager_aot_and_ad() -> None:
    """Verify 4-query-head / 2-KV-head GQA repeats KV heads in contiguous ``[kv_0, kv_0, kv_1, kv_1]`` groups."""
    # 1 batch, 1 token, 4 query heads, 2 KV heads, head_dim=2.
    # With kv_len=1, softmax over single key position gives weight 1.0 for every head,
    # so attended[0, 0, h, :] == repeated_v[0, 0, h, :] directly!
    q_arr = ensure_array(
        [[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5]]]],
        dtype="float32",
    )
    k_arr = ensure_array(
        [[[[0.5, -0.5], [0.25, 0.75]]]],
        dtype="float32",
    )
    v_arr = ensure_array(
        [[[[10.0, 20.0], [30.0, 40.0]]]],
        dtype="float32",
    )

    out_eager = np.asarray(nnx.dot_product_attention(q_arr, k_arr, v_arr))
    expected_contiguous = np.array(
        [[[[10.0, 20.0], [10.0, 20.0], [30.0, 40.0], [30.0, 40.0]]]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out_eager, expected_contiguous, rtol=1e-6, atol=1e-6)

    # Verify AD branch (`is_ad_tracing()`) also uses contiguous kv_i = h_i // repeats:
    # Weight query heads by [1, 2, 10, 20]:
    # Under contiguous [v0, v0, v1, v1], dv0 = (1 + 2) = 3 and dv1 = (10 + 20) = 30.
    # (Under buggy interleaved [v0, v1, v0, v1], dv0 would have been 1 + 10 = 11!)
    head_scales = ensure_array([[[[1.0, 1.0], [2.0, 2.0], [10.0, 10.0], [20.0, 20.0]]]])

    def _gqa_loss(v_param: JaxArray) -> JaxArray:
        """Compute weighted sum over 4-head / 2-KV-head GQA output.

        Args:
            v_param: Value tensor of shape ``(1, 1, 2, 2)``.

        Returns:
            Scalar weighted loss ``JaxArray``.
        """
        attended = nnx.dot_product_attention(q_arr, k_arr, v_param)
        res: JaxArray = jnp.sum(attended * head_scales)
        return res

    loss_val, dv = jax_value_and_grad(_gqa_loss)(v_arr)
    assert float(loss_val.item()) == pytest.approx(
        3.0 * (10.0 + 20.0) + 30.0 * (30.0 + 40.0), rel=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(dv),
        np.array([[[[3.0, 3.0], [30.0, 30.0]]]], dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    # Verify custom attention_fn + sow_weights=True with GQA (4 heads / 2 KV heads)
    def _passthrough_q_attn(
        query: JaxArray,
        key: JaxArray,
        value: JaxArray,
        *,
        mask: ArrayLike | None = None,
        dropout_rng: JaxArray | tuple[int, int] | int | None = None,
        dropout_rate: float = 0.0,
        broadcast_dropout: bool = True,
        deterministic: bool = False,
        dtype: DType | None = None,
        precision: PrecisionLike | str | tuple[str, str] | None = None,
    ) -> JaxArray:
        """Return ``query`` unchanged while exercising ``sow_weights`` GQA weight computation.

        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            mask: Optional attention mask.
            dropout_rng: Optional dropout PRNG key.
            dropout_rate: Dropout probability.
            broadcast_dropout: Whether dropout broadcasts across batch/heads.
            deterministic: Whether dropout is disabled.
            dtype: Optional computation dtype.
            precision: Optional numerical precision.

        Returns:
            Unmodified ``query`` tensor.
        """
        del (
            key,
            value,
            mask,
            dropout_rng,
            dropout_rate,
            broadcast_dropout,
            deterministic,
            dtype,
            precision,
        )
        return query

    mha_sow = nnx.MultiHeadAttention(
        num_heads=4,
        in_features=8,
        num_kv_heads=2,
        attention_fn=_passthrough_q_attn,
        is_causal=True,
        rngs=nnx.Rngs(0),
    )
    x_sow = ensure_array(np.ones((1, 3, 8), dtype=np.float32))
    out_sow = mha_sow(x_sow, sow_weights=True)
    assert out_sow.shape == (1, 3, 8)
    assert mha_sow.attention_weights is not None
    sown_np = np.asarray(mha_sow.attention_weights.value)
    assert sown_np.shape == (1, 4, 3, 3)
    # Causal upper-triangle weights must be 0.0
    assert float(sown_np[0, 0, 0, 1]) == pytest.approx(0.0, abs=1e-6)
    assert float(sown_np[0, 0, 0, 2]) == pytest.approx(0.0, abs=1e-6)


def test_integrated_rope_qknorm_causal_gqa_nnx_linen_and_aot_parity() -> None:
    """Verify NNX and Linen GQA MHA with integrated RoPE, QK-RMSNorm, and ``is_causal=True`` across Eager and AoT."""
    specs = {
        "wq": (8, 8),
        "wk": (8, 4),
        "wv": (8, 4),
        "wo": (8, 8),
        "q_scale": (2,),
        "k_scale": (2,),
    }
    archive = build_seeded_tensor_archive(specs, seed=123, scale=0.2)

    nnx_mha = nnx.MultiHeadAttention(
        num_heads=4,
        in_features=8,
        num_kv_heads=2,
        use_bias=False,
        normalize_qk=True,
        qk_norm_type="rmsnorm",
        qk_norm_epsilon=1e-5,
        qk_zero_centered_rmsnorm=True,
        use_rotary_embedding=True,
        rope_theta=10000.0,
        is_causal=True,
        rngs=nnx.Rngs(0),
    )
    hydrate_nnx_module_from_archive(
        nnx_mha,
        archive,
        {
            "query.kernel": "wq",
            "key.kernel": "wk",
            "value.kernel": "wv",
            "out.kernel": "wo",
            "query_ln.scale": "q_scale",
            "key_ln.scale": "k_scale",
        },
    )

    linen_mha = linen.MultiHeadDotProductAttention(
        num_heads=4,
        qkv_features=8,
        out_features=8,
        num_kv_heads=2,
        use_bias=False,
        normalize_qk=True,
        qk_norm_type="rmsnorm",
        qk_norm_epsilon=1e-5,
        qk_zero_centered_rmsnorm=True,
        use_rotary_embedding=True,
        rope_theta=10000.0,
        is_causal=True,
    )
    linen_vars = hydrate_linen_variables_from_archive(
        archive,
        {
            ("params", "query", "kernel"): "wq",
            ("params", "key", "kernel"): "wk",
            ("params", "value", "kernel"): "wv",
            ("params", "out", "kernel"): "wo",
            ("params", "query_ln", "scale"): "q_scale",
            ("params", "key_ln", "scale"): "k_scale",
        },
        shapes={
            ("params", "query", "kernel"): (8, 8),
            ("params", "key", "kernel"): (8, 4),
            ("params", "value", "kernel"): (8, 4),
            ("params", "out", "kernel"): (8, 8),
            ("params", "query_ln", "scale"): (2,),
            ("params", "key_ln", "scale"): (2,),
        },
    )

    x_seq = ensure_array(
        np.arange(24, dtype=np.float32).reshape(1, 3, 8) * 0.1 - 0.5,
        dtype="float32",
    )
    out_nnx = np.asarray(nnx_mha(x_seq))
    out_linen = np.asarray(linen_mha.apply(linen_vars, x_seq))
    np.testing.assert_allclose(out_nnx, out_linen, rtol=1e-5, atol=1e-5)

    # Verify causal masking: mutating token index 2 must NOT change output at token index 0
    x_perturbed_np = np.asarray(x_seq).copy()
    x_perturbed_np[:, 2, :] += 50.0
    x_perturbed = ensure_array(x_perturbed_np, dtype="float32")
    np.testing.assert_allclose(
        out_nnx[:, 0, :],
        np.asarray(nnx_mha(x_perturbed))[:, 0, :],
        rtol=1e-5,
        atol=1e-5,
    )
    # Overriding is_causal=False allows token 0 to attend to token 2
    out_noncausal = np.asarray(nnx_mha(x_perturbed, is_causal=False))
    assert float(np.max(np.abs(out_noncausal[:, 0, :] - out_nnx[:, 0, :]))) > 1e-3
    np.testing.assert_allclose(
        out_noncausal,
        np.asarray(linen_mha.apply(linen_vars, x_perturbed, is_causal=False)),
        rtol=1e-5,
        atol=1e-5,
    )

    # Verify AoT tracing via ZERO_FLAX_DIALECT_CONTRACT on BOTH NNX and direct (linen.Module, variables) tuple!
    nnx_bundle_res = trace_and_verify_module(
        ZERO_FLAX_DIALECT_CONTRACT,
        nnx_mha,
        (x_seq._tensor,),
        workload_name="nnx_gqa_rope_causal_t3",
    )
    assert isinstance(nnx_bundle_res, Ok)
    linen_bundle_res = trace_and_verify_module(
        ZERO_FLAX_DIALECT_CONTRACT,
        (linen_mha, linen_vars),
        (x_seq._tensor,),
        workload_name="linen_gqa_rope_causal_t3",
    )
    assert isinstance(linen_bundle_res, Ok)

    # Also trace T=1 causal sequence to cover single-token causal bias synthesis in AoT mode
    x_t1 = ensure_array(np.ones((1, 1, 8), dtype=np.float32))
    t1_bundle_res = trace_and_verify_module(
        ZERO_FLAX_DIALECT_CONTRACT,
        nnx_mha,
        (x_t1._tensor,),
        workload_name="nnx_gqa_rope_causal_t1",
    )
    assert isinstance(t1_bundle_res, Ok)

    # Also verify LayerNorm qk_norm_epsilon branch on both NNX and Linen
    nnx_ln_mha = nnx.MultiHeadAttention(
        num_heads=2,
        in_features=4,
        normalize_qk=True,
        qk_norm_type="layernorm",
        qk_norm_epsilon=1e-4,
        rngs=nnx.Rngs(0),
    )
    linen_ln_mha = linen.MultiHeadDotProductAttention(
        num_heads=2,
        qkv_features=4,
        normalize_qk=True,
        qk_norm_type="layernorm",
        qk_norm_epsilon=1e-4,
    )
    x_ln = ensure_array(np.ones((1, 2, 4), dtype=np.float32))
    assert nnx_ln_mha(x_ln).shape == (1, 2, 4)
    ln_vars = linen_ln_mha.init(0, x_ln)
    assert ensure_array(linen_ln_mha.apply(ln_vars, x_ln)).shape == (1, 2, 4)


def test_is_currently_tracing_and_linen_tuple_eval_batchnorm_contract() -> None:
    """Verify ``is_currently_tracing`` modes and ``(linen.Module, variables)`` eval BatchNorm non-mutability."""
    eager_arr = ensure_array([1.0, 2.0], dtype="float32")
    assert is_currently_tracing() is False
    assert is_currently_tracing(eager_arr) is False

    with EagerExecutionScope(False):
        assert is_currently_tracing() is True
        assert is_currently_tracing(eager_arr) is True

    proxy_ct = CompilerTensor(
        ProxyTensor("sym_in", shape=(2,), dtype=CompilerDType.float32),
        TensorConfig(shape=(2,), dtype="float32", device="cpu"),
    )
    proxy_arr = jnp.ndarray(proxy_ct)
    assert is_currently_tracing(eager_arr, proxy_arr) is True

    class _LinenBnBlock(linen.Module):
        """Linen Dense + BatchNorm test block with configurable ``use_running_average``."""

        def __init__(self, use_running_average: bool = False) -> None:
            """Initialize the Linen Dense + BatchNorm block.

            Args:
                use_running_average: Whether BatchNorm runs in evaluation mode.
            """
            super().__init__()
            self.use_running_average = use_running_average

        @linen.compact
        def __call__(self, x: ArrayLike) -> JaxArray:
            """Apply ``Dense(3) -> BatchNorm`` to ``x``.

            Args:
                x: Input activation tensor ``(N, 2)``.

            Returns:
                Normalized activation ``JaxArray`` ``(N, 3)``.
            """
            h = linen.Dense(3, name="fc")(x)
            return linen.BatchNorm(
                use_running_average=bool(self.use_running_average),
                name="bn",
            )(h)

    x_batch = ensure_array([[10.0, -4.0], [20.0, 8.0]], dtype="float32")
    train_mod = _LinenBnBlock(use_running_average=False)
    init_vars = train_mod.init(0, x_batch)
    orig_mean = np.asarray(init_vars.get_array(("batch_stats", "bn", "mean"))).copy()

    # 1. Eval-configured (linen.Module, variables) tuple: batch_stats must NOT be mutated
    eval_mod = _LinenBnBlock(use_running_average=True)
    fm_eval_res = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module((eval_mod, init_vars.unfreeze()))
    assert isinstance(fm_eval_res, Ok)
    fm_eval = fm_eval_res.value
    fwd_eval_res = fm_eval.pure_forward(
        fm_eval.trainable_params,
        fm_eval.non_trainable_buffers,
        (x_batch._tensor,),
    )
    assert isinstance(fwd_eval_res, Ok)
    _, eval_next_buffers = fwd_eval_res.value
    assert isinstance(eval_next_buffers, dict)
    eval_bs = eval_next_buffers["batch_stats"]
    assert isinstance(eval_bs, dict)
    eval_bn = eval_bs["bn"]
    assert isinstance(eval_bn, dict)
    eval_mean_ct = eval_bn["mean"]
    assert isinstance(eval_mean_ct, CompilerTensor)
    np.testing.assert_allclose(
        np.asarray(jnp.ndarray(eval_mean_ct)), orig_mean, rtol=1e-6, atol=1e-6
    )

    # Full AoT verification on (eval_mod, init_vars)
    eval_aot_res = trace_and_verify_module(
        ZERO_FLAX_DIALECT_CONTRACT,
        (eval_mod, init_vars),
        (x_batch._tensor,),
        workload_name="linen_tuple_eval_bn",
    )
    assert isinstance(eval_aot_res, Ok)

    # 2. Train-configured (train_mod, init_vars) tuple: batch_stats MUST be updated via EMA
    fm_train_res = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module((train_mod, init_vars))
    assert isinstance(fm_train_res, Ok)
    fm_train = fm_train_res.value
    fwd_train_res = fm_train.pure_forward(
        fm_train.trainable_params,
        fm_train.non_trainable_buffers,
        (x_batch._tensor,),
    )
    assert isinstance(fwd_train_res, Ok)
    _, train_next_buffers = fwd_train_res.value
    assert isinstance(train_next_buffers, dict)
    train_bs = train_next_buffers["batch_stats"]
    assert isinstance(train_bs, dict)
    train_bn = train_bs["bn"]
    assert isinstance(train_bn, dict)
    train_mean_ct = train_bn["mean"]
    assert isinstance(train_mean_ct, CompilerTensor)
    assert float(np.max(np.abs(np.asarray(jnp.ndarray(train_mean_ct)) - orig_mean))) > 1e-4


def test_frozendict_and_module_hydration_helpers_and_error_guards() -> None:
    """Verify ``FrozenDict.get_array``, ``Module.{get,set}_param_array``, and archive hydration helpers."""
    # --- FrozenDict.get_array ---
    fd = FrozenDict(
        {
            "params": {
                "fc1": {"kernel": ensure_array([[1.0, 2.0]], dtype="float32")},
                "wrapped": Param(ensure_array([3.0, 4.0], dtype="float32")),
                "tuple_leaf": (5.0, 6.0),
                "none_leaf": None,
                "str_leaf": "label",
                "base_var": VariableBase(),
            }
        }
    )
    np.testing.assert_allclose(
        np.asarray(fd.get_array(("params", "fc1", "kernel"))),
        np.array([[1.0, 2.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(fd.get_array(("params", "wrapped"))),
        np.array([3.0, 4.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(fd.get_array(("params", "tuple_leaf"))),
        np.array([5.0, 6.0], dtype=np.float32),
    )
    with pytest.raises(KeyError, match="non-empty"):
        fd.get_array(())
    with pytest.raises(KeyError, match="not found"):
        fd.get_array(("params", "missing"))
    with pytest.raises(KeyError, match="not found"):
        fd.get_array(("params", "fc1", "kernel", "deeper"))
    with pytest.raises(KeyError, match="not an array leaf"):
        fd.get_array(("params", "fc1"))
    with pytest.raises(KeyError, match="not an array leaf"):
        fd.get_array(("params", "none_leaf"))
    with pytest.raises(KeyError, match="not an array leaf"):
        fd.get_array(("params", "str_leaf"))
    with pytest.raises(KeyError, match="not an array leaf"):
        fd.get_array(("params", "base_var"))

    # --- hydrate_linen_variables_from_archive ---
    archive = FrozenTensorArchive.from_dict(
        {
            "w1": (1.0, 2.0, 3.0, 4.0),
            "b1": (0.5, -0.5),
            "vec": (7.0, 8.0, 9.0),
        }
    )
    # 1. No template and no shapes -> 1-D leaves
    fd_1d = hydrate_linen_variables_from_archive(
        archive,
        {("params", "b"): "b1"},
    )
    assert fd_1d.get_array(("params", "b")).shape == (2,)

    # 2. With template (covering template match, missing path in template, and non-array leaf in template)
    tmpl = FrozenDict(
        {
            "params": {
                "fc1": {
                    "kernel": ensure_array(np.zeros((2, 2), dtype=np.float32)),
                    "tuple_bias": (0.0, 0.0),
                    "meta": "non_array",
                },
                "keep": ensure_array([99.0], dtype="float32"),
            }
        }
    )
    fd_tmpl = hydrate_linen_variables_from_archive(
        archive,
        {
            ("params", "fc1", "kernel"): "w1",
            ("params", "fc1", "tuple_bias"): "b1",
            ("params", "fc1", "meta"): "vec",
            ("params", "new_sub", "v"): "vec",
        },
        template=tmpl,
    )
    assert fd_tmpl.get_array(("params", "fc1", "kernel")).shape == (2, 2)
    assert fd_tmpl.get_array(("params", "fc1", "tuple_bias")).shape == (2,)
    assert fd_tmpl.get_array(("params", "fc1", "meta")).shape == (3,)
    assert fd_tmpl.get_array(("params", "new_sub", "v")).shape == (3,)
    assert float(fd_tmpl.get_array(("params", "keep")).item()) == pytest.approx(99.0)

    with pytest.raises(KeyError, match="non-empty"):
        hydrate_linen_variables_from_archive(archive, {(): "w1"})
    with pytest.raises(KeyError, match="not found"):
        hydrate_linen_variables_from_archive(archive, {("params", "w"): "missing_key"})
    with pytest.raises(ValueError, match="elements"):
        hydrate_linen_variables_from_archive(
            archive,
            {("params", "w"): "w1"},
            shapes={("params", "w"): (3, 3)},
        )

    # --- Module.get_param_array, Module.set_param_array & hydrate_nnx_module_from_archive ---
    class _Holder(nnx.Module):
        """Composite NNX module for testing parameter path lookup and hydration."""

        fc1: nnx.Linear
        empty_var: Param[JaxArray | None]

        def __init__(self) -> None:
            """Initialize child ``Linear`` and uninitialized ``Param(None)`` variable."""
            super().__init__()
            self.fc1 = self.register_child("fc1", nnx.Linear(2, 2, rngs=nnx.Rngs(0)))
            self.empty_var = self.register_variable("empty_var", Param(None))
            self.finish_init()

    holder = _Holder()
    assert holder.get_param_array("fc1.kernel").shape == (2, 2)
    assert holder.get_param_array("fc1/bias").shape == (2,)

    with pytest.raises(KeyError, match="Empty parameter path"):
        holder.get_param_array(" / . ")
    with pytest.raises(KeyError, match="Unknown child"):
        holder.get_param_array("unknown.kernel")
    with pytest.raises(KeyError, match="Unknown variable"):
        holder.get_param_array("fc1.unknown")
    with pytest.raises(KeyError, match="initialized array value"):
        holder.get_param_array("empty_var")

    holder.set_param_array("empty_var", ensure_array([1.0, 2.0], dtype="float32"))
    np.testing.assert_allclose(
        np.asarray(holder.get_param_array("empty_var")),
        np.array([1.0, 2.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Shape mismatch"):
        holder.set_param_array("fc1.bias", ensure_array([1.0, 2.0, 3.0], dtype="float32"))

    hydrate_nnx_module_from_archive(
        holder,
        archive,
        {"fc1.kernel": "w1", "fc1/bias": "b1"},
    )
    np.testing.assert_allclose(
        np.asarray(holder.get_param_array("fc1.kernel")),
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
    )
    with pytest.raises(KeyError, match="not found"):
        hydrate_nnx_module_from_archive(holder, archive, {"fc1.bias": "missing"})
    with pytest.raises(ValueError, match="expected 2"):
        hydrate_nnx_module_from_archive(holder, archive, {"fc1.bias": "w1"})
