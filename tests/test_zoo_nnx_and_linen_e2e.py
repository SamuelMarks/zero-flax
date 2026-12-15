"""End-to-end Wave 4A verification across NNX and Linen for MLP, CNN, NanoGPT, Gemma 4, Qwen 3, and MNIST.

Verifies for every architecture across both `zero_flax.nnx` and `zero_flax.linen`:
1. `zero_flax.enable_eager_mode` runtime config synchronization.
2. Eager IR execution (`get_eager_ir_step_count() > 0`).
3. Zero-copy AoT `ProvenGraph[FullyVerifiedPhase]` tracing (`nnx.Jit.trace`, `nnx.Jit.lower`,
   and `trace_functionalized_module_to_proven_graph(ZERO_FLAX_DIALECT_CONTRACT, ...)`).
4. Eager-vs-AoT numerical parity.
5. Reverse-mode compiler automatic differentiation (`nnx.value_and_grad` and `zero_jax.value_and_grad`)
   and multi-step MNIST training convergence with `zero_optax`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Optional

import numpy as np
import zero_chex
import zero_jax
import zero_optax
from ml_switcheroo_compiler.contracts import (
    TensorTree,
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.core.config import config as compiler_config
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_step_count,
)
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Ok, ProvenGraph, TensorSpec
from zero_jax import numpy as jnp
from zero_jax.api._graph_eval import canonicalize_graph_for_onnx, evaluate_jax_graph

import zero_flax
from zero_flax import linen, nnx
from zero_flax._ad_ops import is_ad_tracing
from zero_flax._algebra.dialect import ZERO_FLAX_DIALECT_CONTRACT, ZERO_FLAX_TENSOR_ISO
from zero_flax.core import FrozenDict
from zero_flax.types import ArrayLike, JaxArray, ensure_array


def _spatial_mean_pool_2d(h: JaxArray) -> JaxArray:
    """Average spatial axes ``(1, 2)`` of 4-D ``NHWC`` ``h`` across eager, AoT, and AD modes.

    Args:
        h: Input ``NHWC`` activation tensor ``(B, H, W, C)``.

    Returns:
        Pooled ``(B, C)`` ``JaxArray``.
    """
    if not is_ad_tracing():
        return ensure_array(jnp.mean(h, axis=(1, 2)))
    height, width = h.shape[1], h.shape[2]
    acc: JaxArray = h[:, 0, 0, :]
    for r_i in range(height):
        for c_i in range(width):
            if r_i == 0 and c_i == 0:
                continue
            acc = acc + h[:, r_i, c_i, :]
    return ensure_array(acc / float(height * width))


def _sorted_tensor_leaves(tree: TensorTree) -> list[CompilerTensor]:
    """Collect ``CompilerTensor`` leaves from ``tree`` in deterministic sorted-key order.

    Args:
        tree: Nested ``TensorTree`` produced by ``ZERO_FLAX_DIALECT_CONTRACT``.

    Returns:
        Ordered list of ``CompilerTensor`` leaves matching ``_pack_tree_as_proxies``.
    """
    if isinstance(tree, CompilerTensor):
        return [tree]
    if isinstance(tree, Mapping):
        acc_map: list[CompilerTensor] = []
        for k in sorted(tree.keys()):
            acc_map.extend(_sorted_tensor_leaves(tree[k]))
        return acc_map
    acc_seq: list[CompilerTensor] = []
    for item in tree:
        acc_seq.extend(_sorted_tensor_leaves(item))
    return acc_seq


def _evaluate_proven_module_graph(
    proven: ProvenGraph[zero_jax._algebra.pipeline.FullyVerifiedPhase],
    params_tree: TensorTree,
    buffers_tree: TensorTree,
    inputs: tuple[JaxArray, ...],
) -> JaxArray:
    """Evaluate a traced ``ProvenGraph`` with concrete parameter, buffer, and input arrays.

    Args:
        proven: Certified ``ProvenGraph[FullyVerifiedPhase]`` witness.
        params_tree: Trainable parameter ``TensorTree``.
        buffers_tree: Non-trainable buffer ``TensorTree``.
        inputs: Concrete positional ``JaxArray`` operands.

    Returns:
        Evaluated primary output ``JaxArray``.
    """
    env: dict[str, InterpreterValue | OpValue] = {}
    for p_i, p_t in enumerate(_sorted_tensor_leaves(params_tree)):
        env[f"param_{p_i}"] = p_t.to_backend_array()
    for b_i, b_t in enumerate(_sorted_tensor_leaves(buffers_tree)):
        env[f"buffer_{b_i}"] = b_t.to_backend_array()
    for in_i, in_arr in enumerate(inputs):
        ct_res = ZERO_FLAX_TENSOR_ISO.to_target(in_arr)
        assert isinstance(ct_res, Ok)
        env[f"input_{in_i}"] = ct_res.value.to_backend_array()

    canon = canonicalize_graph_for_onnx(proven.graph)
    eval_map = evaluate_jax_graph(canon, env)
    raw_val = eval_map[canon.outputs[0]]
    if isinstance(raw_val, CompilerTensor):
        return jnp.ndarray(raw_val)
    return ensure_array(np.asarray(raw_val, dtype=np.float32))


# ---------------------------------------------------------------------------
# 1. MLP (NNX & Linen)
# ---------------------------------------------------------------------------


class NnxZooMLP(nnx.Module):
    """Two-layer NNX MLP with BatchNorm and ReLU."""

    d1: nnx.Linear
    bn: nnx.BatchNorm
    d2: nnx.Linear

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Initialize the NNX MLP sublayers.

        Args:
            rngs: Random number generator streams.
        """
        super().__init__()
        self.d1 = self.register_child("d1", nnx.Linear(4, 6, rngs=rngs))
        self.bn = self.register_child("bn", nnx.BatchNorm(6, use_running_average=False, rngs=rngs))
        self.d2 = self.register_child("d2", nnx.Linear(6, 3, rngs=rngs))
        self.finish_init()

    def __call__(self, x: ArrayLike) -> JaxArray:
        """Run the NNX MLP forward pass.

        Args:
            x: Input feature batch ``(B, 4)``.

        Returns:
            Output logits ``(B, 3)``.
        """
        h = nnx.relu(self.bn(self.d1(x)))
        return self.d2(h)


class LinenZooMLP(linen.Module):
    """Two-layer stateless Linen MLP with BatchNorm and ReLU."""

    use_running_average: bool = False

    def __init__(
        self,
        use_running_average: bool = False,
        name: Optional[str] = None,
    ) -> None:
        """Initialize the Linen MLP configuration.

        Args:
            use_running_average: Whether BatchNorm uses running statistics.
            name: Optional module scope name.
        """
        super().__init__(name=name)
        self.use_running_average = use_running_average

    @linen.compact
    def __call__(self, x: ArrayLike) -> JaxArray:
        """Run the Linen MLP forward pass.

        Args:
            x: Input feature batch ``(B, 4)``.

        Returns:
            Output logits ``(B, 3)``.
        """
        h = linen.Dense(6)(x)
        h = linen.BatchNorm(use_running_average=self.use_running_average)(h)
        h = linen.relu(h)
        return linen.Dense(3)(h)


# ---------------------------------------------------------------------------
# 2. CNN (NNX & Linen)
# ---------------------------------------------------------------------------


class NnxZooCNN(nnx.Module):
    """2-D NHWC NNX CNN with Conv, BatchNorm, ReLU, spatial mean pool, and Linear head."""

    conv: nnx.Conv
    bn: nnx.BatchNorm
    fc: nnx.Linear

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Initialize the NNX CNN sublayers.

        Args:
            rngs: Random number generator streams.
        """
        super().__init__()
        self.conv = self.register_child(
            "conv", nnx.Conv(1, 2, kernel_size=(2, 2), padding="SAME", rngs=rngs)
        )
        self.bn = self.register_child("bn", nnx.BatchNorm(2, use_running_average=False, rngs=rngs))
        self.fc = self.register_child("fc", nnx.Linear(2, 3, rngs=rngs))
        self.finish_init()

    def __call__(self, x: ArrayLike) -> JaxArray:
        """Run the NNX CNN forward pass.

        Args:
            x: Input NHWC image batch ``(B, 4, 4, 1)``.

        Returns:
            Class logits ``(B, 3)``.
        """
        h = nnx.relu(self.bn(self.conv(x)))
        pooled = _spatial_mean_pool_2d(h)
        return self.fc(pooled)


class LinenZooCNN(linen.Module):
    """2-D NHWC stateless Linen CNN with Conv, BatchNorm, ReLU, spatial mean pool, and Dense head."""

    use_running_average: bool = False

    def __init__(
        self,
        use_running_average: bool = False,
        name: Optional[str] = None,
    ) -> None:
        """Initialize the Linen CNN configuration.

        Args:
            use_running_average: Whether BatchNorm uses running statistics.
            name: Optional module scope name.
        """
        super().__init__(name=name)
        self.use_running_average = use_running_average

    @linen.compact
    def __call__(self, x: ArrayLike) -> JaxArray:
        """Run the Linen CNN forward pass.

        Args:
            x: Input NHWC image batch ``(B, 4, 4, 1)``.

        Returns:
            Class logits ``(B, 3)``.
        """
        h = linen.Conv(2, kernel_size=(2, 2), padding="SAME")(x)
        h = linen.BatchNorm(use_running_average=self.use_running_average)(h)
        h = linen.relu(h)
        pooled = _spatial_mean_pool_2d(h)
        return linen.Dense(3)(pooled)


# ---------------------------------------------------------------------------
# 3. NanoGPT (NNX & Linen)
# ---------------------------------------------------------------------------


class NnxZooNanoGPT(nnx.Module):
    """Single-block NNX NanoGPT with Embed, causal MultiHeadAttention, LayerNorm, and Linear head."""

    emb: nnx.Embed
    attn: nnx.MultiHeadAttention
    ln: nnx.LayerNorm
    head: nnx.Linear

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Initialize the NNX NanoGPT sublayers.

        Args:
            rngs: Random number generator streams.
        """
        super().__init__()
        self.emb = self.register_child("emb", nnx.Embed(8, 4, rngs=rngs))
        self.attn = self.register_child(
            "attn",
            nnx.MultiHeadAttention(num_heads=2, in_features=4, decode=False, rngs=rngs),
        )
        self.ln = self.register_child("ln", nnx.LayerNorm(4, rngs=rngs))
        self.head = self.register_child("head", nnx.Linear(4, 8, rngs=rngs))
        self.finish_init()

    def __call__(self, tokens: ArrayLike) -> JaxArray:
        """Run the NNX NanoGPT forward pass.

        Args:
            tokens: Integer token IDs ``(B, T)``.

        Returns:
            Vocabulary logits ``(B, T, 8)``.
        """
        tok_arr = ensure_array(tokens, dtype="int32")
        h = self.emb(tok_arr)
        mask = nnx.make_causal_mask(tok_arr)
        attn_out = self.attn(h, h, h, mask=mask, decode=False)
        normed = self.ln(h + attn_out)
        return self.head(normed)


class LinenZooNanoGPT(linen.Module):
    """Single-block stateless Linen NanoGPT with Embed, causal MHA, LayerNorm, and Dense head."""

    @linen.compact
    def __call__(self, tokens: ArrayLike) -> JaxArray:
        """Run the Linen NanoGPT forward pass.

        Args:
            tokens: Integer token IDs ``(B, T)``.

        Returns:
            Vocabulary logits ``(B, T, 8)``.
        """
        tok_arr = ensure_array(tokens, dtype="int32")
        h = linen.Embed(num_embeddings=8, features=4)(tok_arr)
        mask = linen.make_causal_mask(tok_arr)
        attn_out = linen.MultiHeadDotProductAttention(num_heads=2, qkv_features=4)(
            h, h, h, mask=mask
        )
        normed = linen.LayerNorm()(h + attn_out)
        return linen.Dense(8)(normed)


# ---------------------------------------------------------------------------
# 4. Gemma 4 (NNX & Linen)
# ---------------------------------------------------------------------------


class NnxZooGemma4(nnx.Module):
    """NNX Gemma 4 transformer block with Embed, RMSNorm, RoPE, GQA MHA, and GeGLU."""

    embed: nnx.Embed
    norm1: nnx.RMSNorm
    rope: nnx.RoPE
    attn: nnx.MultiHeadAttention
    norm2: nnx.RMSNorm
    gate_proj: nnx.Linear
    up_proj: nnx.Linear
    down_proj: nnx.Linear
    lm_head: nnx.Linear

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Initialize the NNX Gemma 4 sublayers.

        Args:
            rngs: Random number generator streams.
        """
        super().__init__()
        self.embed = self.register_child("embed", nnx.Embed(8, 4, rngs=rngs))
        self.norm1 = self.register_child("norm1", nnx.RMSNorm(4, rngs=rngs))
        self.rope = self.register_child("rope", nnx.RoPE(embedding_size=4))
        self.attn = self.register_child(
            "attn",
            nnx.MultiHeadAttention(
                num_heads=2,
                in_features=4,
                num_kv_heads=1,
                decode=False,
                rngs=rngs,
            ),
        )
        self.norm2 = self.register_child("norm2", nnx.RMSNorm(4, rngs=rngs))
        self.gate_proj = self.register_child("gate_proj", nnx.Linear(4, 6, rngs=rngs))
        self.up_proj = self.register_child("up_proj", nnx.Linear(4, 6, rngs=rngs))
        self.down_proj = self.register_child("down_proj", nnx.Linear(6, 4, rngs=rngs))
        self.lm_head = self.register_child("lm_head", nnx.Linear(4, 8, rngs=rngs))
        self.finish_init()

    def __call__(self, tokens: ArrayLike) -> JaxArray:
        """Run the NNX Gemma 4 forward pass.

        Args:
            tokens: Integer token IDs ``(B, T)``.

        Returns:
            Vocabulary logits ``(B, T, 8)``.
        """
        tok_arr = ensure_array(tokens, dtype="int32")
        h = self.embed(tok_arr)
        h_rope = self.rope(self.norm1(h))
        mask = nnx.make_causal_mask(tok_arr)
        h = h + self.attn(h_rope, h_rope, h_rope, mask=mask, decode=False)
        ff = self.norm2(h)
        geglu = nnx.gelu(self.gate_proj(ff)) * self.up_proj(ff)
        h = h + self.down_proj(geglu)
        return self.lm_head(h)


class LinenZooGemma4(linen.Module):
    """Stateless Linen Gemma 4 transformer block with Embed, RMSNorm, RoPE, GQA MHA, and GeGLU."""

    @linen.compact
    def __call__(self, tokens: ArrayLike) -> JaxArray:
        """Run the Linen Gemma 4 forward pass.

        Args:
            tokens: Integer token IDs ``(B, T)``.

        Returns:
            Vocabulary logits ``(B, T, 8)``.
        """
        tok_arr = ensure_array(tokens, dtype="int32")
        h = linen.Embed(num_embeddings=8, features=4)(tok_arr)
        h_rope = linen.RoPE(embedding_size=4)(linen.RMSNorm()(h))
        mask = linen.make_causal_mask(tok_arr)
        attn_out = linen.MultiHeadDotProductAttention(
            num_heads=2,
            qkv_features=4,
            num_kv_heads=1,
        )(h_rope, h_rope, h_rope, mask=mask)
        h = h + attn_out
        ff = linen.RMSNorm()(h)
        geglu = linen.gelu(linen.Dense(6)(ff)) * linen.Dense(6)(ff)
        h = h + linen.Dense(4)(geglu)
        return linen.Dense(8)(h)


# ---------------------------------------------------------------------------
# 5. Qwen 3 (NNX & Linen)
# ---------------------------------------------------------------------------


class NnxZooQwen3(nnx.Module):
    """NNX Qwen 3 transformer block with RMS QK-Norm (`qk_norm_type='rmsnorm'`), RoPE, GQA, and SwiGLU."""

    embed: nnx.Embed
    norm1: nnx.RMSNorm
    rope: nnx.RoPE
    attn: nnx.MultiHeadAttention
    norm2: nnx.RMSNorm
    gate_proj: nnx.Linear
    up_proj: nnx.Linear
    down_proj: nnx.Linear
    lm_head: nnx.Linear

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Initialize the NNX Qwen 3 sublayers.

        Args:
            rngs: Random number generator streams.
        """
        super().__init__()
        self.embed = self.register_child("embed", nnx.Embed(8, 4, rngs=rngs))
        self.norm1 = self.register_child("norm1", nnx.RMSNorm(4, rngs=rngs))
        self.rope = self.register_child("rope", nnx.RoPE(theta=10000.0, embedding_size=4))
        self.attn = self.register_child(
            "attn",
            nnx.MultiHeadAttention(
                num_heads=2,
                in_features=4,
                num_kv_heads=1,
                normalize_qk=True,
                qk_norm_type="rmsnorm",
                decode=False,
                rngs=rngs,
            ),
        )
        self.norm2 = self.register_child("norm2", nnx.RMSNorm(4, rngs=rngs))
        self.gate_proj = self.register_child("gate_proj", nnx.Linear(4, 6, rngs=rngs))
        self.up_proj = self.register_child("up_proj", nnx.Linear(4, 6, rngs=rngs))
        self.down_proj = self.register_child("down_proj", nnx.Linear(6, 4, rngs=rngs))
        self.lm_head = self.register_child("lm_head", nnx.Linear(4, 8, rngs=rngs))
        self.finish_init()

    def __call__(self, tokens: ArrayLike) -> JaxArray:
        """Run the NNX Qwen 3 forward pass.

        Args:
            tokens: Integer token IDs ``(B, T)``.

        Returns:
            Vocabulary logits ``(B, T, 8)``.
        """
        tok_arr = ensure_array(tokens, dtype="int32")
        h = self.embed(tok_arr)
        h_rope = self.rope(self.norm1(h))
        mask = nnx.make_causal_mask(tok_arr)
        h = h + self.attn(h_rope, h_rope, h_rope, mask=mask, decode=False)
        ff = self.norm2(h)
        swiglu = nnx.silu(self.gate_proj(ff)) * self.up_proj(ff)
        h = h + self.down_proj(swiglu)
        return self.lm_head(h)


class LinenZooQwen3(linen.Module):
    """Stateless Linen Qwen 3 block with RMS QK-Norm (`qk_norm_type='rmsnorm'`), RoPE, GQA, and SwiGLU."""

    @linen.compact
    def __call__(self, tokens: ArrayLike) -> JaxArray:
        """Run the Linen Qwen 3 forward pass.

        Args:
            tokens: Integer token IDs ``(B, T)``.

        Returns:
            Vocabulary logits ``(B, T, 8)``.
        """
        tok_arr = ensure_array(tokens, dtype="int32")
        h = linen.Embed(num_embeddings=8, features=4)(tok_arr)
        h_rope = linen.RoPE(theta=10000.0, embedding_size=4)(linen.RMSNorm()(h))
        mask = linen.make_causal_mask(tok_arr)
        attn_out = linen.MultiHeadDotProductAttention(
            num_heads=2,
            qkv_features=4,
            num_kv_heads=1,
            normalize_qk=True,
            qk_norm_type="rmsnorm",
        )(h_rope, h_rope, h_rope, mask=mask)
        h = h + attn_out
        ff = linen.RMSNorm()(h)
        swiglu = linen.silu(linen.Dense(6)(ff)) * linen.Dense(6)(ff)
        h = h + linen.Dense(4)(swiglu)
        return linen.Dense(8)(h)


def test_enable_eager_mode_updates_compiler_config() -> None:
    """Verify ``zero_flax.enable_eager_mode`` synchronizes both ``os.environ`` and ``compiler_config``."""
    try:
        zero_flax.enable_eager_mode(False)
        assert os.environ["SWITCHEROO_EAGER_MODE"] == "0"
        assert compiler_config.eager_mode is False
    finally:
        zero_flax.enable_eager_mode(True)
    assert os.environ["SWITCHEROO_EAGER_MODE"] == "1"
    assert compiler_config.eager_mode is True


def test_mlp_and_cnn_nnx_and_linen_eager_aot_and_ad() -> None:
    """Verify MLP and CNN across NNX and Linen in eager IR, AoT ProvenGraph, and compiler AD."""
    rngs = nnx.Rngs(0)
    x_mlp = ensure_array([[0.5, -0.2, 0.8, 0.1], [-0.4, 0.7, 0.3, -0.5]], dtype="float32")
    x_cnn = ensure_array(np.ones((2, 4, 4, 1), dtype=np.float32))

    # NNX MLP
    nnx_mlp = NnxZooMLP(rngs)
    with eager_ir_audit_scope():
        eager_mlp_nnx = nnx_mlp(x_mlp)
        assert get_eager_ir_step_count() > 0

    jit_mlp = nnx.Jit(nnx_mlp)
    traced_mlp = jit_mlp.trace(x_mlp)
    lowered_mlp = jit_mlp.lower(x_mlp)
    assert traced_mlp.proven_graph is not None
    assert lowered_mlp.proven_graph is not None
    f_mlp = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(nnx_mlp)
    assert isinstance(f_mlp, Ok)
    aot_mlp_nnx = _evaluate_proven_module_graph(
        lowered_mlp.proven_graph,
        f_mlp.value.trainable_params,
        f_mlp.value.non_trainable_buffers,
        (x_mlp,),
    )
    np.testing.assert_allclose(np.asarray(eager_mlp_nnx), np.asarray(aot_mlp_nnx), atol=1e-4)

    def _nnx_mlp_loss(m: NnxZooMLP, inp: JaxArray) -> JaxArray:
        """Compute scalar MSE loss on ``NnxZooMLP``.

        Args:
            m: Reconstructed ``NnxZooMLP`` module.
            inp: Input batch.

        Returns:
            Scalar mean-square loss.
        """
        out = m(inp)
        return ensure_array(jnp.mean(out * out))

    loss_mlp, grads_mlp = nnx.value_and_grad(_nnx_mlp_loss)(nnx_mlp, x_mlp)
    zero_chex.assert_trees_all_finite(loss_mlp)
    zero_chex.assert_trees_all_finite(grads_mlp)

    # Linen MLP
    linen_mlp = LinenZooMLP(use_running_average=False)
    mlp_vars = linen_mlp.init(0, x_mlp)
    with eager_ir_audit_scope():
        applied_mlp = linen_mlp.apply(mlp_vars, x_mlp, mutable=["batch_stats"])
        assert isinstance(applied_mlp, tuple)
        eager_mlp_linen, updated_bs = applied_mlp
        assert "batch_stats" in updated_bs
        assert get_eager_ir_step_count() > 0

    bound_mlp = linen_mlp.bind(mlp_vars)
    proven_l_mlp = trace_functionalized_module_to_proven_graph(
        ZERO_FLAX_DIALECT_CONTRACT,
        bound_mlp,
        [TensorSpec(shape=(2, 4), dtype=IRDType.float32)],
        name="LinenZooMLP",
    )
    assert isinstance(proven_l_mlp, Ok)
    f_l_mlp = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(bound_mlp)
    assert isinstance(f_l_mlp, Ok)
    aot_mlp_linen = _evaluate_proven_module_graph(
        proven_l_mlp.value,
        f_l_mlp.value.trainable_params,
        f_l_mlp.value.non_trainable_buffers,
        (x_mlp,),
    )
    np.testing.assert_allclose(np.asarray(eager_mlp_linen), np.asarray(aot_mlp_linen), atol=1e-4)

    mlp_params_only = mlp_vars["params"]
    mlp_bs_only = mlp_vars["batch_stats"]
    assert isinstance(mlp_params_only, FrozenDict)

    def _linen_mlp_loss(p: FrozenDict, inp: JaxArray) -> JaxArray:
        """Compute scalar loss on ``LinenZooMLP``.

        Args:
            p: Linen ``"params"`` ``FrozenDict``.
            inp: Input feature batch.

        Returns:
            Scalar loss ``JaxArray``.
        """
        res = linen_mlp.apply(
            {"params": p, "batch_stats": mlp_bs_only}, inp, mutable=["batch_stats"]
        )
        y = res[0] if isinstance(res, tuple) else res
        y_arr = y[0] if isinstance(y, tuple) else y
        return ensure_array(jnp.mean(y_arr * y_arr))

    l_val, l_grads = zero_jax.value_and_grad(_linen_mlp_loss)(mlp_params_only, x_mlp)
    zero_chex.assert_trees_all_finite(l_val)
    zero_chex.assert_trees_all_finite(l_grads)

    # NNX CNN
    nnx_cnn = NnxZooCNN(rngs)
    with eager_ir_audit_scope():
        eager_cnn_nnx = nnx_cnn(x_cnn)
        assert eager_cnn_nnx.shape == (2, 3)
        assert get_eager_ir_step_count() > 0

    jit_cnn = nnx.Jit(nnx_cnn)
    lowered_cnn = jit_cnn.lower(x_cnn)
    assert lowered_cnn.proven_graph is not None
    f_cnn = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(nnx_cnn)
    assert isinstance(f_cnn, Ok)
    aot_cnn_nnx = _evaluate_proven_module_graph(
        lowered_cnn.proven_graph,
        f_cnn.value.trainable_params,
        f_cnn.value.non_trainable_buffers,
        (x_cnn,),
    )
    np.testing.assert_allclose(np.asarray(eager_cnn_nnx), np.asarray(aot_cnn_nnx), atol=1e-4)

    def _nnx_cnn_loss(m: NnxZooCNN, inp: JaxArray) -> JaxArray:
        """Compute scalar loss on ``NnxZooCNN``.

        Args:
            m: Reconstructed ``NnxZooCNN`` module.
            inp: Input NHWC image batch.

        Returns:
            Scalar loss ``JaxArray``.
        """
        out = m(inp)
        return ensure_array(jnp.mean(out * out))

    c_loss, c_grads = nnx.value_and_grad(_nnx_cnn_loss)(nnx_cnn, x_cnn)
    zero_chex.assert_trees_all_finite(c_loss)
    zero_chex.assert_trees_all_finite(c_grads)

    # Linen CNN
    linen_cnn = LinenZooCNN(use_running_average=False)
    cnn_vars = linen_cnn.init(0, x_cnn)
    with eager_ir_audit_scope():
        applied_cnn = linen_cnn.apply(cnn_vars, x_cnn, mutable=["batch_stats"])
        assert isinstance(applied_cnn, tuple)
        eager_cnn_linen = applied_cnn[0]
        assert get_eager_ir_step_count() > 0

    bound_cnn = linen_cnn.bind(cnn_vars)
    proven_l_cnn = trace_functionalized_module_to_proven_graph(
        ZERO_FLAX_DIALECT_CONTRACT,
        bound_cnn,
        [TensorSpec(shape=(2, 4, 4, 1), dtype=IRDType.float32)],
        name="LinenZooCNN",
    )
    assert isinstance(proven_l_cnn, Ok)
    f_l_cnn = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(bound_cnn)
    assert isinstance(f_l_cnn, Ok)
    aot_cnn_linen = _evaluate_proven_module_graph(
        proven_l_cnn.value,
        f_l_cnn.value.trainable_params,
        f_l_cnn.value.non_trainable_buffers,
        (x_cnn,),
    )
    np.testing.assert_allclose(np.asarray(eager_cnn_linen), np.asarray(aot_cnn_linen), atol=1e-4)

    cnn_params_only = cnn_vars["params"]
    cnn_bs_only = cnn_vars["batch_stats"]
    assert isinstance(cnn_params_only, FrozenDict)

    def _linen_cnn_loss(p: FrozenDict, inp: JaxArray) -> JaxArray:
        """Compute scalar loss on ``LinenZooCNN``.

        Args:
            p: Linen ``"params"`` ``FrozenDict``.
            inp: Input NHWC image batch.

        Returns:
            Scalar loss ``JaxArray``.
        """
        res = linen_cnn.apply(
            {"params": p, "batch_stats": cnn_bs_only}, inp, mutable=["batch_stats"]
        )
        y = res[0] if isinstance(res, tuple) else res
        y_arr = y[0] if isinstance(y, tuple) else y
        return ensure_array(jnp.mean(y_arr * y_arr))

    lc_val, lc_grads = zero_jax.value_and_grad(_linen_cnn_loss)(cnn_params_only, x_cnn)
    zero_chex.assert_trees_all_finite(lc_val)
    zero_chex.assert_trees_all_finite(lc_grads)


def test_nanogpt_gemma4_qwen3_nnx_and_linen_eager_aot_and_ad() -> None:
    """Verify NanoGPT, Gemma 4, and Qwen 3 across NNX and Linen in eager IR, AoT ProvenGraph, and AD."""
    rngs = nnx.Rngs(7)
    tokens = ensure_array([[0, 1, 2], [3, 4, 5]], dtype="int32")

    nnx_models: list[tuple[str, nnx.Module]] = [
        ("NanoGPT", NnxZooNanoGPT(rngs)),
        ("Gemma4", NnxZooGemma4(rngs)),
        ("Qwen3", NnxZooQwen3(rngs)),
    ]
    for arch_name, mod in nnx_models:
        assert callable(mod)
        with eager_ir_audit_scope():
            eager_logits = mod(tokens)
            assert isinstance(eager_logits, jnp.ndarray)
            assert eager_logits.shape == (2, 3, 8)
            assert get_eager_ir_step_count() > 0

        jitted = nnx.Jit(mod)
        traced = jitted.trace(tokens)
        lowered = jitted.lower(tokens)
        assert traced.proven_graph is not None
        assert lowered.proven_graph is not None
        op_types = {n.op_type for n in lowered.proven_graph.graph.nodes.values()}
        assert "Gather" in op_types, f"{arch_name} AoT graph missing connected Gather node"

        f_mod = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(mod)
        assert isinstance(f_mod, Ok)
        aot_logits = _evaluate_proven_module_graph(
            lowered.proven_graph,
            f_mod.value.trainable_params,
            f_mod.value.non_trainable_buffers,
            (tokens,),
        )
        np.testing.assert_allclose(np.asarray(eager_logits), np.asarray(aot_logits), atol=1e-4)

        def _seq_nnx_loss(m_cur: nnx.Module, tok_in: JaxArray) -> JaxArray:
            """Compute scalar sequence loss for NNX transformer block.

            Args:
                m_cur: Reconstructed NNX transformer module.
                tok_in: Integer token IDs ``(2, 3)``.

            Returns:
                Scalar loss ``JaxArray``.
            """
            y_cur = m_cur(tok_in) if callable(m_cur) else tok_in
            arr_y = ensure_array(y_cur)
            return ensure_array(jnp.mean(arr_y * arr_y))

        loss_v, grad_st = nnx.value_and_grad(_seq_nnx_loss)(mod, tokens)
        zero_chex.assert_trees_all_finite(loss_v)
        zero_chex.assert_trees_all_finite(grad_st)

    linen_models: list[tuple[str, linen.Module]] = [
        ("LinenNanoGPT", LinenZooNanoGPT()),
        ("LinenGemma4", LinenZooGemma4()),
        ("LinenQwen3", LinenZooQwen3()),
    ]
    for l_name, l_mod in linen_models:
        l_vars = l_mod.init(7, tokens)
        with eager_ir_audit_scope():
            eager_l_out = l_mod.apply(l_vars, tokens)
            assert isinstance(eager_l_out, jnp.ndarray)
            assert eager_l_out.shape == (2, 3, 8)
            assert get_eager_ir_step_count() > 0

        jit_apply = zero_jax.jit(lambda v, t, m=l_mod: m.apply(v, t))
        jit_l_out = jit_apply(l_vars, tokens)
        np.testing.assert_allclose(np.asarray(eager_l_out), np.asarray(jit_l_out), atol=1e-4)

        bound_l = l_mod.bind(l_vars)
        proven_l = trace_functionalized_module_to_proven_graph(
            ZERO_FLAX_DIALECT_CONTRACT,
            bound_l,
            [TensorSpec(shape=(2, 3), dtype=IRDType.int32)],
            name=l_name,
        )
        assert isinstance(proven_l, Ok)
        l_op_types = {n.op_type for n in proven_l.value.graph.nodes.values()}
        assert "Gather" in l_op_types, f"{l_name} AoT graph missing connected Gather node"

        f_bound = ZERO_FLAX_DIALECT_CONTRACT.functionalize_module(bound_l)
        assert isinstance(f_bound, Ok)
        aot_l_out = _evaluate_proven_module_graph(
            proven_l.value,
            f_bound.value.trainable_params,
            f_bound.value.non_trainable_buffers,
            (tokens,),
        )
        np.testing.assert_allclose(np.asarray(eager_l_out), np.asarray(aot_l_out), atol=1e-4)

        def _seq_linen_loss(
            v_cur: FrozenDict,
            tok_in: JaxArray,
            cur_mod: linen.Module = l_mod,
        ) -> JaxArray:
            """Compute scalar sequence loss for Linen transformer block.

            Args:
                v_cur: Linen variable ``FrozenDict``.
                tok_in: Integer token IDs ``(2, 3)``.
                cur_mod: Target stateless ``linen.Module``.

            Returns:
                Scalar loss ``JaxArray``.
            """
            raw_y = cur_mod.apply(v_cur, tok_in)
            y_t = raw_y[0] if isinstance(raw_y, tuple) else raw_y
            y_arr = y_t[0] if isinstance(y_t, tuple) else y_t
            return ensure_array(jnp.mean(y_arr * y_arr))

        l_loss, l_grad = zero_jax.value_and_grad(_seq_linen_loss)(l_vars, tokens)
        zero_chex.assert_trees_all_finite(l_loss)
        zero_chex.assert_trees_all_finite(l_grad)


def test_mnist_training_convergence_nnx_and_linen() -> None:
    """Verify multi-step MNIST classification training converges across both NNX and Linen."""
    images = ensure_array(
        [
            [[[1.0], [1.0]], [[0.0], [0.0]]],
            [[[0.0], [0.0]], [[1.0], [1.0]]],
            [[[1.0], [0.0]], [[1.0], [0.0]]],
            [[[0.0], [1.0]], [[0.0], [1.0]]],
        ],
        dtype="float32",
    )
    targets = ensure_array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype="float32",
    )

    # 1. NNX MNIST Classifier + nnx.Optimizer + nnx.value_and_grad
    class NnxMnistClassifier(nnx.Module):
        """Compact NNX MNIST classifier."""

        conv: nnx.Conv
        fc: nnx.Linear

        def __init__(self, rngs: nnx.Rngs) -> None:
            """Initialize Conv and Linear layers.

            Args:
                rngs: Random number generator streams.
            """
            super().__init__()
            self.conv = self.register_child(
                "conv", nnx.Conv(1, 4, kernel_size=(2, 2), padding="VALID", rngs=rngs)
            )
            self.fc = self.register_child("fc", nnx.Linear(4, 2, rngs=rngs))
            self.finish_init()

        def __call__(self, x_img: ArrayLike) -> JaxArray:
            """Predict 2-class probabilities from ``(B, 2, 2, 1)`` images.

            Args:
                x_img: Input image batch.

            Returns:
                Logits ``(B, 2)``.
            """
            h = nnx.relu(self.conv(x_img))
            pooled = _spatial_mean_pool_2d(h)
            return self.fc(pooled)

    nnx_mnist = NnxMnistClassifier(nnx.Rngs(11))
    nnx_opt = nnx.Optimizer(nnx_mnist, zero_optax.adam(0.05))

    def _nnx_mnist_loss(m: NnxMnistClassifier, bx: JaxArray, by: JaxArray) -> JaxArray:
        """Compute MNIST MSE loss on ``NnxMnistClassifier``.

        Args:
            m: Reconstructed ``NnxMnistClassifier``.
            bx: Image batch.
            by: One-hot label batch.

        Returns:
            Scalar loss ``JaxArray``.
        """
        preds = nnx.softmax(m(bx), axis=-1)
        diff = preds - by
        return ensure_array(jnp.mean(diff * diff))

    nnx_losses: list[float] = []
    for _ in range(5):
        loss_val, grads = nnx.value_and_grad(_nnx_mnist_loss)(nnx_mnist, images, targets)
        assert isinstance(grads, nnx.State)
        nnx_opt.update(grads)
        nnx_losses.append(float(np.asarray(loss_val).item()))
    assert nnx_losses[-1] < nnx_losses[0]

    # 2. Linen MNIST Classifier + zero_jax.value_and_grad
    class LinenMnistClassifier(linen.Module):
        """Compact stateless Linen MNIST classifier."""

        @linen.compact
        def __call__(self, x_img: ArrayLike) -> JaxArray:
            """Predict 2-class logits from ``(B, 2, 2, 1)`` images.

            Args:
                x_img: Input image batch.

            Returns:
                Logits ``(B, 2)``.
            """
            h = linen.relu(linen.Conv(4, kernel_size=(2, 2), padding="VALID")(x_img))
            pooled = _spatial_mean_pool_2d(h)
            return linen.Dense(2)(pooled)

    linen_mnist = LinenMnistClassifier()
    l_vars = linen_mnist.init(11, images)

    def _linen_mnist_loss(v_tree: FrozenDict, bx: JaxArray, by: JaxArray) -> JaxArray:
        """Compute MNIST MSE loss on ``LinenMnistClassifier``.

        Args:
            v_tree: Linen ``FrozenDict`` parameters.
            bx: Image batch.
            by: One-hot label batch.

        Returns:
            Scalar loss ``JaxArray``.
        """
        raw = linen_mnist.apply(v_tree, bx)
        logits = raw[0] if isinstance(raw, tuple) else raw
        logits_arr = logits[0] if isinstance(logits, tuple) else logits
        preds = linen.softmax(logits_arr, axis=-1)
        diff = preds - by
        return ensure_array(jnp.mean(diff * diff))

    linen_losses: list[float] = []
    lr = 0.25
    for _ in range(5):
        l_val, l_grad = zero_jax.value_and_grad(_linen_mnist_loss)(l_vars, images, targets)
        l_vars = zero_jax.tree_util.tree_map(lambda p, g: p - lr * g, l_vars, l_grad)
        linen_losses.append(float(np.asarray(l_val).item()))
    assert linen_losses[-1] < linen_losses[0]
