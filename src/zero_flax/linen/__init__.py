"""First-class stateless functional `zero_flax.linen` package for `zero-flax`.

Exports `Module`, `@compact`, `LinenVariable`, `LinenBoundModule`, `FrozenDict`, `freeze`,
`unfreeze`, canonical neural network layers (`Dense`, `Conv`, `ConvTranspose`, `Embed`,
`BatchNorm`, `LayerNorm`, `RMSNorm`, `MultiHeadDotProductAttention`, `MultiHeadAttention`,
`RoPE`), attention mask helpers (`make_causal_mask`, `make_attention_mask`, `combine_masks`,
`dot_product_attention`), initializers, and canonical activations (`relu`, `gelu`, `silu`,
`swish`, `sigmoid`, `softmax`, `log_softmax`, `tanh`, `elu`, `leaky_relu`, `softplus`, `one_hot`).
"""

from __future__ import annotations

from zero_jax.nn import (
    elu as elu,
)
from zero_jax.nn import (
    gelu as gelu,
)
from zero_jax.nn import (
    initializers as initializers,
)
from zero_jax.nn import (
    leaky_relu as leaky_relu,
)
from zero_jax.nn import (
    log_softmax as log_softmax,
)
from zero_jax.nn import (
    one_hot as one_hot,
)
from zero_jax.nn import (
    relu as relu,
)
from zero_jax.nn import (
    softmax as softmax,
)
from zero_jax.nn import (
    softplus as softplus,
)
from zero_jax.nn import (
    tanh as tanh,
)

from zero_flax._ad_ops import (
    flax_sigmoid as sigmoid,
)
from zero_flax._ad_ops import (
    flax_silu as silu,
)
from zero_flax._ad_ops import (
    flax_silu as swish,
)
from zero_flax.core import (
    FrozenDict as FrozenDict,
)
from zero_flax.core import (
    freeze as freeze,
)
from zero_flax.core import (
    hydrate_linen_variables_from_archive as hydrate_linen_variables_from_archive,
)
from zero_flax.core import (
    unfreeze as unfreeze,
)
from zero_flax.linen.attention import (
    MultiHeadAttention as MultiHeadAttention,
)
from zero_flax.linen.attention import (
    MultiHeadDotProductAttention as MultiHeadDotProductAttention,
)
from zero_flax.linen.attention import (
    RoPE as RoPE,
)
from zero_flax.linen.attention import (
    RotaryEmbedding as RotaryEmbedding,
)
from zero_flax.linen.attention import (
    combine_masks as combine_masks,
)
from zero_flax.linen.attention import (
    dot_product_attention as dot_product_attention,
)
from zero_flax.linen.attention import (
    make_attention_mask as make_attention_mask,
)
from zero_flax.linen.attention import (
    make_causal_mask as make_causal_mask,
)
from zero_flax.linen.linear import (
    Conv as Conv,
)
from zero_flax.linen.linear import (
    ConvTranspose as ConvTranspose,
)
from zero_flax.linen.linear import (
    Dense as Dense,
)
from zero_flax.linen.linear import (
    Embed as Embed,
)
from zero_flax.linen.module import (
    LinenBoundModule as LinenBoundModule,
)
from zero_flax.linen.module import (
    LinenOutput as LinenOutput,
)
from zero_flax.linen.module import (
    LinenVariable as LinenVariable,
)
from zero_flax.linen.module import (
    Module as Module,
)
from zero_flax.linen.module import (
    compact as compact,
)
from zero_flax.linen.normalization import (
    BatchNorm as BatchNorm,
)
from zero_flax.linen.normalization import (
    LayerNorm as LayerNorm,
)
from zero_flax.linen.normalization import (
    RMSNorm as RMSNorm,
)

__all__ = [
    "BatchNorm",
    "Conv",
    "ConvTranspose",
    "Dense",
    "Embed",
    "FrozenDict",
    "LayerNorm",
    "LinenBoundModule",
    "LinenOutput",
    "LinenVariable",
    "Module",
    "MultiHeadAttention",
    "MultiHeadDotProductAttention",
    "RMSNorm",
    "RoPE",
    "RotaryEmbedding",
    "combine_masks",
    "compact",
    "dot_product_attention",
    "elu",
    "freeze",
    "gelu",
    "hydrate_linen_variables_from_archive",
    "initializers",
    "leaky_relu",
    "log_softmax",
    "make_attention_mask",
    "make_causal_mask",
    "one_hot",
    "relu",
    "sigmoid",
    "silu",
    "softmax",
    "softplus",
    "swish",
    "tanh",
    "unfreeze",
]
