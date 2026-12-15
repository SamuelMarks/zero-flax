"""Zero-Flax root package initialization.

This package provides a pure-Python, zero-framework-dependency implementation
of the Flax NNX neural network library backed by `ml-switcheroo-ir` and
`ml-switcheroo-compiler`.
"""

from __future__ import annotations

import os

from ml_switcheroo_compiler.core.config import config as _compiler_config

from zero_flax import core as core
from zero_flax import linen as linen
from zero_flax import nnx as nnx
from zero_flax import types as types

os.environ.setdefault("SWITCHEROO_EAGER_MODE", "1")
_compiler_config.eager_mode = os.environ.get("SWITCHEROO_EAGER_MODE", "1") == "1"

__version__ = "0.12.12"


def enable_eager_mode(enabled: bool = True) -> None:
    """Configure `SWITCHEROO_EAGER_MODE` and `ml_switcheroo_compiler` eager execution state.

    Args:
        enabled: If ``True``, sets ``SWITCHEROO_EAGER_MODE="1"`` and
            ``ml_switcheroo_compiler.core.config.config.eager_mode = True`` for
            immediate numerical execution; if ``False``, sets
            ``SWITCHEROO_EAGER_MODE="0"`` and ``config.eager_mode = False``
            for symbolic AoT graph tracing.
    """
    os.environ["SWITCHEROO_EAGER_MODE"] = "1" if enabled else "0"
    _compiler_config.eager_mode = bool(enabled)


__all__ = ["__version__", "core", "enable_eager_mode", "linen", "nnx", "types"]
