"""MagiCompiler access with a no-op fallback.

MAGI-2 decorates its transformer with ``@magi_compile`` and registers its
attention and MoE kernels as graph-boundary custom ops. MagiCompiler is an
optional dependency of xDiT: when it is not installed the decorators below
leave the code in plain eager mode, which is functionally identical.

Compile behaviour is controlled by MagiCompiler's own ``MAGI_COMPILE_*``
environment variables (for example ``MAGI_COMPILE_COMPILE_MODE=NONE``), read
when the decorators run, i.e. at import time of the model module.
"""

import logging

logger = logging.getLogger(__name__)

try:
    from magi_compiler import magi_compile, magi_register_custom_op

    HAS_MAGI_COMPILER = True
except ImportError as exc:  # pragma: no cover - depends on the environment
    HAS_MAGI_COMPILER = False
    logger.warning(
        "MagiCompiler is not available (%s); MAGI-2 runs in eager mode. "
        "Install it from https://github.com/SandAI-org/MagiCompiler to enable "
        "whole-graph compilation.",
        exc,
    )

    def magi_compile(obj=None, **_kwargs):
        """No-op stand-in for ``magi_compiler.magi_compile``."""
        if obj is None:
            return lambda wrapped: wrapped
        return obj

    def magi_register_custom_op(name=None, **_kwargs):
        """No-op stand-in for ``magi_compiler.magi_register_custom_op``."""

        def decorator(fn):
            return fn

        return decorator


__all__ = ["HAS_MAGI_COMPILER", "magi_compile", "magi_register_custom_op"]
