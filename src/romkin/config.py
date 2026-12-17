"""Global numeric configuration.

Set ``ROMKIN_X64=1`` to run in double precision. Training and the interactive studio use
single precision; reference simulations and the finite-difference checks use double.
"""

import os

import jax

X64 = os.environ.get("ROMKIN_X64", "0") == "1"
jax.config.update("jax_enable_x64", X64)

import jax.numpy as jnp  # noqa: E402

DTYPE = jnp.float64 if X64 else jnp.float32
