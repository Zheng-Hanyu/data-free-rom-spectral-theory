"""Data-free learning of reduced-order kinematics — independent reimplementation.

Set ROMKIN_X64=1 to run in double precision (used for reference simulations).
"""

import os

import jax

if os.environ.get("ROMKIN_X64", "0") == "1":
    jax.config.update("jax_enable_x64", True)

from .physics.base import System  # noqa: E402
from .physics.fem import FEMSystem, bistable_bar, cantilever_beam  # noqa: E402
from .physics.cloth import ClothSystem, cloth_ball  # noqa: E402

__all__ = ["System", "FEMSystem", "bistable_bar", "cantilever_beam", "ClothSystem", "cloth_ball"]
