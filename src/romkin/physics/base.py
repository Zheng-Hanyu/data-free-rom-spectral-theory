"""Base class for physical systems.

A system exposes a differentiable potential energy over a flat vector of *free*
degrees of freedom. Dirichlet (fixed) entries are removed from the state vector,
so a decoder that only produces free DOFs satisfies the boundary conditions exactly.
"""

import numpy as np
import jax.numpy as jnp

from ..config import DTYPE


class System:
    """Physical system with fixed entries removed from the state vector.

    Subclasses implement ``energy_full(x, ext_force)`` where ``x`` is the full
    state vector (free + fixed entries restored) and ``ext_force`` is a per-DOF
    external force vector contributing ``-ext_force . x`` to the potential.
    """

    name = "system"
    dim = 3

    def __init__(self, init_state, fixed_mask, mass_full, name):
        init_state = np.asarray(init_state, dtype=np.float64)
        fixed_mask = np.asarray(fixed_mask, dtype=bool)
        assert init_state.shape == fixed_mask.shape == np.asarray(mass_full).shape

        self.name = name
        self.n_full = int(init_state.size)
        self.n_free = int((~fixed_mask).sum())
        self.free_idx = jnp.asarray(np.where(~fixed_mask)[0])
        self.fixed_idx = jnp.asarray(np.where(fixed_mask)[0])
        self.fixed_val = jnp.asarray(init_state[fixed_mask], dtype=DTYPE)
        self.init_state = jnp.asarray(init_state, dtype=DTYPE)
        self.mass_full = jnp.asarray(np.asarray(mass_full), dtype=DTYPE)
        self.mass_free = jnp.asarray(np.asarray(mass_full)[~fixed_mask], dtype=DTYPE)
        self.zero_force = jnp.zeros(self.n_full, dtype=DTYPE)

    # -- state <-> full vector -------------------------------------------------
    def to_full(self, q):
        full = jnp.zeros(self.n_full, dtype=q.dtype)
        full = full.at[self.free_idx].set(q)
        return full.at[self.fixed_idx].set(self.fixed_val.astype(q.dtype))

    def to_free(self, x):
        return x[self.free_idx]

    # -- energies --------------------------------------------------------------
    def energy_full(self, x, ext_force):
        raise NotImplementedError

    def potential_energy(self, q, ext_force=None):
        x = self.to_full(q)
        if ext_force is None:
            ext_force = self.zero_force
        return self.energy_full(x, ext_force)

    def kinetic_energy(self, q_dot):
        """Lumped-mass kinetic energy, 0.5 * qdot^T M qdot."""
        return 0.5 * jnp.sum(self.mass_free * q_dot**2)

    def inertial_energy(self, dq):
        """0.5 * dq^T M dq, the quantity the isometry loss is built on."""
        return 0.5 * jnp.sum(self.mass_free * dq**2)

    # -- diagnostics -----------------------------------------------------------
    def inversion_rate(self, q):
        """Fraction of degenerate or inverted elements; zero for systems without elements."""
        return jnp.asarray(0.0, dtype=q.dtype)

    # -- visualization ---------------------------------------------------------
    def positions(self, q):
        """Vertex positions (V, dim) of the primary mesh."""
        raise NotImplementedError

    def rest_positions(self):
        raise NotImplementedError
