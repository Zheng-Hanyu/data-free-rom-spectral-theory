"""Finite-element elastic bodies (2D triangles, 3D tetrahedra) with a stable neo-Hookean material."""

import math

import numpy as np
import jax.numpy as jnp

from ..config import DTYPE

from .base import System
from .mesh import grid_2d, grid_3d, tet_boundary_faces


def neohookean_psi(F, mu, lam, alpha, d):
    """Stable neo-Hookean energy density (Smith et al. 2018), written for dimension d.

    psi = mu/2 (I_C - d) + lam/2 (J - alpha)^2 - mu/2 log(I_C + 1)

    The energy stays finite for inverted elements (J <= 0) because the volumetric term is
    quadratic in J, which is what makes it usable as a training objective on randomly
    sampled configurations. ``alpha`` is set by ``rest_alpha`` so that the undeformed
    configuration F = I is an exact critical point.
    """
    I_C = jnp.sum(F * F, axis=(-2, -1))
    J = jnp.linalg.det(F)
    return 0.5 * mu * (I_C - d) + 0.5 * lam * (J - alpha) ** 2 - 0.5 * mu * jnp.log(I_C + 1.0)


def rest_alpha(mu, lam, d):
    """alpha such that d psi / dF vanishes at F = I.

    The published 3D constant alpha = 1 + mu/lam leaves a residual stress at F = I; solving
    the stationarity condition in dimension d gives alpha = 1 + mu*d / ((d+1)*lam).
    """
    return 1.0 + mu * d / ((d + 1.0) * lam)


class FEMSystem(System):
    """Hyperelastic body discretised with linear triangles (2D) or linear tetrahedra (3D)."""

    def __init__(self, V_rest, T, Y, nu, density, fixed_mask, init_pos=None, gravity=None, name="fem"):
        V_rest = np.asarray(V_rest, dtype=np.float64)
        T = np.asarray(T, dtype=np.int32)
        d = V_rest.shape[1]
        self.dim = d
        self.n_v = len(V_rest)
        self.T = jnp.asarray(T)

        mu = Y / (2.0 * (1.0 + nu))
        lam = Y * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self.mu, self.lam = float(mu), float(lam)
        self.alpha = rest_alpha(mu, lam, d)

        # element rest Jacobians: Dm[:, k] is the column X_{k+1} - X_0
        Dm = np.stack([V_rest[T[:, i + 1]] - V_rest[T[:, 0]] for i in range(d)], axis=-1)
        self.Bm = jnp.asarray(np.linalg.inv(Dm), dtype=DTYPE)
        A = np.abs(np.linalg.det(Dm)) / float(math.factorial(d))
        self.A = jnp.asarray(A, dtype=DTYPE)
        self.rest_area = A

        # lumped mass: each element spreads density * A over its d+1 vertices
        m_v = np.zeros(self.n_v)
        for i in range(d + 1):
            np.add.at(m_v, T[:, i], density * A / (d + 1))
        mass_full = np.repeat(m_v, d)

        if init_pos is None:
            init_pos = V_rest
        init_pos = np.asarray(init_pos, dtype=np.float64)
        self._rest_pos = V_rest

        if gravity is None:
            g_dof = np.zeros(self.n_v * d)
        else:
            g_dof = np.tile(np.asarray(gravity, dtype=np.float64), self.n_v) * mass_full

        super().__init__(init_pos.ravel(), fixed_mask, mass_full, name)
        self.g_dof = jnp.asarray(g_dof, dtype=DTYPE)
        self.faces = jnp.asarray(T if d == 2 else tet_boundary_faces(T))
        self.psi_rest = float(neohookean_psi(np.eye(d), mu, lam, self.alpha, d))

    # -- energies --------------------------------------------------------------
    def deformation_gradients(self, pos):
        d = pos[self.T]                                             # (E, d+1, dim)
        Ds = jnp.transpose(d[:, 1:, :] - d[:, :1, :], (0, 2, 1))    # (E, dim, d)
        return Ds @ self.Bm

    def energy_full(self, x, ext_force):
        pos = x[: self.n_v * self.dim].reshape(self.n_v, self.dim)
        F = self.deformation_gradients(pos)
        psi = neohookean_psi(F, self.mu, self.lam, self.alpha, self.dim)
        e_el = jnp.sum(self.A * (psi - self.psi_rest))
        return e_el - jnp.sum(self.g_dof * x) - jnp.sum(ext_force * x)

    # -- diagnostics -----------------------------------------------------------
    def element_dets(self, q):
        pos = self.positions(q)
        return jnp.linalg.det(self.deformation_gradients(pos))

    def inversion_rate(self, q):
        """Fraction of elements with det(F) <= 0."""
        return jnp.mean(self.element_dets(q) <= 0.0)

    def mean_strain(self, q):
        """Volume-weighted mean Frobenius norm of the Green strain (the paper's rigidity metric)."""
        F = self.deformation_gradients(self.positions(q))
        I = jnp.eye(self.dim)
        E = 0.5 * (jnp.transpose(F, (0, 2, 1)) @ F - I)
        per = jnp.sqrt(jnp.sum(E * E, axis=(1, 2)))
        return jnp.sum(self.A * per) / jnp.sum(self.A)

    def vertex_strain(self, q):
        """Per-vertex Green-strain norm, averaged from the adjacent elements."""
        F = self.deformation_gradients(self.positions(q))
        E = 0.5 * (jnp.transpose(F, (0, 2, 1)) @ F - jnp.eye(self.dim))
        per_elem = jnp.sqrt(jnp.sum(E * E, axis=(1, 2)))
        acc = jnp.zeros(self.n_v)
        cnt = jnp.zeros(self.n_v)
        for i in range(self.dim + 1):
            acc = acc.at[self.T[:, i]].add(per_elem)
            cnt = cnt.at[self.T[:, i]].add(1.0)
        return acc / jnp.maximum(cnt, 1.0)

    # -- visualization ---------------------------------------------------------
    def positions(self, q):
        return self.to_full(q)[: self.n_v * self.dim].reshape(self.n_v, self.dim)

    def rest_positions(self):
        return jnp.asarray(self._rest_pos, dtype=DTYPE)


def bistable_bar(nx=85, ny=5, length=1.0, height=0.12, compress=0.8,
                 Y=1.0e3, nu=0.45, density=10.0, name="bistable"):
    """2D bar pinned at both ends and compressed to ``compress`` of its rest length.

    The straight compressed configuration is an unstable equilibrium; the bar buckles up or
    down, giving two stable states. ``nx=85, ny=5`` yields 830 free DOFs, matching the paper.
    """
    V, F = grid_2d(nx, ny, length, height)
    init = V.copy()
    init[:, 0] *= compress
    fixed = np.zeros(V.shape, dtype=bool)
    at_ends = (np.abs(V[:, 0]) < 1e-12) | (np.abs(V[:, 0] - length) < 1e-12)
    fixed[at_ends, :] = True
    return FEMSystem(V, F, Y, nu, density, fixed.ravel(), init_pos=init, gravity=None, name=name)


def cantilever_beam(nx=31, ny=4, nz=4, lx=1.0, ly=0.1, lz=0.1,
                    Y=5.0e3, nu=0.4, density=30.0, gravity=(0.0, -0.98, 0.0), name="cantilever"):
    """3D box beam clamped at x = 0 and hanging under gravity."""
    V, T = grid_3d(nx, ny, nz, lx, ly, lz)
    fixed = np.zeros(V.shape, dtype=bool)
    fixed[np.abs(V[:, 0]) < 1e-12, :] = True
    return FEMSystem(V, T, Y, nu, density, fixed.ravel(), gravity=gravity, name=name)
